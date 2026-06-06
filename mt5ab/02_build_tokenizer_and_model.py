"""Этап 2: хирургия словаря mT5 + инициализация эмбеддингов новых токенов.

Что делаем:
1. Из spiece.model mT5 выкидываем АРАБСКИЕ и КИТАЙСКИЕ куски (type==normal),
   сохраняя порядок остальных. Спец-токены, byte-fallback и 100 '▁<extra_id_k>'
   (сентинелы, лежат в конце) не трогаем.
2. Из обученного абхазского SP берём куски, которых ещё нет в словаре mT5, и
   вставляем их ПЕРЕД блоком extra_id (чтобы сентинелы остались последними —
   это важно для T5-денойзинга).
3. Эмбеддинг каждого НОВОГО абхазского токена инициализируем как среднее
   эмбеддингов его «разбора» оригинальным токенайзером mT5 (тёплый старт в том же
   семантическом пространстве; абхазские спец-буквы попадают через byte-fallback).
4. Сохраняем модель + токенайзер в stage0 и делаем round-trip проверку.
"""
import os
import shutil

import torch
from sentencepiece import sentencepiece_model_pb2 as spb
from transformers import AutoTokenizer, MT5ForConditionalGeneration

import config as C


def script_of(ch):
    o = ord(ch)
    if (0x0600 <= o <= 0x06FF or 0x0750 <= o <= 0x077F or 0x08A0 <= o <= 0x08FF
            or 0xFB50 <= o <= 0xFDFF or 0xFE70 <= o <= 0xFEFF):
        return "AR"
    if 0x4E00 <= o <= 0x9FFF or 0x3400 <= o <= 0x4DBF or 0xF900 <= o <= 0xFAFF:
        return "ZH"
    return None


def is_arabic_or_chinese(piece):
    chars = [c for c in piece if c != "▁"]
    if not chars:
        return False
    scripts = [script_of(c) for c in chars]
    bad = [s for s in scripts if s in ("AR", "ZH")]
    # удаляем, если большинство значимых символов — арабские/китайские
    return len(bad) >= max(1, len(chars) // 2 + (len(chars) % 2))


def main():
    os.makedirs(C.STAGE0_DIR, exist_ok=True)

    # --- грузим исходники ---
    base_tok = AutoTokenizer.from_pretrained(C.BASE_MODEL)
    base_spiece = base_tok.vocab_file  # путь к spiece.model
    model = MT5ForConditionalGeneration.from_pretrained(C.BASE_MODEL)
    old_emb = model.get_input_embeddings().weight.data  # [>=250100, d]
    d = old_emb.shape[1]

    mp = spb.ModelProto()
    mp.ParseFromString(open(base_spiece, "rb").read())
    pieces = list(mp.pieces)
    n_old = len(pieces)

    existing = {p.piece for p in pieces}

    # абхазский SP
    ab = spb.ModelProto()
    ab.ParseFromString(open(C.SP_MODEL, "rb").read())
    ab_norm = [p for p in ab.pieces if p.type == 1]  # обычные куски

    # --- 1. определяем, что выкидываем ---
    # индекс начала блока extra_id (последние 100 user-пьес)
    extra_start = n_old
    for i, p in enumerate(pieces):
        if p.type == 4 and "extra_id" in p.piece:
            extra_start = i
            break

    keep_ids, drop_ids = [], []
    for i, p in enumerate(pieces):
        if p.type == 1 and i < extra_start and is_arabic_or_chinese(p.piece):
            drop_ids.append(i)
        else:
            keep_ids.append(i)  # включая байты, спецтокены и extra_id-блок
    print(f"old pieces={n_old} drop(AR/ZH)={len(drop_ids)} keep={len(keep_ids)}")

    # --- 2. какие абхазские куски добавить ---
    new_ab = [p for p in ab_norm if p.piece not in existing]
    print(f"ab sp normal={len(ab_norm)} new(not in mt5)={len(new_ab)}")

    # --- 3. собираем НОВЫЙ список пьес: kept(до extra_id) + new_ab + extra_id-блок ---
    kept_before = [i for i in keep_ids if i < extra_start]
    kept_extra = [i for i in keep_ids if i >= extra_start]

    new_proto = spb.ModelProto()
    new_proto.CopyFrom(mp)
    del new_proto.pieces[:]

    # источник эмбеддинга для каждой новой позиции: ('copy', old_id) | ('init', text)
    emb_src = []
    for i in kept_before:
        new_proto.pieces.append(pieces[i])
        emb_src.append(("copy", i))
    for p in new_ab:
        np_ = new_proto.pieces.add()
        np_.piece = p.piece
        np_.score = p.score
        np_.type = 1
        emb_src.append(("init", p.piece.replace("▁", " ")))
    for i in kept_extra:
        new_proto.pieces.append(pieces[i])
        emb_src.append(("copy", i))

    new_vocab = len(new_proto.pieces)
    print(f"new vocab size = {new_vocab} (was {n_old})")

    # --- сохраняем токенайзер: копируем конфиг базового, подменяем spiece.model ---
    base_tok.save_pretrained(C.STAGE0_DIR)
    new_spiece_path = os.path.join(C.STAGE0_DIR, "spiece.model")
    with open(new_spiece_path, "wb") as f:
        f.write(new_proto.SerializeToString())
    # подчистим возможный кэш быстрого токенайзера, чтобы он пересобрался из spm
    for fn in ("tokenizer.json",):
        fp = os.path.join(C.STAGE0_DIR, fn)
        if os.path.exists(fp):
            os.remove(fp)

    new_tok = AutoTokenizer.from_pretrained(C.STAGE0_DIR)
    assert len(new_tok) == new_vocab, (len(new_tok), new_vocab)

    # --- 4. строим новые матрицы.
    # ВАЖНО: у mt5-base lm_head ОТДЕЛЬНЫЙ (не tied!) и обучен независимо от
    # входных эмбеддингов (другой масштаб норм). Пересаживаем обе матрицы с
    # одним и тем же маппингом, иначе выходная проекция ломается.
    old_lm = model.get_output_embeddings().weight.data  # [>=n_old, d]
    assert not torch.equal(old_lm[:10], old_emb[:10]), "ожидался отдельный lm_head"

    # кэш разбора новых кусков оригинальным токенайзером (общий для обеих матриц)
    init_ids = {}
    for kind, val in emb_src:
        if kind == "init" and val not in init_ids:
            init_ids[val] = base_tok.encode(val, add_special_tokens=False)

    def build(old_mat, name):
        new_mat = torch.empty(new_vocab, d, dtype=old_mat.dtype)
        gmean = old_mat[:n_old].mean(0)
        n_copy = n_init = n_fb = 0
        for new_id, (kind, val) in enumerate(emb_src):
            if kind == "copy":
                new_mat[new_id] = old_mat[val]; n_copy += 1
            else:
                ids = init_ids[val]
                if ids:
                    new_mat[new_id] = old_mat[torch.tensor(ids)].mean(0); n_init += 1
                else:
                    new_mat[new_id] = gmean; n_fb += 1
        print(f"{name}: copied={n_copy} mean-init={n_init} fallback={n_fb} "
              f"(norm mean new={new_mat[n_copy:n_copy + n_init].norm(dim=1).mean():.1f})")
        return new_mat

    new_emb = build(old_emb, "input_emb")
    new_lm = build(old_lm, "lm_head")

    # --- применяем к модели (lm_head держим ОТДЕЛЬНЫМ) ---
    model.config.tie_word_embeddings = False
    model.resize_token_embeddings(new_vocab)
    with torch.no_grad():
        model.get_input_embeddings().weight.copy_(new_emb)
        model.get_output_embeddings().weight.copy_(new_lm)
    model.config.vocab_size = new_vocab
    model.config.tie_word_embeddings = False
    model.save_pretrained(C.STAGE0_DIR)

    # --- round-trip проверка ---
    print("\n=== round-trip ===")
    for s in ["аԥсуа бызшәа", "Аҟәа ақалақь аҿы дыҟоуп",
              "Иисус аӡәырҩы дшырцәымӷызгьы"]:
        ids = new_tok(s).input_ids
        back = new_tok.decode(ids, skip_special_tokens=True)
        toks = new_tok.convert_ids_to_tokens(ids)
        ok = back.strip() == s
        print(f"{'OK ' if ok else 'BAD'} {s!r}\n    toks={toks}\n    back={back!r}")
    # денойзинг-сентинел
    enc = new_tok("Привет <extra_id_0> мир").input_ids
    print("sentinel encode:", enc, new_tok.convert_ids_to_tokens(enc))


if __name__ == "__main__":
    main()
