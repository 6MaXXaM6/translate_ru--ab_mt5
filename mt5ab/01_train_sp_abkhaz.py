"""Этап 1: обучаем абхазский SentencePiece (unigram, как у mT5).

Источник — моно-подвыборка + абхазская сторона параллельного корпуса, чтобы
покрыть и общую лексику, и доменную. character_coverage=1.0, чтобы гарантированно
попали все спец-буквы абхазского алфавита (ӷӡқҟԥҭҳҵҷҽҿҩџьәҕҧ ...).
"""
import os
import sentencepiece as spm

import config as C

CORPUS = os.path.join(C.DATA_DIR, "sp_corpus.txt")


def build_corpus():
    n = 0
    with open(CORPUS, "w", encoding="utf-8") as out:
        with open(C.MONO_SAMPLE, encoding="utf-8") as f:
            for line in f:
                out.write(line)
                n += 1
        # абхазская сторона параллельного корпуса
        for tsv in (C.TRAIN_TSV,):
            with open(tsv, encoding="utf-8") as f:
                for line in f:
                    parts = line.rstrip("\n").split("\t")
                    if len(parts) == 2:
                        out.write(parts[1] + "\n")
                        n += 1
    print(f"sp corpus lines: {n}")


def main():
    build_corpus()
    spm.SentencePieceTrainer.train(
        input=CORPUS,
        model_prefix=C.SP_PREFIX,
        vocab_size=C.AB_SP_VOCAB,
        model_type="unigram",
        character_coverage=1.0,
        input_sentence_size=2_000_000,
        shuffle_input_sentence=True,
        num_threads=os.cpu_count(),
        train_extremely_large_corpus=False,
        normalization_rule_name="nmt_nfkc",   # как у mT5
        byte_fallback=True,
        unk_id=2, bos_id=-1, eos_id=1, pad_id=0,
    )
    sp = spm.SentencePieceProcessor(model_file=C.SP_MODEL)
    print("trained ab sp pieces:", sp.get_piece_size())
    for s in ["Абхазия", "аԥсуа бызшәа", "Аҟәа ақалақь аҿы"]:
        print(repr(s), "->", sp.encode(s, out_type=str))
    os.remove(CORPUS)


if __name__ == "__main__":
    main()
