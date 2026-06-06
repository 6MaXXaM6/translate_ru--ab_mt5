"""Этап 3: денойзинг-претрейн (T5 span corruption) на абхазском моно.

Учим энкодер-декодер «понимать» абхазский: портим вход случайными спанами,
заменяя их сентинелами <extra_id_k>, и заставляем декодер восстановить спаны.
Это прежде всего обучает свежие эмбеддинги новых токенов и LM-беглость декодера.

Стартуем из stage0 (модель с новым словарём), пишем в stage1.
Запуск (пример):
  python 03_pretrain_mono.py --max_steps 30000 --bs 16 --grad_accum 2
"""
import argparse
import os

import numpy as np
import torch
from datasets import load_dataset
from transformers import (AutoTokenizer, MT5ForConditionalGeneration,
                          Seq2SeqTrainer, Seq2SeqTrainingArguments)

import config as C

NOISE_DENSITY = 0.15
MEAN_SPAN = 3.0


def random_spans_noise_mask(length, noise_density=NOISE_DENSITY, mean_span=MEAN_SPAN):
    """Булева маска (T5): какие позиции «зашумлены». Реализация из T5/flax."""
    num_noise = max(1, int(round(length * noise_density)))
    num_noise = min(num_noise, length - 1)
    num_spans = max(1, int(round(num_noise / mean_span)))

    def _rand_segments(n_items, n_segs):
        # делим n_items на n_segs положительных кусков
        pts = np.sort(np.random.choice(np.arange(1, n_items), n_segs - 1, replace=False)) \
            if n_segs > 1 else np.array([], dtype=int)
        bounds = np.concatenate([[0], pts, [n_items]])
        return np.diff(bounds)

    noise_lens = _rand_segments(num_noise, num_spans)
    nonnoise_lens = _rand_segments(length - num_noise, num_spans)
    # чередуем: nonnoise, noise, nonnoise, noise ...
    mask = np.zeros(length, dtype=bool)
    pos = 0
    for nn, nz in zip(nonnoise_lens, noise_lens):
        pos += nn
        mask[pos:pos + nz] = True
        pos += nz
    return mask


class T5SpanCollator:
    def __init__(self, tokenizer, max_len=C.MAX_LEN):
        self.tok = tokenizer
        self.max_len = max_len
        self.pad = tokenizer.pad_token_id
        self.eos = tokenizer.eos_token_id
        # id сентинелов <extra_id_k>
        self.sentinels = [tokenizer.encode(f"<extra_id_{i}>", add_special_tokens=False)[0]
                          for i in range(100)]

    def _corrupt(self, ids):
        ids = ids[: self.max_len - 1]
        L = len(ids)
        if L < 2:
            return ids + [self.eos], [self.sentinels[0], self.eos]
        mask = random_spans_noise_mask(L)
        inp, tgt = [], []
        si = 0
        i = 0
        prev = False
        while i < L:
            if mask[i]:
                if not prev:
                    inp.append(self.sentinels[si])
                    tgt.append(self.sentinels[si])
                    si = min(si + 1, len(self.sentinels) - 1)
                tgt.append(ids[i])
            else:
                inp.append(ids[i])
            prev = mask[i]
            i += 1
        inp.append(self.eos)
        tgt.append(self.eos)
        return inp, tgt

    def __call__(self, batch):
        inputs, labels = [], []
        for ex in batch:
            inp, tgt = self._corrupt(ex["input_ids"])
            inputs.append(inp)
            labels.append(tgt)
        maxi = max(len(x) for x in inputs)
        maxl = max(len(x) for x in labels)
        input_ids = torch.full((len(batch), maxi), self.pad, dtype=torch.long)
        attn = torch.zeros((len(batch), maxi), dtype=torch.long)
        lab = torch.full((len(batch), maxl), -100, dtype=torch.long)
        for j, (a, b) in enumerate(zip(inputs, labels)):
            input_ids[j, : len(a)] = torch.tensor(a)
            attn[j, : len(a)] = 1
            lab[j, : len(b)] = torch.tensor(b)
        return {"input_ids": input_ids, "attention_mask": attn, "labels": lab}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max_steps", type=int, default=40000)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--grad_accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(C.STAGE0_DIR)
    model = MT5ForConditionalGeneration.from_pretrained(C.STAGE0_DIR)
    model.config.use_cache = False

    ds = load_dataset("text", data_files=C.MONO_SAMPLE, split="train")

    def tok_fn(ex):
        return tok(ex["text"], truncation=True, max_length=C.MAX_LEN,
                   add_special_tokens=False)

    ds = ds.map(tok_fn, batched=True, remove_columns=["text"],
                num_proc=4, desc="tokenize")
    ds = ds.filter(lambda e: len(e["input_ids"]) >= 5, num_proc=4)
    print("pretrain examples:", len(ds))

    collator = T5SpanCollator(tok)

    targs = Seq2SeqTrainingArguments(
        output_dir=C.STAGE1_DIR + "_ckpt",
        max_steps=args.max_steps,
        per_device_train_batch_size=args.bs,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        optim="adafactor",
        lr_scheduler_type="constant_with_warmup",
        warmup_steps=1000,
        bf16=True,
        gradient_checkpointing=True,
        logging_steps=100,
        save_steps=5000,
        save_total_limit=2,
        dataloader_num_workers=4,
        report_to=[],
    )
    trainer = Seq2SeqTrainer(
        model=model, args=targs, train_dataset=ds, data_collator=collator,
    )
    trainer.train(resume_from_checkpoint=args.resume)
    trainer.save_model(C.STAGE1_DIR)
    tok.save_pretrained(C.STAGE1_DIR)
    print("saved stage1 ->", C.STAGE1_DIR)


if __name__ == "__main__":
    main()
