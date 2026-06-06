"""Этап 4: supervised finetune ru->ab на параллельном корпусе.

Стартуем из stage1 (модель, уже «понимающая» абхазский после денойзинг-претрейна;
если его нет — из stage0). Учим переводить: вход — русский, цель — абхазский.
Пишем финальные веса в stage2.

Запуск:
  python 04_finetune_parallel.py --epochs 4 --bs 8 --grad_accum 4
"""
import argparse
import os

import sacrebleu
import torch
from datasets import load_dataset
from transformers import (AutoTokenizer, DataCollatorForSeq2Seq,
                          MT5ForConditionalGeneration, Seq2SeqTrainer,
                          Seq2SeqTrainingArguments, TrainerCallback)

import config as C


def load_watch_set(path, k=5):
    """Несколько отложенных пар (ru, ab) для глаз-валидации. Берём из val,
    значит на них модель не обучается."""
    pairs = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) == 2 and parts[0] and parts[1]:
                pairs.append((parts[0], parts[1]))
            if len(pairs) >= k:
                break
    return pairs


class WatchTranslateCallback(TrainerCallback):
    """Каждые `every` шагов переводит watch-набор, печатает и считает BLEU
    (sacrebleu, среднее по предложениям — как в контесте)."""

    def __init__(self, tok, pairs, every, save_dir=None):
        self.tok = tok
        self.pairs = pairs
        self.every = max(1, every)
        self.save_dir = save_dir

    def _translate(self, model):
        srcs = [s for s, _ in self.pairs]
        enc = self.tok(srcs, return_tensors="pt", padding=True,
                       truncation=True, max_length=C.MAX_LEN).to(model.device)
        was_training = model.training
        prev_cache = model.config.use_cache
        model.eval()
        model.config.use_cache = True
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=C.MAX_LEN, num_beams=4)
        model.config.use_cache = prev_cache
        if was_training:
            model.train()
        return self.tok.batch_decode(out, skip_special_tokens=True)

    def _report(self, model, step, epoch):
        hyps = self._translate(model)
        scores = []
        print(f"\n=== watch @ step {step} (epoch {epoch:.2f}) ===")
        for (src, ref), hyp in zip(self.pairs, hyps):
            b = sacrebleu.sentence_bleu(hyp, [ref]).score
            scores.append(b)
            print(f"  RU : {src}")
            print(f"  REF: {ref}")
            print(f"  HYP: {hyp}")
            print(f"  BLEU: {b:.1f}\n")
        print(f"=== watch mean BLEU: {sum(scores) / len(scores):.2f} ===\n")
        if self.save_dir is not None:
            model.save_pretrained(self.save_dir)
            self.tok.save_pretrained(self.save_dir)
            print(f"[saved] свежие веса -> {self.save_dir}")

    def on_step_end(self, args, state, control, model=None, **kw):
        if model is not None and state.global_step % self.every == 0:
            self._report(model, state.global_step, state.epoch)

    def on_train_end(self, args, state, control, model=None, **kw):
        if model is not None:
            self._report(model, state.global_step, state.epoch)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=float, default=4)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--grad_accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--init_from", default=C.STAGE1_DIR)
    ap.add_argument("--max_steps", type=int, default=-1)  # >0 переопределяет epochs (для smoke)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    init_dir = args.init_from if os.path.isdir(args.init_from) else C.STAGE0_DIR
    print("init from:", init_dir)
    tok = AutoTokenizer.from_pretrained(init_dir)
    model = MT5ForConditionalGeneration.from_pretrained(init_dir)
    model.config.use_cache = False

    ds = load_dataset(
        "csv", data_files={"train": C.TRAIN_TSV, "val": C.VAL_TSV},
        delimiter="\t", column_names=["ru", "ab"], quoting=3,
    )

    def tok_fn(batch):
        model_inputs = tok(batch["ru"], truncation=True, max_length=C.MAX_LEN)
        labels = tok(text_target=batch["ab"], truncation=True, max_length=C.MAX_LEN)
        model_inputs["labels"] = labels["input_ids"]
        return model_inputs

    ds = ds.map(tok_fn, batched=True, remove_columns=["ru", "ab"],
                num_proc=4, desc="tokenize")
    print("train:", len(ds["train"]), "val:", len(ds["val"]))

    collator = DataCollatorForSeq2Seq(tok, model=model, padding=True)

    # watch-набор: 5 предложений из val (на них не обучаемся), интервал = 1/3 эпохи
    watch_pairs = load_watch_set(C.VAL_TSV, k=5)
    eff_batch = args.bs * args.grad_accum
    steps_per_epoch = max(1, len(ds["train"]) // eff_batch)
    watch_every = max(1, steps_per_epoch // 3)
    print(f"watch: {len(watch_pairs)} предложений, каждые {watch_every} шагов "
          f"(~1/3 эпохи, эпоха={steps_per_epoch} шагов)")
    watch_cb = WatchTranslateCallback(tok, watch_pairs, watch_every,
                                      save_dir=C.STAGE2_DIR)

    smoke = args.max_steps > 0
    # checkpoint'ы трейнера — в том же ритме 1/3 эпохи
    step_freq = args.max_steps if smoke else watch_every

    targs = Seq2SeqTrainingArguments(
        output_dir=C.STAGE2_DIR + "_ckpt",
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.bs,
        per_device_eval_batch_size=args.bs,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        optim="adafactor",
        lr_scheduler_type="constant_with_warmup",
        warmup_steps=500,
        label_smoothing_factor=0.1,
        bf16=True,
        gradient_checkpointing=True,
        logging_steps=100,
        eval_strategy="steps",
        eval_steps=step_freq,
        save_steps=step_freq,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        dataloader_num_workers=4,
        report_to=[],
    )
    trainer = Seq2SeqTrainer(
        model=model, args=targs, data_collator=collator,
        train_dataset=ds["train"], eval_dataset=ds["val"],
        callbacks=[watch_cb],
    )
    trainer.train(resume_from_checkpoint=args.resume)
    trainer.save_model(C.STAGE2_DIR)
    tok.save_pretrained(C.STAGE2_DIR)
    print("saved stage2 ->", C.STAGE2_DIR)


if __name__ == "__main__":
    main()
