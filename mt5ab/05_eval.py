"""Этап 5: оценка BLEU (sacrebleu) на отложенной валидации ru->ab.

Считаем так же, как контест: BLEU по каждому примеру, потом среднее
арифметическое (а также корпусный BLEU для справки).

Запуск:
  python 05_eval.py --model weights/stage2_final --n 500
"""
import argparse

import sacrebleu
import torch
from transformers import AutoTokenizer, MT5ForConditionalGeneration

import config as C


def load_val(n):
    src, ref = [], []
    with open(C.VAL_TSV, encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) == 2:
                src.append(parts[0]); ref.append(parts[1])
            if len(src) >= n:
                break
    return src, ref


@torch.no_grad()
def translate(model, tok, texts, bs=32, num_beams=4, max_new=128):
    out = []
    dev = model.device
    for i in range(0, len(texts), bs):
        batch = texts[i:i + bs]
        enc = tok(batch, return_tensors="pt", padding=True, truncation=True,
                  max_length=C.MAX_LEN).to(dev)
        gen = model.generate(**enc, num_beams=num_beams, max_new_tokens=max_new)
        out.extend(tok.batch_decode(gen, skip_special_tokens=True))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=C.STAGE2_DIR)
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--beams", type=int, default=4)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    model = MT5ForConditionalGeneration.from_pretrained(args.model).eval()
    if torch.cuda.is_available():
        model = model.cuda()

    src, ref = load_val(args.n)
    hyp = translate(model, tok, src, num_beams=args.beams)

    # per-sentence BLEU (как в контесте), затем среднее
    per = [sacrebleu.sentence_bleu(h, [r]).score for h, r in zip(hyp, ref)]
    avg = sum(per) / len(per)
    corpus = sacrebleu.corpus_bleu(hyp, [ref]).score
    print(f"examples: {len(src)}")
    print(f"mean sentence BLEU: {avg:.2f}")
    print(f"corpus BLEU:        {corpus:.2f}")
    for i in range(min(4, len(src))):
        print(f"\nRU : {src[i]}\nREF: {ref[i]}\nHYP: {hyp[i]}\nBLEU: {per[i]:.1f}")


if __name__ == "__main__":
    main()
