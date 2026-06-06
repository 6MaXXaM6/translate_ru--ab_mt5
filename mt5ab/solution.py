"""Решение: дообученный mT5 (переделанный словарь) ru -> ab.

Вход:  /workspace/input.pickle  — список {"rid": int, "src": str}
Выход: /workspace/output.json   — список {"rid": int, "translation": str}
Веса:  /workspace/weights       — финальная модель stage2.
"""
import json
import os
import pickle
import re

import torch
from transformers import AutoTokenizer, MT5ForConditionalGeneration

_SENTINEL = re.compile(r"<extra_id_\d+>")


def clean(text):
    # на всякий случай убираем возможные служебные сентинелы и лишние пробелы
    return _SENTINEL.sub("", text).strip()

MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "weights")
MAX_LEN = 128
MAX_NEW_TOKENS = 160
BATCH_SIZE = 32
NUM_BEAMS = 5


def main():
    in_path = "input.pickle" if os.path.exists("input.pickle") else "/workspace/input.pickle"
    with open(in_path, "rb") as f:
        rows = pickle.load(f)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = MT5ForConditionalGeneration.from_pretrained(
        MODEL_DIR, dtype=torch.bfloat16 if device == "cuda" else torch.float32
    ).to(device).eval()

    # сохраняем исходный порядок rid
    results = []
    for i in range(0, len(rows), BATCH_SIZE):
        batch = rows[i:i + BATCH_SIZE]
        src = [r["src"] for r in batch]
        enc = tok(src, return_tensors="pt", padding=True, truncation=True,
                  max_length=MAX_LEN).to(device)
        with torch.no_grad():
            gen = model.generate(
                **enc, num_beams=NUM_BEAMS, max_new_tokens=MAX_NEW_TOKENS,
                length_penalty=1.0, no_repeat_ngram_size=3, early_stopping=True,
            )
        out = tok.batch_decode(gen, skip_special_tokens=True)
        for r, t in zip(batch, out):
            results.append({"rid": r["rid"], "translation": clean(t)})

    # пишем рядом с input и в /workspace/out (на случай разных контрактов)
    for path in ["output.json", "/workspace/output.json", "/workspace/out/output.json"]:
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True) if os.path.dirname(path) else None
            with open(path, "w", encoding="utf-8") as f:
                json.dump(results, f, ensure_ascii=False)
        except OSError:
            pass


if __name__ == "__main__":
    main()
