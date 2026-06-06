"""Этап 0: подготовка данных.

- Параллельный корпус -> train/val TSV (ru<TAB>ab), с фильтрацией мусора.
- Моно-корпус -> подвыборка строк для SentencePiece и претрейна.
"""
import csv
import random

import pandas as pd

import config as C
import os

os.makedirs(C.DATA_DIR, exist_ok=True)
random.seed(C.SEED)


def clean_pairs():
    df = pd.read_csv(C.PARALLEL_CSV).dropna()
    df["ru"] = df["ru"].str.strip()
    df["ab"] = df["ab"].str.strip()
    # выкидываем дупликаты если есть
    df = df.drop_duplicates(subset=["ru", "ab"]).reset_index(drop=True)
    return df


def main():
    df = clean_pairs()
    idx = list(range(len(df)))
    
    # разбиваем на train/val чтобы дальше удобнее работать с датасетом через load_dataset("csv")
    random.shuffle(idx)
    val_idx = set(idx[: C.VAL_SIZE])
    with open(C.TRAIN_TSV, "w", encoding="utf-8") as ftr, \
         open(C.VAL_TSV, "w", encoding="utf-8") as fva:
        for i, row in df.iterrows():
            line = f"{row.ru}\t{row.ab}\n"
            (fva if i in val_idx else ftr).write(line)
    n_val = len(val_idx)
    print(f"parallel: total={len(df)} train={len(df) - n_val} val={n_val}")

    # выборка моно берём строки больше 10 символов
    with open(C.MONO_TXT, encoding="utf-8") as f:
        total = sum(1 for _ in f)
    keep_p = min(1.0, C.MONO_SAMPLE_LINES / total)
    n = 0
    with open(C.MONO_TXT, encoding="utf-8") as f, \
         open(C.MONO_SAMPLE, "w", encoding="utf-8") as g:
        for line in f:
            line = line.strip()
            if len(line) < 10:
                continue
            if random.random() <= keep_p:
                g.write(line + "\n")
                n += 1
    print(f"mono: total={total} sampled={n} -> {C.MONO_SAMPLE}")


if __name__ == "__main__":
    main()
