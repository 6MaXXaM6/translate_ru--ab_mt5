"""Общий конфиг пайплайна Русско->Абхазский на базе mT5.

Идея: берём google/mt5-base, вырезаем из его SentencePiece-словаря арабские и
китайские куски (они нам не нужны и занимают огромную долю эмбеддингов), на их
место вставляем абхазские subword-куски, обученные на ab-mono.txt. Эмбеддинги
новых токенов инициализируем как среднее эмбеддингов их составляющих по исходному
токенайзеру mT5 (тёплый старт). Дальше: денойзинг-претрейн на абхазском моно,
затем supervised finetune ru->ab на параллельном корпусе.
"""
import os

# --- Пути ---
ROOT = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(ROOT)

PARALLEL_CSV = os.path.join(PROJECT, "ab", "ab-ru-parallel.csv")
MONO_TXT = os.path.join(PROJECT, "ab", "ab-mono.txt")

DATA_DIR = os.path.join(ROOT, "data")
WEIGHTS_DIR = os.path.join(ROOT, "weights")

# Артефакты этапов
SP_PREFIX = os.path.join(DATA_DIR, "ab_sp")          # 01: абхазский SentencePiece
SP_MODEL = SP_PREFIX + ".model"
STAGE0_DIR = os.path.join(WEIGHTS_DIR, "stage0_init")  # 02: модель с новым словарём
STAGE1_DIR = os.path.join(WEIGHTS_DIR, "stage1_mono")  # 03: после моно-претрейна
STAGE2_DIR = os.path.join(WEIGHTS_DIR, "stage2_final") # 04: финальная ru->ab

TRAIN_TSV = os.path.join(DATA_DIR, "parallel_train.tsv")
VAL_TSV = os.path.join(DATA_DIR, "parallel_val.tsv")
MONO_SAMPLE = os.path.join(DATA_DIR, "mono_sample.txt")

# --- Базовая модель ---
BASE_MODEL = "google/mt5-base"

# --- Токенайзер ---
AB_SP_VOCAB = 16000          # сколько абхазских кусков обучаем

# --- Данные ---
VAL_SIZE = 2000
MONO_SAMPLE_LINES = 1_000_000   # подвыборка моно для претрейна (из 3.3M)
MAX_LEN = 128

SEED = 42
