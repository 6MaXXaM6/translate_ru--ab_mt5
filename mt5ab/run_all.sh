#!/usr/bin/env bash
# Полный прогон пайплайна Русско->Абхазский (mT5 с переделанным словарём).
# Запуск:  bash run_all.sh
# Можно прерывать (Ctrl-C) и запускать заново — завершённые этапы пропускаются,
# незавершённое обучение продолжается с последнего чекпоинта.
set -euo pipefail

cd "$(dirname "$0")"
source ../cs_dl/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false
mkdir -p logs

# ---- гиперпараметры (полный бюджет ~10-14ч на RTX 4060 8GB) ----
PRETRAIN_STEPS=25000      # денойзинг-претрейн на абхазском моно
FT_EPOCHS=5               # supervised finetune ru->ab
BS=8                      # размер микробатча (под 8GB)
PRE_ACCUM=2              # эффективный батч претрейна = BS*PRE_ACCUM = 16
FT_ACCUM=1             # эффективный батч finetune  = BS*FT_ACCUM  = 32

log() { echo -e "\n========== $* ==========\n"; }

# ---- этап 0: данные ----
if [[ -f data/parallel_train.tsv && -f data/mono_sample.txt ]]; then
  log "STAGE 0 (data) — уже готово, пропуск"
else
  log "STAGE 0: подготовка данных"; python 00_prepare_data.py 2>&1 | tee logs/00_data.log
fi

# ---- этап 1: абхазский SentencePiece ----
if [[ -f data/ab_sp.model ]]; then
  log "STAGE 1 (sentencepiece) — уже готово, пропуск"
else
  log "STAGE 1: обучение абхазского SentencePiece"; python 01_train_sp_abkhaz.py 2>&1 | tee logs/01_sp.log
fi

# ---- этап 2: хирургия словаря + инициализация эмбеддингов ----
if [[ -f weights/stage0_init/model.safetensors ]]; then
  log "STAGE 2 (vocab surgery) — уже готово, пропуск"
else
  log "STAGE 2: хирургия словаря mT5 + lm_head"; python 02_build_tokenizer_and_model.py 2>&1 | tee logs/02_build.log
fi

# ---- этап 3: денойзинг-претрейн на моно ----
if [[ -f weights/stage1_mono/model.safetensors ]]; then
  log "STAGE 3 (mono pretrain) — уже готово, пропуск"
else
  RESUME=""
  [[ -d weights/stage1_mono_ckpt && -n "$(ls -A weights/stage1_mono_ckpt 2>/dev/null)" ]] && RESUME="--resume"
  log "STAGE 3: денойзинг-претрейн ($PRETRAIN_STEPS шагов) $RESUME"
  python 03_pretrain_mono.py --max_steps $PRETRAIN_STEPS --bs $BS --grad_accum $PRE_ACCUM $RESUME 2>&1 | tee -a logs/03_pretrain.log
fi

# ---- этап 4: supervised finetune ru->ab ----
if [[ -f weights/stage2_final/model.safetensors ]]; then
  log "STAGE 4 (finetune) — уже готово, пропуск"
else
  RESUME=""
  [[ -d weights/stage2_final_ckpt && -n "$(ls -A weights/stage2_final_ckpt 2>/dev/null)" ]] && RESUME="--resume"
  log "STAGE 4: finetune ru->ab ($FT_EPOCHS эпох) $RESUME"
  python 04_finetune_parallel.py --epochs $FT_EPOCHS --bs $BS --grad_accum $FT_ACCUM $RESUME 2>&1 | tee -a logs/04_finetune.log
fi

# ---- этап 5: оценка BLEU ----
log "STAGE 5: оценка BLEU на валидации (sacrebleu)"
python 05_eval.py --model weights/stage2_final --n 1000 2>&1 | tee logs/05_eval.log

log "ГОТОВО. Финальные веса: weights/stage2_final"
