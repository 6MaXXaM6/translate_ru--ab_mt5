# Базовый образ из реестра Яндекса (pytorch уже в слое — собирается быстро).
FROM cr.yandex/crp2q2b12lka2f8enigt/pytorch/pytorch:2.8.0-cuda12.6-cudnn9-runtime

RUN apt-get update && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*

# Версии фиксируем точь-в-точь как при обучении: иначе backward-compat логика
# mT5 (отдельный lm_head / масштабирование) может отработать иначе.
RUN pip3 install --no-cache-dir \
    "transformers==5.9.0" \
    "accelerate==1.13.0" \
    "sentencepiece==0.2.1" \
    "protobuf"

WORKDIR /workspace
COPY . .

ENTRYPOINT ["python3", "solution.py"]
