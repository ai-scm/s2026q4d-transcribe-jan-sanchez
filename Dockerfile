FROM python:3.12-slim-bookworm AS runtime

ENV PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg time \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt /opt/transcribe/requirements.txt
RUN pip install --no-cache-dir -r /opt/transcribe/requirements.txt

RUN HF_HUB_DISABLE_XET=1 python -c "from huggingface_hub import snapshot_download; \
    snapshot_download('Systran/faster-whisper-small', \
    revision='536b0662742c02347bc0e980a01041f333bce120', \
    local_dir='/opt/models/small', \
    allow_patterns=['config.json', 'model.bin', 'tokenizer.json', 'vocabulary.txt'])"

ENV HF_HUB_OFFLINE=1 \
    HF_HUB_DISABLE_TELEMETRY=1 \
    TRANSCRIBE_MODEL=/opt/models/small

COPY --chmod=755 src/transcribir.py /usr/local/bin/transcribir
WORKDIR /media
CMD ["sleep", "infinity"]

FROM runtime AS gpu
RUN pip install --no-cache-dir \
        nvidia-cublas-cu12==12.4.5.8 \
        nvidia-cuda-runtime-cu12==12.4.127 \
        nvidia-cudnn-cu12==9.1.0.70 \
    && printf '%s\n' \
        /usr/local/lib/python3.12/site-packages/nvidia/cublas/lib \
        /usr/local/lib/python3.12/site-packages/nvidia/cuda_runtime/lib \
        /usr/local/lib/python3.12/site-packages/nvidia/cudnn/lib \
        > /etc/ld.so.conf.d/whisper-cuda.conf \
    && ldconfig
ENV TRANSCRIBE_DEVICE=cuda

FROM runtime AS cpu
