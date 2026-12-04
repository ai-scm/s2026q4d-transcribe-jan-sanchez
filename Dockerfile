FROM python:3.12-slim-bookworm AS vulkan-builder
RUN echo 'deb http://deb.debian.org/debian bookworm-backports main' > /etc/apt/sources.list.d/backports.list \
    && apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates cmake g++ git make \
    && apt-get install -y --no-install-recommends -t bookworm-backports glslc libvulkan-dev \
    && rm -rf /var/lib/apt/lists/*
RUN git clone --branch v1.8.3 --depth 1 https://github.com/ggml-org/whisper.cpp.git /build/whisper.cpp \
    && test "$(git -C /build/whisper.cpp rev-parse HEAD)" = 2eeeba56e9edd762b4b38467bab96c2517163158
# Los encabezados de Bookworm no incluyen VK_EXT_layer_settings, que usa whisper.cpp.
RUN git clone --branch v1.4.313 --depth 1 https://github.com/KhronosGroup/Vulkan-Headers.git /build/vulkan-headers \
    && test "$(git -C /build/vulkan-headers rev-parse HEAD)" = 409c16be502e39fe70dd6fe2d9ad4842ef2c9a53
COPY src/whisper-vulkan/ /build/worker/
RUN cmake -S /build/worker -B /build/out -DCMAKE_BUILD_TYPE=Release \
        -DVulkan_INCLUDE_DIR=/build/vulkan-headers/include \
        -DBUILD_SHARED_LIBS=OFF -DGGML_NATIVE=OFF -DGGML_VULKAN=ON -DGGML_CUDA=OFF \
        -DWHISPER_BUILD_TESTS=OFF -DWHISPER_BUILD_EXAMPLES=OFF \
    && cmake --build /build/out --parallel 4 --target transcribir-vulkan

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
COPY --chmod=755 src/transcribir.py /usr/local/bin/transcribir

FROM runtime AS vulkan
RUN echo 'deb http://deb.debian.org/debian bookworm-backports main' > /etc/apt/sources.list.d/backports.list \
    && apt-get update \
    && apt-get install -y --no-install-recommends -t bookworm-backports libgomp1 libvulkan1 mesa-vulkan-drivers \
    && mkdir -p /etc/vulkan \
    && ln -s /usr/share/vulkan/icd.d/radeon_icd*.json /etc/vulkan/radeon.json \
    && test -r /etc/vulkan/radeon.json \
    && rm -rf /var/lib/apt/lists/*
RUN HF_HUB_OFFLINE=0 HF_HUB_DISABLE_XET=1 python -c "from huggingface_hub import hf_hub_download; \
    hf_hub_download('ggerganov/whisper.cpp', 'ggml-small-q5_1.bin', \
        revision='5359861c739e955e79d9a303bcbc70fb988958b1', local_dir='/opt/models/vulkan'); \
    hf_hub_download('ggml-org/whisper-vad', 'ggml-silero-v5.1.2.bin', \
        revision='9ffd54a1e1ee413ddf265af9913beaf518d1639b', local_dir='/opt/models/vulkan')"
ENV VK_DRIVER_FILES=/etc/vulkan/radeon.json \
    MESA_SHADER_CACHE_DIR=/tmp
COPY --from=vulkan-builder /build/out/transcribir-vulkan /usr/local/bin/transcribir-vulkan
COPY --chmod=755 src/transcribir.py /usr/local/bin/transcribir

FROM runtime AS cpu
COPY --chmod=755 src/transcribir.py /usr/local/bin/transcribir
