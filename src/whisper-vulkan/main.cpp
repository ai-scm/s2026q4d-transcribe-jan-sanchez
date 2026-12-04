#include "ggml-backend.h"
#include "whisper.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

// Solo stdout forma parte del protocolo; los diagnósticos de whisper.cpp van a stderr.
static void log_message(ggml_log_level level, const char *message, void *data) {
    if (std::strstr(message, "failed to initialize Vulkan")) {
        *static_cast<bool *>(data) = true;
    }
    if (level >= GGML_LOG_LEVEL_WARN) {
        std::fputs(message, stderr);
    }
}

int main(int argc, char **argv) {
    if (argc != 7) {
        return 2;
    }
    const float max_audio_seconds = std::strtof(argv[6], nullptr);
    if (max_audio_seconds <= 0 || max_audio_seconds > 1200) {
        return 2;
    }
    const uint32_t max_samples = static_cast<uint32_t>(max_audio_seconds * WHISPER_SAMPLE_RATE);

    bool gpu_failed = false;
    whisper_log_set(log_message, &gpu_failed);
    unsetenv("GGML_VK_VISIBLE_DEVICES"); // Usar solo las GPU físicas aceptadas por GGML.
    auto vulkan = ggml_backend_reg_by_name("Vulkan");
    if (vulkan == nullptr || ggml_backend_reg_dev_count(vulkan) == 0) {
        std::fputs("No se detectó una GPU Radeon compatible con Vulkan.\n", stderr);
        return 1;
    }
    auto device = ggml_backend_reg_dev_get(vulkan, 0);
    auto context_options = whisper_context_default_params();
    context_options.use_gpu = true;
    context_options.gpu_device = 0;
    std::unique_ptr<whisper_context, decltype(&whisper_free)> model(
        whisper_init_from_file_with_params(argv[1], context_options), whisper_free);
    if (!model || gpu_failed) {
        return 1;
    }

    auto options = whisper_full_default_params(WHISPER_SAMPLING_BEAM_SEARCH);
    options.n_threads = std::atoi(argv[2]);
    options.language = argv[3];
    options.beam_search.beam_size = std::atoi(argv[4]);
    options.no_context = true;
    options.print_progress = false;
    options.vad = argv[5][0] != '\0';
    options.vad_model_path = argv[5];
    std::printf("Vulkan\t%s\n", ggml_backend_dev_description(device));
    std::fflush(stdout);

    // Cada solicitud contiene el número de muestras y luego el PCM float32 nativo.
    // Una línea vacía delimita la respuesta del bloque, incluso si no contiene voz.
    std::vector<float> audio;
    uint32_t samples;
    while (std::fread(&samples, sizeof(samples), 1, stdin) == 1) {
        if (samples == 0 || samples > max_samples) {
            return 2;
        }
        audio.resize(samples);
        if (std::fread(audio.data(), sizeof(float), samples, stdin) != samples ||
            whisper_full(model.get(), options, audio.data(), samples) != 0 || gpu_failed) {
            return 1;
        }
        for (int i = 0; i < whisper_full_n_segments(model.get()); ++i) {
            std::printf("%lld\t%lld\t",
                static_cast<long long>(whisper_full_get_segment_t0(model.get(), i)),
                static_cast<long long>(whisper_full_get_segment_t1(model.get(), i)));
            for (auto text = whisper_full_get_segment_text(model.get(), i); *text; ++text) {
                std::putchar(*text == '\n' || *text == '\r' ? ' ' : *text);
            }
            std::putchar('\n');
        }
        std::putchar('\n');
        std::fflush(stdout);
    }
    return std::ferror(stdin) ? 1 : 0;
}
