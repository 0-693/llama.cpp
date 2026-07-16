#include "common.h"
#include "llama-ext.h"
#include "llama.h"

#include <cuda_profiler_api.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <limits>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace {

struct bench_params {
    std::filesystem::path model;
    std::filesystem::path output;
    int32_t               prompt_batch    = 16;
    int32_t               sequence_length = 512;
    int32_t               n_ctx           = 65536;
    int32_t               n_batch         = 8192;
    int32_t               n_ubatch        = 8192;
    int32_t               warmup          = 3;
    int32_t               iterations      = 10;
    int32_t               n_gpu_layers    = -1;
    uint32_t              seed            = 1234;
    bool                  cuda_profiler   = false;
    std::vector<uint32_t> layers          = { 8, 15, 22, 29 };
};

void usage(const char * argv0) {
    std::fprintf(stderr,
                 "usage: %s --model ABS --output ABS [options]\n"
                 "  --prompt-batch N      sequences per decode (default: 16)\n"
                 "  --sequence-length N   tokens per sequence (default: 512)\n"
                 "  --n-ctx N             total context (default: 65536)\n"
                 "  --n-batch N           logical batch (default: 8192)\n"
                 "  --n-ubatch N          physical batch (default: 8192)\n"
                 "  --warmup N            untimed decodes (default: 3)\n"
                 "  --iterations N        timed decodes (default: 10)\n"
                 "  --layers CSV          post-layer outputs (default: 8,15,22,29)\n"
                 "  --seed N              deterministic token seed (default: 1234)\n"
                 "  --cuda-profiler       bracket timed decodes with cudaProfilerStart/Stop\n",
                 argv0);
}

bool parse_i32(const char * text, int32_t & value) {
    char * end        = nullptr;
    errno             = 0;
    const long parsed = std::strtol(text, &end, 10);
    if (errno != 0 || end == text || *end != '\0' || parsed < 0 || parsed > std::numeric_limits<int32_t>::max()) {
        return false;
    }
    value = (int32_t) parsed;
    return true;
}

bool parse_u32(const char * text, uint32_t & value) {
    char * end                 = nullptr;
    errno                      = 0;
    const unsigned long parsed = std::strtoul(text, &end, 10);
    if (errno != 0 || end == text || *end != '\0' || parsed > std::numeric_limits<uint32_t>::max()) {
        return false;
    }
    value = (uint32_t) parsed;
    return true;
}

bool parse_layers(const std::string & text, std::vector<uint32_t> & layers) {
    std::stringstream     stream(text);
    std::string           item;
    std::vector<uint32_t> parsed;
    while (std::getline(stream, item, ',')) {
        uint32_t layer = 0;
        if (item.empty() || !parse_u32(item.c_str(), layer)) {
            return false;
        }
        parsed.push_back(layer);
    }
    if (parsed.empty() || std::adjacent_find(parsed.begin(), parsed.end(), std::greater_equal<>()) != parsed.end()) {
        return false;
    }
    layers = std::move(parsed);
    return true;
}

bool parse_args(int argc, char ** argv, bench_params & params) {
    auto value = [&](int & index) -> const char * {
        if (index + 1 >= argc) {
            return nullptr;
        }
        return argv[++index];
    };

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--cuda-profiler") {
            params.cuda_profiler = true;
            continue;
        }
        if (arg == "-h" || arg == "--help") {
            usage(argv[0]);
            std::exit(0);
        }
        const char * next = value(i);
        if (next == nullptr) {
            return false;
        }
        if (arg == "--model") {
            params.model = next;
        } else if (arg == "--output") {
            params.output = next;
        } else if (arg == "--prompt-batch") {
            if (!parse_i32(next, params.prompt_batch)) {
                return false;
            }
        } else if (arg == "--sequence-length") {
            if (!parse_i32(next, params.sequence_length)) {
                return false;
            }
        } else if (arg == "--n-ctx") {
            if (!parse_i32(next, params.n_ctx)) {
                return false;
            }
        } else if (arg == "--n-batch") {
            if (!parse_i32(next, params.n_batch)) {
                return false;
            }
        } else if (arg == "--n-ubatch") {
            if (!parse_i32(next, params.n_ubatch)) {
                return false;
            }
        } else if (arg == "--warmup") {
            if (!parse_i32(next, params.warmup)) {
                return false;
            }
        } else if (arg == "--iterations") {
            if (!parse_i32(next, params.iterations)) {
                return false;
            }
        } else if (arg == "--seed") {
            if (!parse_u32(next, params.seed)) {
                return false;
            }
        } else if (arg == "--layers") {
            if (!parse_layers(next, params.layers)) {
                return false;
            }
        } else {
            return false;
        }
    }

    const int64_t tokens = (int64_t) params.prompt_batch * params.sequence_length;
    return params.model.is_absolute() && params.output.is_absolute() && params.prompt_batch > 0 &&
           params.sequence_length > 0 && params.n_ctx >= tokens && params.n_batch >= tokens && params.n_ubatch > 0 &&
           params.n_ubatch <= params.n_batch && params.warmup > 0 && params.iterations > 0;
}

double percentile(std::vector<double> values, double fraction) {
    std::sort(values.begin(), values.end());
    const double rank  = (values.size() - 1) * fraction;
    const size_t lower = (size_t) std::floor(rank);
    const size_t upper = std::min(lower + 1, values.size() - 1);
    const double part  = rank - lower;
    return values[lower] * (1.0 - part) + values[upper] * part;
}

bool validate_stats(const llama_embedding_output_stats & stats, int64_t tokens, size_t matrices, bool warmup) {
    const uint64_t expected_copies = stats.ubatch_count * matrices;
    const uint64_t expected_bytes  = (uint64_t) tokens * matrices * 2816 * sizeof(uint16_t);
    return stats.ubatch_count > 0 && stats.graph_compute_count == stats.ubatch_count &&
           stats.d2h_copy_count == expected_copies && stats.d2h_bytes == expected_bytes &&
           stats.output_sync_count == 1 && stats.host_buffer_pinned == 1 &&
           (warmup || stats.host_buffer_resize_count == 0);
}

struct run_result {
    double                       milliseconds = 0.0;
    llama_embedding_output_stats stats;
};

bool run_decode(llama_context *               ctx,
                llama_batch &                 batch,
                const std::vector<uint32_t> & layers,
                bool                          warmup,
                run_result &                  result) {
    llama_memory_clear(llama_get_memory(ctx), false);
    const auto start = std::chrono::steady_clock::now();
    if (llama_decode(ctx, batch) != 0) {
        return false;
    }

    const uint16_t *              final_output = nullptr;
    std::vector<const uint16_t *> layer_outputs(layers.size(), nullptr);
    if (!llama_get_embeddings_bf16_outputs(ctx, layers.data(), layers.size(), &final_output, layer_outputs.data()) ||
        final_output == nullptr ||
        std::find(layer_outputs.begin(), layer_outputs.end(), nullptr) != layer_outputs.end()) {
        return false;
    }
    const auto end = std::chrono::steady_clock::now();

    if (!llama_get_last_embedding_output_stats(ctx, &result.stats) ||
        !validate_stats(result.stats, batch.n_tokens, layers.size() + 1, warmup)) {
        return false;
    }
    result.milliseconds = std::chrono::duration<double, std::milli>(end - start).count();
    return true;
}

bool write_report(const bench_params & params, const std::vector<run_result> & results) {
    std::vector<double> durations;
    durations.reserve(results.size());
    uint64_t total_ubatches              = 0;
    uint64_t total_graphs                = 0;
    uint64_t total_d2h_copies            = 0;
    uint64_t total_d2h_bytes             = 0;
    uint64_t total_output_syncs          = 0;
    uint64_t total_pinned_output_buffers = 0;
    for (const auto & result : results) {
        durations.push_back(result.milliseconds);
        total_ubatches += result.stats.ubatch_count;
        total_graphs += result.stats.graph_compute_count;
        total_d2h_copies += result.stats.d2h_copy_count;
        total_d2h_bytes += result.stats.d2h_bytes;
        total_output_syncs += result.stats.output_sync_count;
        total_pinned_output_buffers += result.stats.host_buffer_pinned;
    }

    const double total_ms = std::accumulate(durations.begin(), durations.end(), 0.0);
    const double items_s  = (double) params.prompt_batch * params.iterations * 1000.0 / total_ms;
    const double tokens_s =
        (double) params.prompt_batch * params.sequence_length * params.iterations * 1000.0 / total_ms;

    std::ofstream output(params.output);
    if (!output) {
        return false;
    }
    output << std::fixed << std::setprecision(6);
    output << "{\n  \"schema_version\": \"gemma4_llamacpp_core_bench.v1\",\n  \"result\": \"PASS\",\n";
    output << "  \"config\": {\"prompt_batch\": " << params.prompt_batch
           << ", \"sequence_length\": " << params.sequence_length << ", \"n_ctx\": " << params.n_ctx
           << ", \"n_batch\": " << params.n_batch << ", \"n_ubatch\": " << params.n_ubatch
           << ", \"warmup\": " << params.warmup << ", \"iterations\": " << params.iterations
           << ", \"cuda_profiler\": " << (params.cuda_profiler ? "true" : "false") << ", \"layers\": [";
    for (size_t i = 0; i < params.layers.size(); ++i) {
        output << (i == 0 ? "" : ", ") << params.layers[i];
    }
    output << "]},\n";
    output << "  \"timing\": {\"total_ms\": " << total_ms << ", \"mean_ms\": " << total_ms / durations.size()
           << ", \"median_ms\": " << percentile(durations, 0.5) << ", \"p90_ms\": " << percentile(durations, 0.9)
           << ", \"items_per_s\": " << items_s << ", \"tokens_per_s\": " << tokens_s << ", \"decode_ms\": [";
    for (size_t i = 0; i < durations.size(); ++i) {
        output << (i == 0 ? "" : ", ") << durations[i];
    }
    output << "]},\n";
    output << "  \"counters\": {\"ubatches\": " << total_ubatches << ", \"graph_computes\": " << total_graphs
           << ", \"d2h_copies\": " << total_d2h_copies << ", \"d2h_bytes\": " << total_d2h_bytes
           << ", \"output_syncs\": " << total_output_syncs
           << ", \"pinned_output_buffers\": " << total_pinned_output_buffers << "}\n}\n";
    return output.good();
}

}  // namespace

int main(int argc, char ** argv) {
    bench_params params;
    if (!parse_args(argc, argv, params)) {
        usage(argv[0]);
        return 2;
    }
    if (!std::filesystem::is_regular_file(params.model) ||
        !std::filesystem::is_directory(params.output.parent_path())) {
        std::fprintf(stderr, "model or output parent is missing\n");
        return 2;
    }

    llama_backend_init();
    llama_model_params model_params = llama_model_default_params();
    model_params.n_gpu_layers       = params.n_gpu_layers;
    model_params.split_mode         = LLAMA_SPLIT_MODE_NONE;
    model_params.main_gpu           = 0;
    llama_model * model             = llama_model_load_from_file(params.model.c_str(), model_params);
    if (model == nullptr) {
        std::fprintf(stderr, "model load failed\n");
        llama_backend_free();
        return 1;
    }
    if (!llama_model_supports_embeddings_layer_out(model)) {
        std::fprintf(stderr, "selected layer outputs are unsupported\n");
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }

    llama_context_params context_params = llama_context_default_params();
    context_params.n_ctx                = params.n_ctx;
    context_params.n_batch              = params.n_batch;
    context_params.n_ubatch             = params.n_ubatch;
    context_params.n_seq_max            = params.prompt_batch;
    context_params.n_outputs_max        = params.n_batch;
    context_params.pooling_type         = LLAMA_POOLING_TYPE_NONE;
    context_params.flash_attn_type      = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    context_params.embeddings           = false;
    llama_context * ctx                 = llama_init_from_model(model, context_params);
    if (ctx == nullptr) {
        std::fprintf(stderr, "context creation failed\n");
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }

    llama_set_embeddings_bf16(ctx, true);
    llama_set_embeddings_only(ctx, true);
    for (uint32_t layer : params.layers) {
        if (layer >= (uint32_t) llama_model_n_layer(model)) {
            std::fprintf(stderr, "layer index is out of range: %u\n", layer);
            llama_free(ctx);
            llama_model_free(model);
            llama_backend_free();
            return 2;
        }
        llama_set_embeddings_layer_out(ctx, layer, true);
    }

    const int32_t n_tokens = params.prompt_batch * params.sequence_length;
    llama_batch   batch    = llama_batch_init(n_tokens, 0, 1);
    const int32_t n_vocab  = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const auto    cleanup  = [&]() {
        llama_batch_free(batch);
        llama_free(ctx);
        llama_model_free(model);
        llama_backend_free();
    };
    if (n_vocab <= 0) {
        std::fprintf(stderr, "model vocabulary is empty\n");
        cleanup();
        return 1;
    }
    std::mt19937                           rng(params.seed);
    std::uniform_int_distribution<int32_t> token_dist(0, n_vocab - 1);
    for (int32_t seq = 0; seq < params.prompt_batch; ++seq) {
        for (int32_t pos = 0; pos < params.sequence_length; ++pos) {
            common_batch_add(batch, token_dist(rng), pos, { seq }, true);
        }
    }

    run_result warmup_result;
    for (int32_t i = 0; i < params.warmup; ++i) {
        if (!run_decode(ctx, batch, params.layers, true, warmup_result)) {
            std::fprintf(stderr, "warmup decode failed at iteration %d\n", i);
            cleanup();
            return 1;
        }
    }

    if (params.cuda_profiler && cudaProfilerStart() != cudaSuccess) {
        std::fprintf(stderr, "cudaProfilerStart failed\n");
        cleanup();
        return 1;
    }
    std::vector<run_result> results((size_t) params.iterations);
    for (int32_t i = 0; i < params.iterations; ++i) {
        if (!run_decode(ctx, batch, params.layers, false, results[(size_t) i])) {
            std::fprintf(stderr, "measured decode failed at iteration %d\n", i);
            if (params.cuda_profiler) {
                cudaProfilerStop();
            }
            cleanup();
            return 1;
        }
    }
    if (params.cuda_profiler && cudaProfilerStop() != cudaSuccess) {
        std::fprintf(stderr, "cudaProfilerStop failed\n");
        cleanup();
        return 1;
    }

    const bool wrote_report = write_report(params, results);
    cleanup();
    if (!wrote_report) {
        std::fprintf(stderr, "failed to write benchmark report\n");
        return 1;
    }
    return 0;
}
