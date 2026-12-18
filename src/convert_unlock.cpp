#include "gguf.h"
#include "ggml-backend.h"
#include "llama.h"
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <iterator>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#ifndef _WIN32
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif
#include <regex>
#ifdef _MSC_VER
#include <intrin.h>
#endif

using json = nlohmann::json;
namespace fs = std::filesystem;

// The index of the lowest set bit of a nonzero value, on compilers with and without __builtin_ctz.
static unsigned lowest_bit(uint32_t value) {
#ifdef _MSC_VER
    unsigned long index;
    _BitScanForward(&index, value);
    return static_cast<unsigned>(index);
#else
    return static_cast<unsigned>(__builtin_ctz(value));
#endif
}

// Set by --device gpu: the GPU may be any backend's (CUDA first), not CUDA's alone.
static bool any_gpu = false;

// Most tokens a Session reads in one batch. A GPU reads long prompts slightly
// faster in larger batches (see the serve-internal defaults).
static int prompt_batch = 256;

// Cache types of K and V in the generation contexts (SHINO_KV_TYPE, such as
// q8_0, or q8_0/q4_0 for K and V). llama.cpp rotates quantized K and V by a
// Walsh-Hadamard matrix before storing them, so one large channel spreads
// across the head instead of setting a whole block's scale. CUDA's flash
// attention, which quantized V needs, covers f16, q8_0 and q4_0 when K and V
// share the type; other pairs need GGML_CUDA_FA_ALL_QUANTS.
static ggml_type kv_type_k = GGML_TYPE_F16;
static ggml_type kv_type_v = GGML_TYPE_F16;

// Greedy replies check up to this many tokens copied from earlier text at
// once (prompt lookup, see lookup_draft). 0 turns it off.
static int lookup_tokens = 0;
// The fewest newest tokens that must match earlier text before guessing.
// Shorter matches are often common phrases, and wrong guesses cost time.
static int lookup_match = 3;

static constexpr const char * format = "inkling2-photon-verified-v4";
static constexpr const char * hiergen_format = "inkling2-photon-hiergen-v5";
static constexpr const char * portable_format = "photon-hiergen-portable-v1";
static constexpr const char * retrofit_format = "inkling2-photon-retrofit-v1";
static constexpr const char * retrofit_pooling_format = "inkling2-photon-retrofit-v2";
static constexpr const char * retrofit_split_pooling_format = "inkling2-photon-retrofit-v3";
static constexpr const char * reuse_format = "inkling2-photon-reuse-v3";
static constexpr const char * previous_format = "inkling2-photon-reuse-v2";
static constexpr int draft_tokens = 16;

static void require(bool ok, const char * message) {
    if (!ok) {
        throw std::runtime_error(message);
    }
}

// "f16", "q8_0", ... for SHINO_KV_TYPE, by ggml's own names.
static ggml_type kv_cache_type(const std::string & name) {
    for (const ggml_type type : {GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_Q8_0, GGML_TYPE_Q5_1, GGML_TYPE_Q5_0,
                                 GGML_TYPE_Q4_1, GGML_TYPE_Q4_0}) {
        if (name == ggml_type_name(type)) return type;
    }
    throw std::runtime_error("SHINO_KV_TYPE: unknown cache type " + name + " (f16, bf16, q8_0, q5_1, q5_0, q4_1, q4_0)");
}

// The K/V cache types a context uses, as its results report them.
static std::string kv_type_name(bool compact_kv = false) {
    const auto name = [compact_kv](ggml_type type) {
        return std::string(ggml_type_name(compact_kv && !ggml_is_quantized(type) ? GGML_TYPE_Q8_0 : type));
    };
    const auto k = name(kv_type_k), v = name(kv_type_v);
    return k == v ? k : k + "/" + v;
}

static int argument(const char * value, int min, int max) {
    size_t consumed = 0;
    const int number = std::stoi(value, &consumed);
    require(value[consumed] == '\0' && number >= min && number <= max,
            "integer argument outside the supported range");
    return number;
}

#ifdef _WIN32
// Declared here rather than through <windows.h>, whose macros (min, max,
// near, far) collide with ordinary names in this file.
extern "C" {
__declspec(dllimport) void * __stdcall CreateFileW(const wchar_t * name, unsigned long access, unsigned long share,
                                                   void * security, unsigned long disposition, unsigned long flags,
                                                   void * template_file);
__declspec(dllimport) void * __stdcall CreateFileMappingW(void * file, void * security, unsigned long protect,
                                                          unsigned long size_high, unsigned long size_low,
                                                          const wchar_t * name);
__declspec(dllimport) void * __stdcall MapViewOfFile(void * mapping, unsigned long access, unsigned long offset_high,
                                                     unsigned long offset_low, size_t bytes);
__declspec(dllimport) int __stdcall UnmapViewOfFile(const void * address);
__declspec(dllimport) int __stdcall CloseHandle(void * handle);
}
#endif

// A read-only view of a whole file. Rows are then copied without a system
// call each: through std::ifstream, the 22,000 token embeddings of a
// 1,000-line document took 0.7 s. The view shares the file's cached pages, so
// it adds no memory. Empty when the file cannot be mapped; callers then read
// through a stream.
class MappedFile {
public:
    explicit MappedFile(const fs::path & path) {
        std::error_code error;
        const auto bytes = fs::file_size(path, error);
        if (error || bytes == 0) return;
#ifdef _WIN32
        constexpr unsigned long generic_read = 0x80000000UL, share_read = 1, open_existing = 3,
                                normal = 0x80, page_readonly = 2, map_read = 4;
        void * file = CreateFileW(path.wstring().c_str(), generic_read, share_read, nullptr, open_existing,
                                  normal, nullptr);
        if (file == reinterpret_cast<void *>(static_cast<intptr_t>(-1))) return;
        void * mapping = CreateFileMappingW(file, nullptr, page_readonly, 0, 0, nullptr);
        CloseHandle(file);
        if (mapping == nullptr) return;
        // The view keeps the mapping alive after its handle is closed.
        start = static_cast<const char *>(MapViewOfFile(mapping, map_read, 0, 0, 0));
        CloseHandle(mapping);
#else
        const int file = open(path.c_str(), O_RDONLY);
        if (file < 0) return;
        void * view = mmap(nullptr, bytes, PROT_READ, MAP_SHARED, file, 0);
        close(file);
        if (view != MAP_FAILED) start = static_cast<const char *>(view);
#endif
        if (start != nullptr) size = bytes;
    }

    ~MappedFile() {
        if (start == nullptr) return;
#ifdef _WIN32
        UnmapViewOfFile(start);
#else
        munmap(const_cast<char *>(start), size);
#endif
    }

    MappedFile(const MappedFile &) = delete;
    MappedFile & operator=(const MappedFile &) = delete;

    explicit operator bool() const { return start != nullptr; }

    // `bytes` bytes at `offset`, or nullptr when the view does not hold them.
    const char * at(uint64_t offset, size_t bytes) const {
        return start != nullptr && offset <= size && bytes <= size - offset ? start + offset : nullptr;
    }

private:
    const char * start = nullptr;
    uint64_t size = 0;
};

// Run work(i) for each i below count on up to `workers` threads. The first
// exception any call throws is rethrown here, after every thread has ended.
template <typename Work>
static void parallel_for(size_t count, size_t workers, const Work & work) {
    workers = std::max<size_t>(1, std::min(workers, count));
    if (workers == 1) {
        for (size_t i = 0; i < count; ++i) work(i);
        return;
    }
    std::exception_ptr failure;
    std::mutex failure_lock;
    std::vector<std::thread> threads;
    threads.reserve(workers);
    for (size_t t = 0; t < workers; ++t) {
        threads.emplace_back([&, t]() {
            try {
                for (size_t i = t; i < count; i += workers) work(i);
            } catch (...) {
                std::lock_guard<std::mutex> hold(failure_lock);
                if (!failure) failure = std::current_exception();
            }
        });
    }
    for (auto & thread : threads) thread.join();
    if (failure) std::rethrow_exception(failure);
}

// Threads for CPU-side preparation such as chunk summaries. They run between
// graph computations, so they do not compete with llama.cpp's own threads.
static size_t preparation_threads() {
    return std::max(1u, std::min(8u, std::thread::hardware_concurrency()));
}

// Read only the GGUF directory. Each embedding row is read on demand from the
// same file that supplies the original quantized MoE and attention tensors.
class Weights {
public:
    explicit Weights(const fs::path & path, bool portable = false)
        : path(fs::canonical(path)), file(this->path, std::ios::binary), mapped(this->path) {
        require(bool(file), "could not open GGUF");
        std::unique_ptr<gguf_context, decltype(&gguf_free)> header(
            gguf_init_from_file(this->path.u8string().c_str(), {true, nullptr}), gguf_free);
        require(bool(header), "could not read GGUF metadata");
        const auto arch_key = gguf_find_key(header.get(), "general.architecture");
        require(arch_key >= 0 && gguf_get_kv_type(header.get(), arch_key) == GGUF_TYPE_STRING,
                "missing GGUF architecture");
        const std::string architecture = gguf_get_val_str(header.get(), arch_key);
        inkling_input = architecture == "inkling2_loop";
        require(portable || inkling_input,
                "this runtime expects the Unlock GGUF in inkling2_loop layout");
        const auto index = gguf_find_tensor(header.get(), "token_embd.weight");
        require(index >= 0, "GGUF has no token embedding");
        token_conditioned = gguf_find_tensor(header.get(), "per_layer_token_embd.weight") >= 0;
        const auto * shape = gguf_get_tensor_ne(header.get(), index);
        require(shape[0] > 0 && shape[0] <= 16384 && shape[1] > 0 &&
                    shape[2] == 1 && shape[3] == 1, "unsupported token embedding shape");
        if (inkling_input) {
            require(shape[0] == 2304 && shape[1] >= 200058,
                    "unexpected Inkling 2 Mini token embedding shape");
        }
        width = static_cast<int>(shape[0]);
        rows = shape[1];
        embedding_type = gguf_get_tensor_type(header.get(), index);
        offset = gguf_get_data_offset(header.get()) + gguf_get_tensor_offset(header.get(), index);
        row_bytes = ggml_row_size(embedding_type, width);
        const auto file_size = fs::file_size(this->path);
        require(offset <= file_size && static_cast<uint64_t>(rows) <= (file_size - offset) / row_bytes,
                "embedding rows extend beyond GGUF");
        for (int layer = 0; inkling_input && layer < 24; ++layer) {
            const std::string prefix = "blk." + std::to_string(layer) + ".";
            for (const char * name : {"ffn_gate_inp.weight", "ffn_gate_up_exps.weight",
                                      "ffn_down_exps.weight"}) {
                const auto tensor = gguf_find_tensor(header.get(), (prefix + name).c_str());
                require(tensor >= 0, "missing learned MoE tensor");
                const auto * moeshape = gguf_get_tensor_ne(header.get(), tensor);
                const bool router = std::strcmp(name, "ffn_gate_inp.weight") == 0;
                require((router ? moeshape[1] : moeshape[2]) == 128,
                        "unexpected Inkling 2 Mini MoE shape");
            }
        }
        identity = {{"path", this->path.u8string()}, {"bytes", file_size},
                    {"architecture", architecture}, {"width", width},
                    {"tensor_count", gguf_get_n_tensors(header.get())},
                    {"embedding_type", ggml_type_name(embedding_type)},
                    {"embedding_offset", offset}, {"embedding_rows", rows}};
    }


    // With a mapped file, embedding() and normalized_embedding() may run on
    // several threads at once after prepare_embeddings().
    bool concurrent_embeddings() const { return bool(mapped); }

    std::vector<float> embedding(llama_token token) {
        require(token >= 0 && token < rows, "token outside the GGUF embedding table");
        const uint64_t at = offset + row_bytes * static_cast<uint64_t>(token);
        const char * encoded = mapped.at(at, row_bytes);
        std::vector<char> buffer;
        if (encoded == nullptr) {
            file.seekg(at);
            buffer.resize(row_bytes);
            require(bool(file.read(buffer.data(), buffer.size())), "could not read token embedding");
            encoded = buffer.data();
        }
        std::vector<float> result(width);
        if (embedding_type == GGML_TYPE_F32) {
            std::memcpy(result.data(), encoded, row_bytes);
        } else {
            const auto convert = ggml_get_type_traits(embedding_type)->to_float;
            require(convert != nullptr, "unsupported token embedding quantization");
            convert(encoded, result.data(), width);
        }
        return result;
    }

    // Read what normalized_embedding() needs besides the rows.
    void prepare_embeddings() {
        if (!inkling_input || !embedding_norm.empty()) return;
        std::unique_ptr<gguf_context, decltype(&gguf_free)> header(
            gguf_init_from_file(path.u8string().c_str(), {true, nullptr}), gguf_free);
        require(bool(header), "could not read token normalization metadata");
        const auto norm = gguf_find_tensor(header.get(), "token_embd_norm.weight");
        const auto eps = gguf_find_key(header.get(), "inkling2_loop.attention.layer_norm_rms_epsilon");
        require(norm >= 0 && gguf_get_tensor_ne(header.get(), norm)[0] == width &&
                    gguf_get_tensor_ne(header.get(), norm)[1] == 1 &&
                    eps >= 0 && gguf_get_kv_type(header.get(), eps) == GGUF_TYPE_FLOAT32,
                "invalid source token normalization");
        const auto type = gguf_get_tensor_type(header.get(), norm);
        std::vector<char> data(ggml_row_size(type, width));
        file.seekg(gguf_get_data_offset(header.get()) + gguf_get_tensor_offset(header.get(), norm));
        require(bool(file.read(data.data(), data.size())), "could not read source token normalization");
        embedding_norm.resize(width);
        if (type == GGML_TYPE_F32) {
            std::memcpy(embedding_norm.data(), data.data(), data.size());
        } else {
            const auto convert = ggml_get_type_traits(type)->to_float;
            require(convert != nullptr, "unsupported source token normalization type");
            convert(data.data(), embedding_norm.data(), width);
        }
        embedding_epsilon = gguf_get_val_f32(header.get(), eps);
        require(std::isfinite(embedding_epsilon) && embedding_epsilon > 0,
                "invalid source token normalization epsilon");
    }

    std::vector<float> normalized_embedding(llama_token token) {
        if (!inkling_input) return embedding(token);
        prepare_embeddings();
        auto row = embedding(token);
        const double squared = std::inner_product(row.begin(), row.end(), row.begin(), 0.0);
        const auto inverse_rms = 1.0f / std::sqrt(static_cast<float>(squared / width) + embedding_epsilon);
        for (int column = 0; column < width; ++column) {
            row[column] = row[column] * inverse_rms * embedding_norm[column];
        }
        return row;
    }

    ~Weights() {
        if (out_galloc) ggml_gallocr_free(out_galloc);
        if (out_buffer) ggml_backend_buffer_free(out_buffer);
        if (out_ctx) ggml_free(out_ctx);
        if (out_backend) ggml_backend_free(out_backend);
    }

    std::vector<std::vector<float>> project_logits(const std::vector<float> & hiddens,
                                                   int count, int vocabulary, int threads) {
        require(count > 0 && hiddens.size() == static_cast<size_t>(count) * width,
                "invalid MTP hidden batch size");
        ensure_output_projection();
        require(vocabulary > 0 && vocabulary <= out_rows, "output projection vocabulary mismatch");
        if (out_set_n_threads && out_threads != threads) {
            out_set_n_threads(out_backend, threads);
            out_threads = threads;
        }
        std::vector<uint8_t> meta(ggml_tensor_overhead() * 8 + ggml_graph_overhead());
        ggml_init_params gparams{meta.size(), meta.data(), true};
        std::unique_ptr<ggml_context, decltype(&ggml_free)> gctx(ggml_init(gparams), ggml_free);
        require(bool(gctx), "could not allocate MTP projection graph context");
        ggml_tensor * input = ggml_new_tensor_2d(gctx.get(), GGML_TYPE_F32, width, count);
        ggml_set_input(input);
        ggml_tensor * logits = ggml_mul_mat(gctx.get(), out_weight, input);
        if (out_bias) {
            logits = ggml_add(gctx.get(), logits, out_bias);
        }
        ggml_set_output(logits);
        ggml_cgraph * graph = ggml_new_graph(gctx.get());
        ggml_build_forward_expand(graph, logits);
        require(ggml_gallocr_alloc_graph(out_galloc, graph),
                "could not allocate MTP projection compute graph");
        ggml_backend_tensor_set(input, hiddens.data(), 0,
                                static_cast<size_t>(count) * width * sizeof(float));
        require(ggml_backend_graph_compute(out_backend, graph) == GGML_STATUS_SUCCESS,
                "MTP output projection compute failed");
        std::vector<float> flat(static_cast<size_t>(count) * out_rows);
        ggml_backend_tensor_get(logits, flat.data(), 0, flat.size() * sizeof(float));
        std::vector<std::vector<float>> result;
        result.reserve(count);
        for (int i = 0; i < count; ++i) {
            const float * row = flat.data() + static_cast<size_t>(i) * out_rows;
            result.emplace_back(row, row + vocabulary);
        }
        return result;
    }

    fs::path path;
    int width = 0;
    bool token_conditioned = false;
    json identity;

private:
    void ensure_output_projection() {
        if (out_weight) {
            return;
        }
        std::unique_ptr<gguf_context, decltype(&gguf_free)> header(
            gguf_init_from_file(path.u8string().c_str(), {true, nullptr}), gguf_free);
        require(bool(header), "could not read GGUF metadata for MTP output projection");
        int64_t index = gguf_find_tensor(header.get(), "output.weight");
        if (index < 0) {
            index = gguf_find_tensor(header.get(), "token_embd.weight");
        }
        require(index >= 0, "GGUF has neither output.weight nor token_embd.weight");
        const auto * shape = gguf_get_tensor_ne(header.get(), index);
        require(shape[0] == width && shape[1] > 0 && shape[2] == 1 && shape[3] == 1,
                "unsupported output projection shape");
        const ggml_type w_type = gguf_get_tensor_type(header.get(), index);
        out_rows = shape[1];
        const size_t data_offset = gguf_get_data_offset(header.get());
        const size_t w_offset = data_offset + gguf_get_tensor_offset(header.get(), index);
        const size_t w_bytes = ggml_row_size(w_type, width) * static_cast<size_t>(out_rows);
        const auto file_size = fs::file_size(path);
        require(w_offset <= file_size && w_bytes <= file_size - w_offset,
                "output projection tensor extends beyond GGUF");

        const int64_t bias_index = gguf_find_tensor(header.get(), "output.bias");
        size_t bias_offset = 0;
        size_t bias_bytes = 0;
        ggml_type bias_type = GGML_TYPE_F32;
        if (bias_index >= 0) {
            const auto * bshape = gguf_get_tensor_ne(header.get(), bias_index);
            require(bshape[0] == out_rows && bshape[1] == 1 && bshape[2] == 1 && bshape[3] == 1,
                    "unsupported output.bias shape");
            bias_type = gguf_get_tensor_type(header.get(), bias_index);
            bias_offset = data_offset + gguf_get_tensor_offset(header.get(), bias_index);
            bias_bytes = ggml_row_size(bias_type, out_rows);
            require(bias_offset <= file_size && bias_bytes <= file_size - bias_offset,
                    "output bias tensor extends beyond GGUF");
        }

        ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        require(dev != nullptr, "CPU ggml backend unavailable for MTP output projection");
        out_backend = ggml_backend_dev_init(dev, nullptr);
        require(out_backend != nullptr, "could not initialize CPU ggml backend for MTP");
        if (ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev)) {
            out_set_n_threads = reinterpret_cast<ggml_backend_set_n_threads_t>(
                ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads"));
        }
        out_galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(out_backend));
        require(out_galloc != nullptr, "could not initialize MTP graph allocator");

        ggml_init_params wparams{ggml_tensor_overhead() * 4, nullptr, true};
        out_ctx = ggml_init(wparams);
        require(out_ctx != nullptr, "could not initialize MTP weight context");
        out_weight = ggml_new_tensor_2d(out_ctx, w_type, width, out_rows);
        if (bias_index >= 0) {
            out_bias = ggml_new_tensor_1d(out_ctx, bias_type, out_rows);
        }
        out_buffer = ggml_backend_alloc_ctx_tensors(out_ctx, out_backend);
        require(out_buffer != nullptr, "could not allocate MTP output projection weights");

        const auto load_tensor = [&](ggml_tensor * tensor, size_t file_offset, size_t total_bytes) {
            file.clear();
            file.seekg(static_cast<std::streamoff>(file_offset));
            constexpr size_t chunk_bytes = 4 * 1024 * 1024;
            std::vector<uint8_t> staging(std::min(total_bytes, chunk_bytes));
            size_t copied = 0;
            while (copied < total_bytes) {
                const size_t step_bytes = std::min(staging.size(), total_bytes - copied);
                require(bool(file.read(reinterpret_cast<char *>(staging.data()), step_bytes)),
                        "could not read GGUF output projection weights");
                ggml_backend_tensor_set(tensor, staging.data(), copied, step_bytes);
                copied += step_bytes;
            }
        };
        load_tensor(out_weight, w_offset, w_bytes);
        if (out_bias) {
            load_tensor(out_bias, bias_offset, bias_bytes);
        }
    }

    bool inkling_input = false;
    std::ifstream file;
    MappedFile mapped;
    std::vector<float> embedding_norm;
    float embedding_epsilon = 0.0f;
    int64_t rows = 0;
    size_t offset = 0;
    size_t row_bytes = 0;
    ggml_type embedding_type{};
    ggml_backend_t out_backend = nullptr;
    ggml_backend_set_n_threads_t out_set_n_threads = nullptr;
    ggml_gallocr_t out_galloc = nullptr;
    ggml_context * out_ctx = nullptr;
    ggml_backend_buffer_t out_buffer = nullptr;
    ggml_tensor * out_weight = nullptr;
    ggml_tensor * out_bias = nullptr;
    int64_t out_rows = 0;
    int out_threads = 0;
};

using Model = std::unique_ptr<llama_model, decltype(&llama_model_free)>;

struct GpuOptions {
    bool gpu = false;
    int gpu_layers = -1;
    int main_gpu = 0;
    llama_split_mode split_mode = LLAMA_SPLIT_MODE_LAYER;
    bool tensor_split_set = false;
    std::vector<float> tensor_split;
};

static std::vector<ggml_backend_dev_t> cuda_devices() {
    std::vector<ggml_backend_dev_t> devices;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        const auto device = ggml_backend_dev_get(i);
        if (std::string(ggml_backend_dev_name(device)).rfind("CUDA", 0) == 0) {
            devices.push_back(device);
        }
    }
    return devices;
}

struct ModelLayout {
    int physical_layers = 0;
    int logical_layers = 0;
    std::vector<size_t> layer_bytes;
    size_t output_bytes = 0;
};

static size_t tensor_bytes(const gguf_context * header, int64_t index) {
    const auto * shape = gguf_get_tensor_ne(header, index);
    return ggml_row_size(gguf_get_tensor_type(header, index), shape[0]) *
        static_cast<size_t>(shape[1]) * static_cast<size_t>(shape[2]) * static_cast<size_t>(shape[3]);
}

// Read the tensor sizes needed to place physical layers on the visible GPUs.
static ModelLayout model_layout(const fs::path & path) {
    std::unique_ptr<gguf_context, decltype(&gguf_free)> header(
        gguf_init_from_file(path.u8string().c_str(), {true, nullptr}), gguf_free);
    require(bool(header), "could not read GGUF metadata");
    const auto architecture_key = gguf_find_key(header.get(), "general.architecture");
    require(architecture_key >= 0 && gguf_get_kv_type(header.get(), architecture_key) == GGUF_TYPE_STRING,
            "missing GGUF architecture");
    const std::string architecture = gguf_get_val_str(header.get(), architecture_key);
    const auto count_key = gguf_find_key(header.get(), (architecture + ".block_count").c_str());
    require(count_key >= 0 && gguf_get_kv_type(header.get(), count_key) == GGUF_TYPE_UINT32,
            "missing GGUF block count");
    const int physical = static_cast<int>(gguf_get_val_u32(header.get(), count_key));
    require(physical > 0 && physical <= 4096, "invalid GGUF block count");
    ModelLayout layout;
    layout.physical_layers = physical;
    layout.logical_layers = physical;
    if (architecture == "inkling2_loop") {
        // The loop architecture repeats a core of physical blocks as extra cache slots.
        uint32_t passes = 0, begin = 0, end = 0;
        const auto loop_value = [&](const char * suffix, uint32_t & value) {
            const auto key = gguf_find_key(header.get(), (architecture + suffix).c_str());
            if (key < 0) return false;
            require(gguf_get_kv_type(header.get(), key) == GGUF_TYPE_UINT32,
                    "invalid GGUF loop metadata");
            value = gguf_get_val_u32(header.get(), key);
            return true;
        };
        require(loop_value(".loop.count", passes) && loop_value(".loop.start", begin) &&
                    loop_value(".loop.end", end) && passes >= 1 && begin < end &&
                    end <= static_cast<uint32_t>(physical),
                "invalid GGUF loop metadata");
        layout.logical_layers = physical + static_cast<int>((passes - 1) * (end - begin));
    }
    layout.layer_bytes.assign(physical, 0);
    for (int64_t index = 0; index < gguf_get_n_tensors(header.get()); ++index) {
        const char * name = gguf_get_tensor_name(header.get(), index);
        if (name == nullptr) continue;
        const size_t bytes = tensor_bytes(header.get(), index);
        if (std::strncmp(name, "blk.", 4) == 0) {
            char * stop = nullptr;
            const long layer = std::strtol(name + 4, &stop, 10);
            if (stop != name + 4 && *stop == '.' && layer >= 0 && layer < physical) {
                layout.layer_bytes[static_cast<size_t>(layer)] += bytes;
            }
        } else if (std::strncmp(name, "token_embd", 10) != 0 &&
                   std::strncmp(name, "per_layer_token_embd", 20) != 0) {
            // llama.cpp keeps the input embedding on the CPU and the output on the last GPU.
            layout.output_bytes += bytes;
        }
    }
    return layout;
}

// llama.cpp splits logical layers, but loop architectures expand a few physical
// blocks into many logical cache slots. A plain free-memory split would put
// every weight tensor on the first GPU, so pick a physical layer boundary that
// fits the visible GPU memory instead.
static std::vector<float> automatic_tensor_split(const ModelLayout & layout,
                                                 const std::vector<ggml_backend_dev_t> & devices) {
    const size_t count = devices.size();
    const int layers = layout.physical_layers;
    constexpr double reserve = 512.0 * 1024 * 1024;
    std::vector<double> usable(count);
    for (size_t i = 0; i < count; ++i) {
        ggml_backend_dev_props props{};
        ggml_backend_dev_get_props(devices[i], &props);
        usable[i] = std::max(static_cast<double>(props.memory_free) - reserve, 1.0);
    }
    std::vector<double> prefix(layers + 1, 0.0);
    for (int i = 0; i < layers; ++i) {
        prefix[i + 1] = prefix[i] + static_cast<double>(layout.layer_bytes[i]);
    }
    const auto group_bytes = [&](size_t device, int begin, int end) {
        return prefix[end] - prefix[begin] +
            (device + 1 == count ? static_cast<double>(layout.output_bytes) : 0.0);
    };
    const double unset = std::numeric_limits<double>::lowest();
    std::vector<std::vector<double>> best(count + 1, std::vector<double>(layers + 1, unset));
    std::vector<std::vector<int>> cut(count + 1, std::vector<int>(layers + 1, -1));
    best[0][0] = std::numeric_limits<double>::max();
    for (size_t device = 1; device <= count; ++device) {
        for (int end = 0; end <= layers; ++end) {
            for (int begin = 0; begin <= end; ++begin) {
                if (best[device - 1][begin] == unset) continue;
                const double score = std::min(best[device - 1][begin],
                    usable[device - 1] - group_bytes(device - 1, begin, end));
                if (score > best[device][end]) {
                    best[device][end] = score;
                    cut[device][end] = begin;
                }
            }
        }
    }
    std::vector<int> ends(count, 0);
    int end = layers;
    for (size_t device = count; device > 0; --device) {
        ends[device - 1] = end;
        end = cut[device][end];
    }
    require(end == 0, "could not split the model across the visible GPUs");
    const double active = layout.logical_layers + 1.0;
    std::vector<float> weights(count, 0.0f);
    double previous = 0.0;
    for (size_t device = 0; device + 1 < count; ++device) {
        const double boundary = ends[device] / active;
        weights[device] = static_cast<float>(boundary - previous);
        previous = boundary;
    }
    weights[count - 1] = static_cast<float>(1.0 - previous);
    return weights;
}

static Model load_model(const fs::path & path, const GpuOptions & options = {}) {
    auto params = llama_model_default_params();
    std::vector<ggml_backend_dev_t> devices;
    std::vector<float> tensor_split;
    if (options.gpu) {
        devices = cuda_devices();
        if (devices.empty() && any_gpu) {
            // With --device gpu and no CUDA device, take the first other GPU (Vulkan, for one), integrated ones included.
            ggml_backend_dev_t fallback = nullptr;
            for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
                const auto device = ggml_backend_dev_get(i);
                const auto type = ggml_backend_dev_type(device);
                if (type == GGML_BACKEND_DEVICE_TYPE_GPU || type == GGML_BACKEND_DEVICE_TYPE_IGPU) {
                    fallback = device;
                    break;
                }
            }
            if (fallback) devices.push_back(fallback);
        }
        require(!devices.empty() && llama_supports_gpu_offload(),
                any_gpu ? "PHOTON requires a visible GPU" : "PHOTON requires a visible CUDA GPU");
        require(!options.tensor_split_set || options.tensor_split.size() <= devices.size(),
                "tensor split has more weights than visible GPUs");
        std::vector<float> weights = options.tensor_split;
        if (!options.tensor_split_set && options.gpu_layers == -1 &&
            options.split_mode == LLAMA_SPLIT_MODE_LAYER && devices.size() >= 2) {
            const ModelLayout layout = model_layout(path);
            // Standard layer stacks use llama.cpp's own free-memory split.
            if (layout.logical_layers != layout.physical_layers) {
                weights = automatic_tensor_split(layout, devices);
            }
        }
        if (!weights.empty()) {
            // llama.cpp borrows llama_max_devices() values, including zero padding.
            tensor_split.assign(llama_max_devices(), 0.0f);
            std::copy(weights.begin(), weights.end(), tensor_split.begin());
            params.tensor_split = tensor_split.data();
        }
        params.split_mode = options.split_mode;
        params.main_gpu = options.main_gpu;
    }
    // An explicit empty device list keeps CPU mode from auto-selecting GPUs.
    devices.push_back(nullptr);
    params.devices = devices.data();
    params.n_gpu_layers = options.gpu ? options.gpu_layers : 0;
    params.load_mode = LLAMA_LOAD_MODE_MMAP;
    params.use_extra_bufts = false;
    Model model(llama_model_load_from_file(path.u8string().c_str(), params), llama_model_free);
    require(bool(model), "llama.cpp could not load the original Unlock model");
    return model;
}

class Session {
public:
    // max_outputs bounds the output rows of one batch (0: llama.cpp's default),
    // which sizes the compute graphs. With sequences > 1, further Sessions can
    // share this context (see below). Each llama context reserves its own
    // scheduler, compute buffer and thread pool, so spans that alternate share
    // one context instead of using two.
    Session(llama_model * model, int limit, int threads, bool embeddings = true, uint32_t max_outputs = 0,
            int rollback = 0, bool compact_kv = false, ggml_backend_sched_eval_callback callback = nullptr,
            void * callback_data = nullptr, int sequences = 1)
        : batch(nullptr, llama_batch_ext_free), active(std::make_shared<Session *>(this)) {
        width = llama_model_n_embd_inp(model);
        // Toggling llama.cpp's embedding output rebuilds the scheduler. A shared
        // context would do that at every switch between spans, so it reads the
        // final norm from the graph, as models with a projected output must.
        use_graph_hidden = embeddings && (sequences > 1 || llama_model_n_embd_out(model) != width);
        capture_graph_hidden = use_graph_hidden;
        output_embeddings = embeddings && !use_graph_hidden;
        auto params = llama_context_default_params();
        params.n_ctx = limit * sequences;
        params.n_seq_max = sequences;
        params.n_batch = std::min(limit, prompt_batch);
        params.n_ubatch = params.n_batch;
        // llama.cpp keeps at least one output row per sequence.
        params.n_outputs_max = max_outputs ? std::max(max_outputs, static_cast<uint32_t>(sequences)) : 0;
        params.n_threads = params.n_threads_batch = threads;
        params.n_rs_seq = rollback;
        // compact_kv halves a 16-bit cache when the full one does not fit; a
        // quantized choice of SHINO_KV_TYPE is already that small or smaller.
        params.type_k = compact_kv && !ggml_is_quantized(kv_type_k) ? GGML_TYPE_Q8_0 : kv_type_k;
        params.type_v = compact_kv && !ggml_is_quantized(kv_type_v) ? GGML_TYPE_Q8_0 : kv_type_v;
        params.embeddings = output_embeddings;
        params.pooling_type = LLAMA_POOLING_TYPE_NONE;
        require(!use_graph_hidden || !callback, "graph hidden extraction already uses the backend callback");
        params.cb_eval = use_graph_hidden ? read_graph_hidden : callback;
        params.cb_eval_user_data = use_graph_hidden ? active.get() : callback_data;
        auto * context = llama_init_from_model(model, params);
        require(context != nullptr, "could not allocate Inkling context");
        ctx.reset(context, llama_free);
        require(llama_n_ctx_seq(context) >= static_cast<unsigned>(limit), "could not allocate Inkling context");
        batch.reset(llama_batch_ext_init(context));
        require(bool(batch), "could not allocate Inkling batch");
        batch_size = params.n_batch;
    }

    // Sequence seq of owner's context, for logits only. It holds at most the
    // per-sequence capacity owner was created with.
    Session(const Session & owner, llama_seq_id seq)
        : ctx(owner.ctx), batch(llama_batch_ext_init(owner.ctx.get()), llama_batch_ext_free), active(owner.active),
          width(owner.width), batch_size(owner.batch_size), seq(seq) {
        require(seq > 0 && static_cast<uint32_t>(seq) < llama_n_seq_max(ctx.get()), "invalid shared Inkling sequence");
        require(bool(batch), "could not allocate Inkling batch");
    }

    void reset() {
        if (llama_n_seq_max(ctx.get()) > 1) {
            require(llama_memory_seq_rm(llama_get_memory(ctx.get()), seq, -1, -1), "could not clear Inkling sequence");
        } else {
            llama_memory_clear(llama_get_memory(ctx.get()), false);
        }
        position = 0;
    }

    void synchronize() {
        llama_synchronize(ctx.get());
    }

    // This sequence becomes a copy of another sequence of the same context:
    // its cache (copied at the next evaluation) and its position.
    void copy_from(const Session & other) {
        require(ctx == other.ctx && seq != other.seq, "a Session copies only another sequence of its context");
        auto * memory = llama_get_memory(ctx.get());
        require(llama_memory_seq_rm(memory, seq, -1, -1), "could not clear Inkling sequence");
        llama_memory_seq_cp(memory, other.seq, seq, -1, -1);
        position = other.position;
    }

    json state_footprint() const {
        return {{"positions", position}, {"capacity_positions", llama_n_ctx_seq(ctx.get())},
                {"serialized_sequence_bytes", llama_state_seq_get_size(ctx.get(), seq)}};
    }

    void step(llama_token token) {
        append(&token, 1);
    }

    void append(const llama_token * tokens, int count) {
        if (count <= 0) {
            return;
        }
        // Hidden states are read for the last token only. With embedding output
        // on, llama.cpp outputs every token of a batch, so the earlier tokens go
        // without it and the last one alone, and each batch needs one output row.
        if ((output_embeddings || capture_graph_hidden) && count > 1) {
            const bool embeddings = output_embeddings, capture = capture_graph_hidden;
            output_embeddings = capture_graph_hidden = false;
            feed(tokens, count - 1);
            output_embeddings = embeddings;
            capture_graph_hidden = capture;
            feed(tokens + count - 1, 1);
            return;
        }
        feed(tokens, count);
    }

    void feed(const llama_token * tokens, int count) {
        for (int start = 0; start < count; start += batch_size) {
            llama_batch_ext_clear(batch.get());
            const int length = std::min(batch_size, count - start);
            for (int i = 0; i < length; ++i) {
                attach(llama_batch_ext_add_token(batch.get(), seq, tokens[start + i]));
            }
            evaluate(length - 1);
        }
    }

    void append_draft(const llama_token * tokens, int count) {
        require(count > 0 && count <= batch_size, "invalid draft batch size");
        llama_batch_ext_clear(batch.get());
        for (int i = 0; i < count; ++i) {
            attach(llama_batch_ext_add_token(batch.get(), seq, tokens[i]));
            require(llama_batch_ext_set_output_logits(batch.get(), i, true), "could not request draft logits");
        }
        evaluate(count - 1);
    }

    std::vector<std::vector<float>> verify_batch(const llama_token * tokens, int count, int vocabulary) {
        append_draft(tokens, count);
        std::vector<std::vector<float>> result;
        result.reserve(count);
        for (int i = 0; i < count; ++i) {
            const float * scores = llama_get_logits_ith(ctx.get(), i);
            require(scores != nullptr, "runtime did not return verification batch logits");
            result.emplace_back(scores, scores + vocabulary);
        }
        return result;
    }

    bool truncate(llama_pos pos) {
        return discard_after(pos);
    }

    json teacher_rows(const std::vector<llama_token> & tokens, const std::vector<int> & positions,
                      int vocabulary, std::vector<float> & normalized) {
        json rows = json::array();
        size_t next = 0;
        for (int start = 0; start < static_cast<int>(tokens.size()) && next < positions.size();
             start += batch_size) {
            llama_batch_ext_clear(batch.get());
            const int length = std::min(batch_size, static_cast<int>(tokens.size()) - start);
            const size_t first = next;
            for (int i = 0; i < length; ++i) {
                attach(llama_batch_ext_add_token(batch.get(), seq, tokens[start + i]));
                if (next < positions.size() && positions[next] == start + i + 1) {
                    require(llama_batch_ext_set_output_logits(batch.get(), i, true),
                            "could not request teacher logits");
                    ++next;
                }
            }
            normalized.clear();
            evaluate(length - 1);
            const size_t output_rows = next - first + (next == first || positions[next - 1] != start + length);
            require(normalized.size() == output_rows * width, "unexpected native teacher state shape");
            for (size_t row = first; row < next; ++row) {
                const int offset = positions[row] - start - 1;
                const float * scores = llama_get_logits_ith(ctx.get(), offset);
                const float * hidden = normalized.data() + (row - first) * width;
                require(scores, "missing native teacher logits");
                rows.push_back({{"position", positions[row]},
                                {"logits", std::vector<float>(scores, scores + vocabulary)},
                                {"hidden", std::vector<float>(hidden, hidden + width)}});
            }
        }
        return rows;
    }

    bool discard_after(llama_pos first_rejected) {
        if (!llama_memory_seq_rm(llama_get_memory(ctx.get()), seq, first_rejected, -1)) {
            return false;
        }
        position = first_rejected;
        return true;
    }

    // The attention keys and values and the recurrent state of this
    // sequence, in host memory, to resume a later prompt with the same start.
    std::vector<uint8_t> save_state() const {
        std::vector<uint8_t> data(llama_state_seq_get_size(ctx.get(), seq));
        require(llama_state_seq_get_data(ctx.get(), data.data(), data.size(), seq) == data.size(),
                "could not save the Inkling state");
        return data;
    }

    // The sequence must be empty. On failure it is cleared again.
    bool load_state(const std::vector<uint8_t> & data, llama_pos positions) {
        if (!llama_state_seq_set_data(ctx.get(), data.data(), data.size(), seq)) {
            reset();
            return false;
        }
        position = positions;
        return true;
    }

    void step(const std::vector<float> & state) {
        require(static_cast<int>(state.size()) == width, "latent width mismatch");
        llama_batch_ext_clear(batch.get());
        const llama_embd embedding{state.data(), 1, state.size()};
        attach(llama_batch_ext_add_embd(batch.get(), seq, embedding));
        evaluate(0);
    }

    void append_latents(const std::vector<std::vector<float>> & states) {
        require(!states.empty(), "empty latent batch");
        for (size_t begin = 0; begin < states.size(); begin += batch_size) {
            const size_t end = std::min(states.size(), begin + batch_size);
            llama_batch_ext_clear(batch.get());
            for (size_t index = begin; index < end; ++index) {
                const auto & row = states[index];
                require(static_cast<int>(row.size()) == width, "latent width mismatch");
                attach(llama_batch_ext_add_embd(batch.get(), seq, {row.data(), 1, row.size()}));
            }
            evaluate(static_cast<int>(end - begin - 1));
        }
    }

    void prefill_latents(const std::vector<std::vector<float>> & states, bool final_batch, bool return_hidden = true) {
        const int count = static_cast<int>(states.size());
        require(count > 0, "empty latent prefill batch");
        const int intermediate = count - static_cast<int>(final_batch);
        capture_graph_hidden = false;
        output_embeddings = false;
        for (int start = 0; start < intermediate; start += batch_size) {
            llama_batch_ext_clear(batch.get());
            const int length = std::min(batch_size, intermediate - start);
            for (int i = 0; i < length; ++i) {
                const auto & state = states[start + i];
                require(static_cast<int>(state.size()) == width, "latent width mismatch");
                attach(llama_batch_ext_add_embd(batch.get(), seq, {state.data(), 1, state.size()}));
            }
            evaluate(length - 1);
        }
        capture_graph_hidden = use_graph_hidden && return_hidden;
        output_embeddings = return_hidden && !use_graph_hidden;
        if (final_batch) {
            step(states.back());
        }
    }

    // The final hidden state of an output row of the last batch (-1: its last).
    std::vector<float> hidden(int output_index = -1) {
        if (use_graph_hidden) {
            // Copied at evaluation, so valid after other sequences evaluated.
            const int rows_captured = static_cast<int>(graph_hidden.size() / width);
            require(rows_captured > 0 && graph_hidden.size() == static_cast<size_t>(rows_captured) * width,
                    "backend did not expose a final hidden state in the input embedding width");
            const int resolved = output_index < 0 ? rows_captured + output_index : output_index;
            require(resolved >= 0 && resolved < rows_captured, "final hidden output index out of range");
            const float * row = graph_hidden.data() + static_cast<size_t>(resolved) * width;
            return {row, row + width};
        }
        require_last();
        const float * state = llama_get_embeddings_ith(ctx.get(), output_index);
        require(state != nullptr, "runtime did not return a token hidden state");
        return {state, state + width};
    }

    std::vector<float> logits(int vocabulary) {
        require_last();
        const float * state = llama_get_logits_ith(ctx.get(), -1);
        require(state != nullptr, "runtime did not return token logits");
        return {state, state + vocabulary};
    }

    llama_token sample(llama_sampler * sampler, int vocabulary, const std::vector<llama_token> & allowed,
                       int output_index = -1) {
        require_last();
        float * logits = llama_get_logits_ith(ctx.get(), output_index);
        require(logits != nullptr, "runtime did not return logits");
        if (!allowed.empty()) {
            std::vector<float> scores;
            scores.reserve(allowed.size());
            for (const auto token : allowed) {
                scores.push_back(logits[token]);
            }
            std::fill(logits, logits + vocabulary, -std::numeric_limits<float>::infinity());
            for (size_t i = 0; i < allowed.size(); ++i) {
                logits[allowed[i]] = scores[i];
            }
        }
        if (sampler) {
            return llama_sampler_sample(sampler, ctx.get(), output_index);
        }
        const auto * best = std::max_element(logits, logits + vocabulary);
        require(std::isfinite(*best), "model returned a non-finite logit");
        return static_cast<llama_token>(best - logits);
    }

    llama_pos position = 0;

private:
    static bool read_graph_hidden(ggml_tensor * tensor, bool ask, void * data) {
        auto & session = **static_cast<Session **>(data);
        const bool selected = session.capture_graph_hidden &&
            std::strcmp(ggml_get_name(tensor), "result_norm") == 0 &&
            tensor->type == GGML_TYPE_F32 && tensor->ne[0] == session.width &&
            tensor->ne[1] > 0 && tensor->ne[2] == 1 && tensor->ne[3] == 1 &&
            tensor->nb[0] == sizeof(float);
        if (ask) return selected;
        if (selected) {
            const size_t rows_captured = static_cast<size_t>(tensor->ne[1]);
            session.graph_hidden.resize(rows_captured * session.width);
            for (size_t row = 0; row < rows_captured; ++row) {
                ggml_backend_tensor_get(tensor, session.graph_hidden.data() + row * session.width,
                                        row * tensor->nb[1], session.width * sizeof(float));
            }
        }
        return true;
    }

    void attach(int index) {
        // Match llama.cpp text positions for M-RoPE embeddings. Scalar inputs read only p[0].
        const llama_pos p[4] = {position, position, position, 0};
        require(index >= 0 && llama_batch_ext_set_pos(batch.get(), index, p),
                "could not append input to the Inkling batch");
        ++position;
    }

    // Outputs of a shared context belong to the Session that evaluated last.
    void require_last() const {
        require(*active == this, "another sequence evaluated after this Inkling session");
    }

    void evaluate(int last) {
        *active = this;
        llama_set_embeddings(ctx.get(), output_embeddings);
        if (capture_graph_hidden) graph_hidden.clear();
        require(llama_batch_ext_set_output_logits(batch.get(), last, true) &&
                    llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0,
                "Inkling evaluation failed");
    }

    std::shared_ptr<llama_context> ctx;
    std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> batch;
    // The Session whose batch the context evaluated last.
    std::shared_ptr<Session *> active;
    int width = 0;
    int batch_size = 0;
    llama_seq_id seq = 0;
    bool output_embeddings = false;
    bool use_graph_hidden = false;
    bool capture_graph_hidden = false;
    std::vector<float> graph_hidden;
};

static float rms(const std::vector<float> & values) {
    double squares = 0;
    for (float value : values) {
        squares += double(value) * value;
    }
    return static_cast<float>(std::sqrt(squares / values.size()));
}

static std::vector<float> at_scale(std::vector<float> values, float scale) {
    const float magnitude = rms(values);
    require(std::isfinite(magnitude) && magnitude > 0, "invalid latent RMS");
    for (float & value : values) {
        value *= scale / magnitude;
    }
    return values;
}

static std::vector<float> chunk_summary(const std::vector<std::vector<float>> & rows, float scale) {
    require(!rows.empty(), "cannot compress an empty chunk");
    std::vector<float> mean(rows.front().size());
    for (const auto & row : rows) {
        for (size_t i = 0; i < mean.size(); ++i) {
            mean[i] += row[i] / static_cast<float>(rows.size());
        }
    }
    return at_scale(std::move(mean), scale);
}

static std::string detokenize(const llama_vocab * vocab, const std::vector<llama_token> & tokens,
                              bool special = false) {
    if (tokens.empty()) {
        return {};
    }
    const auto size = -llama_detokenize(vocab, tokens.data(), tokens.size(), nullptr, 0, true, special);
    if (size == 0) {
        return {};
    }
    require(size > 0, "could not size the decoded text");
    std::string output(size, '\0');
    require(llama_detokenize(vocab, tokens.data(), tokens.size(), output.data(), size, true, special)
                == size, "could not detokenize generation");
    return output;
}

// A compact side channel for information that pooling into a latent can erase.
// Keep only query-term IDs per input position, and copy a bounded span of
// original token IDs back into the decoder when it has left the exact window.
// Whether a paragraph reads as a question or a request: a question mark, or a
// request or question word in Japanese, Chinese or English.
static bool asks(const std::string & paragraph) {
    static const std::array<std::string_view, 41> marks{
        "?", "？", "ください", "教えて", "何", "どこ", "いつ", "誰", "なぜ", "どう", "どの", "どれ", "要約", "まとめ",
        "答え", "説明", "翻訳", "吗", "什么", "哪", "为什么", "怎么", "谁", "多少", "请", "总结", "翻译", "解释", "列出",
        "what", "who", "which", "summar", "explain", "answer", "please", "translate", "rewrite", "describe", "tell me",
        "give me"};
    std::string lower(paragraph);
    std::transform(lower.begin(), lower.end(), lower.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (std::any_of(marks.begin(), marks.end(), [&](std::string_view mark) { return lower.find(mark) != std::string::npos; })) {
        return true;
    }
    // A Japanese request in the te-form or the imperative: "訳して。", "選んで".
    static const std::array<std::string_view, 9> closing{"。", "．", ".", "!", "！", "」", " ", "\n", "\r"};
    for (bool trimmed = true; trimmed && !lower.empty();) {
        trimmed = false;
        for (const auto mark : closing) {
            if (lower.size() >= mark.size() && lower.compare(lower.size() - mark.size(), mark.size(), mark) == 0) {
                lower.resize(lower.size() - mark.size());
                trimmed = true;
            }
        }
    }
    static const std::array<std::string_view, 6> endings{"て", "んで", "なさい", "しろ", "せよ", "下さい"};
    return std::any_of(endings.begin(), endings.end(), [&](std::string_view ending) {
        return lower.size() >= ending.size() && lower.compare(lower.size() - ending.size(), ending.size(), ending) == 0;
    });
}

// Ranks archived lines by closeness in meaning to a question, so a question
// that names something in other words still finds its line.
class LineRanker {
public:
    virtual ~LineRanker() = default;
    // One similarity per text; larger is closer.
    virtual std::vector<float> scores(const std::string & query, const std::vector<std::string> & texts) = 0;
    // Part of the extract budget that the ranking fills first.
    virtual double share() const = 0;
};

// An embedding model (Qwen3-Embedding: last-token pooling, <|endoftext|>
// appended, instructed query).
class Selector : public LineRanker {
public:
    // 3/8 kept the answer line of 47 of 48 reworded questions at 2,048 tokens
    // and all 48 in 1,000-line documents at 8,192; 1/4 kept 45 and 46.
    double share() const override { return 0.375; }

    // The model is loaded for each ranking and freed after it, so it holds no
    // GPU memory while the main model reads: on a 12 GB card a resident
    // selector pushed a 4,096-token window out to shared memory.
    Selector(const fs::path & path, bool gpu) : path(path), gpu(gpu) {
        QuietLog quiet;
        auto params = llama_model_default_params();
        params.vocab_only = true;
        Model vocabulary(llama_model_load_from_file(path.u8string().c_str(), params), llama_model_free);
        require(bool(vocabulary), "could not load the PHOTON selector");
        require(tokens(vocabulary.get(), "<|endoftext|>", true).size() == 1,
                "the PHOTON selector is not a Qwen3 embedding model");
    }

    // Cosine similarity of each text to the query. Vectors are kept by text,
    // so another question about the same document embeds only the question.
    std::vector<float> scores(const std::string & query, const std::vector<std::string> & texts) override {
        const std::string instructed = "Instruct: " + instruction + "\nQuery:" + query;
        // A long session reads many documents; start over rather than grow without bound.
        if (vectors.size() + texts.size() + 1 > max_vectors) vectors.clear();
        std::vector<const std::string *> missing;
        std::unordered_set<std::string> queued;
        if (!vectors.count(instructed) && queued.insert(instructed).second) missing.push_back(&instructed);
        for (const auto & text : texts) {
            if (!vectors.count(text) && queued.insert(text).second) missing.push_back(&text);
        }
        if (!missing.empty()) embed(missing);
        const auto & question = vectors.at(instructed);
        std::vector<float> result;
        for (const auto & text : texts) {
            const auto & vector = vectors.at(text);
            result.push_back(std::inner_product(question.begin(), question.end(), vector.begin(), 0.0f));
        }
        return result;
    }

private:
    // The embedding model's tokenizer warns about one of its tokens on every
    // load. Only errors pass while it loads.
    struct QuietLog {
        ggml_log_callback callback = nullptr;
        void * data = nullptr;
        QuietLog() {
            llama_log_get(&callback, &data);
            llama_log_set([](ggml_log_level level, const char * text, void * user) {
                const auto * self = static_cast<const QuietLog *>(user);
                if (level == GGML_LOG_LEVEL_ERROR && self->callback) self->callback(level, text, self->data);
            }, this);
        }
        ~QuietLog() { llama_log_set(callback, data); }
        QuietLog(const QuietLog &) = delete;
        QuietLog & operator=(const QuietLog &) = delete;
    };

    void embed(const std::vector<const std::string *> & texts) {
        QuietLog quiet;
        // Kept loaded between rankings when there is room for it (resident).
        Model loaded(nullptr, llama_model_free);
        if (!resident) loaded = load_model(path, GpuOptions{gpu});
        else if (!kept) kept = load_model(path, GpuOptions{gpu});
        llama_model * model = resident ? kept.get() : loaded.get();
        auto params = llama_context_default_params();
        params.n_ctx = params.n_batch = params.n_ubatch = batch_tokens;
        params.n_seq_max = sequences;
        params.kv_unified = true;
        params.embeddings = true;
        params.pooling_type = LLAMA_POOLING_TYPE_LAST;
        std::unique_ptr<llama_context, decltype(&llama_free)> ctx(llama_init_from_model(model, params), llama_free);
        require(bool(ctx), "could not allocate the PHOTON selector context");
        std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> batch(llama_batch_ext_init(ctx.get()),
                                                                                 llama_batch_ext_free);
        require(bool(batch), "could not allocate the PHOTON selector batch");
        const auto end = tokens(model, "<|endoftext|>", true);
        std::vector<std::vector<llama_token>> inputs;
        for (const auto * text : texts) {
            auto ids = tokens(model, *text, false);
            if (ids.size() > 255) ids.resize(255);
            ids.push_back(end.front());
            inputs.push_back(std::move(ids));
        }
        const int width = llama_model_n_embd(model);
        for (size_t first = 0; first < inputs.size();) {
            llama_memory_clear(llama_get_memory(ctx.get()), true);
            llama_batch_ext_clear(batch.get());
            size_t last = first;
            int used = 0;
            while (last < inputs.size() && static_cast<int>(last - first) < sequences &&
                   used + static_cast<int>(inputs[last].size()) <= batch_tokens) {
                const auto & ids = inputs[last];
                for (size_t i = 0; i < ids.size(); ++i) {
                    const int index = llama_batch_ext_add_token(batch.get(), static_cast<llama_seq_id>(last - first), ids[i]);
                    const std::array<llama_pos, 4> positions{static_cast<llama_pos>(i), static_cast<llama_pos>(i),
                                                             static_cast<llama_pos>(i), 0};
                    // An embeddings context outputs every token anyway, and warns
                    // on each batch whose tokens are not all marked.
                    require(index >= 0 && llama_batch_ext_set_pos(batch.get(), index, positions.data()) &&
                                llama_batch_ext_set_output_embd(batch.get(), index, true),
                            "could not fill the PHOTON selector batch");
                }
                used += static_cast<int>(ids.size());
                ++last;
            }
            require(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0,
                    "PHOTON selector evaluation failed");
            for (size_t s = first; s < last; ++s) {
                const float * row = llama_get_embeddings_seq(ctx.get(), static_cast<llama_seq_id>(s - first));
                require(row != nullptr, "PHOTON selector has no pooled embedding");
                double norm = 0;
                for (int j = 0; j < width; ++j) norm += double(row[j]) * row[j];
                norm = std::sqrt(std::max(norm, 1e-12));
                auto & vector = vectors[*texts[s]];
                vector.resize(width);
                for (int j = 0; j < width; ++j) vector[j] = static_cast<float>(row[j] / norm);
            }
            first = last;
        }
    }

    static std::vector<llama_token> tokens(const llama_model * model, const std::string & text, bool special) {
        const auto * vocab = llama_model_get_vocab(model);
        const int count = -llama_tokenize(vocab, text.data(), text.size(), nullptr, 0, false, special);
        std::vector<llama_token> ids(std::max(count, 0));
        require(count <= 0 || llama_tokenize(vocab, text.data(), text.size(), ids.data(), count, false, special) == count,
                "could not tokenize for the PHOTON selector");
        return ids;
    }

public:
    // The task the query vector is made for (Qwen3-Embedding's instruction).
    // On 288 reworded questions about 300-line logs (Colab L4, exact 2,048,
    // up to 4 searches) the 4B model answered 286 with this one and 278 with
    // Qwen's generic "Given a question, retrieve the passage that answers it";
    // the main model's word vectors answered 272.
    std::string instruction = "Given a question that describes something in other, everyday words, "
                              "retrieve the line of the text that records it";
    // Keep the model loaded between rankings (on a card with room for it).
    bool resident = false;

private:
    static constexpr int batch_tokens = 2048;
    static constexpr int sequences = 128;
    static constexpr size_t max_vectors = 20000;  // about 80 MB of 1,024-wide vectors
    fs::path path;
    bool gpu;
    std::unordered_map<std::string, std::vector<float>> vectors;
    Model kept{nullptr, llama_model_free};
};

// The main model's own word vectors: each line is the mean of its tokens'
// rows in the input and output embedding tables, weighted by how rare each
// token is in the document and centered on the document's mean line.
// Weaker than an embedding model, but it needs no download and no GPU.
class WordVectors : public LineRanker {
public:
    WordVectors(const fs::path & path, const llama_vocab * vocab)
        : vocab(vocab), file(path, std::ios::binary), mapped(path) {
        require(bool(file), "could not open GGUF for word vectors");
        std::unique_ptr<gguf_context, decltype(&gguf_free)> header(
            gguf_init_from_file(path.u8string().c_str(), {true, nullptr}), gguf_free);
        require(bool(header), "could not read GGUF metadata for word vectors");
        const auto file_size = fs::file_size(path);
        for (const char * name : {"token_embd.weight", "output.weight"}) {
            const auto index = gguf_find_tensor(header.get(), name);
            if (index < 0) continue;  // a model with tied embeddings has no output table
            const auto * shape = gguf_get_tensor_ne(header.get(), index);
            Table table;
            table.type = gguf_get_tensor_type(header.get(), index);
            table.width = static_cast<int>(shape[0]);
            table.rows = shape[1];
            table.offset = gguf_get_data_offset(header.get()) + gguf_get_tensor_offset(header.get(), index);
            table.row_bytes = ggml_row_size(table.type, table.width);
            require(table.width > 0 && table.rows > 0, "unsupported word vector shape");
            require(table.type == GGML_TYPE_F32 || ggml_get_type_traits(table.type)->to_float,
                    "unsupported word vector quantization");
            require(table.offset <= file_size &&
                        static_cast<uint64_t>(table.rows) <= (file_size - table.offset) / table.row_bytes,
                    "word vector rows extend beyond GGUF");
            tables.push_back(table);
        }
        require(!tables.empty(), "GGUF has no token embedding");
    }

    // Half kept the answer line of 43 of 48 reworded questions at 2,048
    // tokens (no ranking: 32; 1/4: 40; 3/8: 41) and 48 of 48 in 1,000-line
    // documents at 8,192 (no ranking: 39). More than half kept no more
    // and lost README questions that share words with their answer.
    double share() const override { return 0.5; }

    std::vector<float> scores(const std::string & query, const std::vector<std::string> & texts) override {
        const size_t n = texts.size();
        // With a mapped file, rows are decoded on several threads (0.19 s on
        // one for a 1,000-line document). Each thread adds into its own
        // columns, in the order one thread would, so the scores are the same.
        // The tokenizer keeps no state between calls, so lines are tokenized
        // on several threads too.
        const size_t workers = mapped ? preparation_threads() : 1;
        // Row n is the query.
        std::vector<std::vector<llama_token>> lines(n + 1);
        parallel_for(n + 1, workers, [&](size_t i) { lines[i] = tokens(i < n ? texts[i] : query); });
        std::unordered_map<llama_token, int> spread;
        for (size_t i = 0; i < n; ++i) {
            std::unordered_set<llama_token> distinct(lines[i].begin(), lines[i].end());
            for (const auto token : distinct) ++spread[token];
        }
        // Each row's tokens with their weight, the inverse document frequency
        // per use, as a fraction of the row's total weight.
        std::vector<std::vector<std::pair<llama_token, float>>> weights(n + 1);
        for (size_t i = 0; i <= n; ++i) {
            std::unordered_map<llama_token, double> merged;
            double total = 0;
            for (const auto token : lines[i]) {
                const auto found = spread.find(token);
                const double weight = std::log((n + 1.0) / ((found == spread.end() ? 0 : found->second) + 1.0));
                if (weight <= 0) continue;
                merged[token] += weight;
                total += weight;
            }
            for (const auto & [token, weight] : merged) weights[i].push_back({token, static_cast<float>(weight / total)});
        }
        std::vector<float> result(n, 0.0f);
        for (const auto & table : tables) {
            const size_t width = table.width;
            // Each distinct token's row length; below zero outside the table.
            std::unordered_map<llama_token, double> norms;
            for (const auto & row : weights) {
                for (const auto & [token, weight] : row) norms.try_emplace(token, -1.0);
            }
            std::vector<std::pair<const llama_token, double> *> distinct;
            distinct.reserve(norms.size());
            for (auto & entry : norms) distinct.push_back(&entry);
            parallel_for(distinct.size(), workers, [&](size_t i) {
                thread_local std::vector<float> row;
                thread_local std::vector<char> buffer;
                const llama_token token = distinct[i]->first;
                if (token < 0 || token >= table.rows) return;
                row.resize(width);
                decode(table, source(table, token, buffer), row.data(), width);
                distinct[i]->second = std::sqrt(std::max(std::inner_product(row.begin(), row.end(), row.begin(), 0.0), 1e-12));
            });
            // The mean line, from each token's summed weight over all lines.
            std::unordered_map<llama_token, double> common;
            for (size_t i = 0; i < n; ++i) {
                for (const auto & [token, weight] : weights[i]) common[token] += weight / n;
            }
            std::vector<float> mean(width, 0.0f);
            {
                std::vector<llama_token> order;
                std::vector<std::vector<std::pair<size_t, float>>> uses;
                for (const auto & [token, weight] : common) {
                    order.push_back(token);
                    uses.push_back({{0, static_cast<float>(weight)}});
                }
                add_rows(table, norms, order, [&](size_t t) -> const auto & { return uses[t]; }, mean.data(), workers);
            }
            // Lines in blocks, so a very long prompt needs no more memory than
            // a block of vectors; the query is row 0 of the first block.
            std::vector<float> query_vector;
            for (size_t first = 0; first < n; first += block_lines) {
                const size_t last = std::min(n, first + block_lines);
                const size_t skip = query_vector.empty() ? 1 : 0;
                const size_t count = last - first + skip;
                std::vector<float> sums(count * width, 0.0f);
                std::unordered_map<llama_token, std::vector<std::pair<size_t, float>>> uses;
                if (skip) for (const auto & [token, weight] : weights[n]) uses[token].push_back({0, weight});
                for (size_t i = first; i < last; ++i) {
                    for (const auto & [token, weight] : weights[i]) uses[token].push_back({i - first + skip, weight});
                }
                std::vector<llama_token> order;
                std::vector<const std::vector<std::pair<size_t, float>> *> lists;
                for (const auto & [token, list] : uses) {
                    order.push_back(token);
                    lists.push_back(&list);
                }
                add_rows(table, norms, order, [&](size_t t) -> const auto & { return *lists[t]; }, sums.data(), workers);
                parallel_for(count, workers, [&](size_t k) {
                    float * v = sums.data() + k * width;
                    double norm = 0;
                    for (size_t j = 0; j < width; ++j) {
                        v[j] -= mean[j];
                        norm += double(v[j]) * v[j];
                    }
                    const float scale = static_cast<float>(1.0 / std::sqrt(std::max(norm, 1e-12)));
                    for (size_t j = 0; j < width; ++j) v[j] *= scale;
                });
                if (skip) query_vector.assign(sums.begin(), sums.begin() + width);
                parallel_for(last - first, workers, [&](size_t i) {
                    const float * v = sums.data() + (i + skip) * width;
                    result[first + i] += std::inner_product(query_vector.begin(), query_vector.end(), v, 0.0f);
                });
            }
        }
        return result;
    }

private:
    struct Table {
        ggml_type type{};
        int width = 0;
        int64_t rows = 0;
        size_t offset = 0;
        size_t row_bytes = 0;
    };

    std::vector<llama_token> tokens(const std::string & text) const {
        const int count = -llama_tokenize(vocab, text.data(), text.size(), nullptr, 0, false, false);
        std::vector<llama_token> ids(std::max(count, 0));
        require(count <= 0 || llama_tokenize(vocab, text.data(), text.size(), ids.data(), count, false, false) == count,
                "could not tokenize for word vectors");
        return ids;
    }

    // The encoded row `token` (inside the table): in the mapped file, else
    // read into `buffer` (one thread only).
    const char * source(const Table & table, llama_token token, std::vector<char> & buffer) {
        const uint64_t at = table.offset + table.row_bytes * static_cast<uint64_t>(token);
        if (mapped) {
            const char * row = mapped.at(at, table.row_bytes);
            require(row != nullptr, "word vector outside the mapped GGUF");
            return row;
        }
        buffer.resize(table.row_bytes);
        file.seekg(at);
        require(bool(file.read(buffer.data(), buffer.size())), "could not read a word vector");
        return buffer.data();
    }

    // `count` values of a row from its encoded blocks at `encoded`.
    static void decode(const Table & table, const char * encoded, float * out, size_t count) {
        if (table.type == GGML_TYPE_F32) std::memcpy(out, encoded, count * sizeof(float));
        else ggml_get_type_traits(table.type)->to_float(encoded, out, static_cast<int64_t>(count));
    }

    // For each token of `order`, adds weight times its unit row into row k of
    // `out` for each {k, weight} of uses_of(t). Each thread takes a range of
    // whole quantization blocks of every row (columns), so each sum is added
    // in the same order as on one thread.
    template <typename Uses>
    void add_rows(const Table & table, const std::unordered_map<llama_token, double> & norms,
                  const std::vector<llama_token> & order, const Uses & uses_of, float * out, size_t workers) {
        const size_t block = ggml_blck_size(table.type);
        const size_t block_bytes = ggml_type_size(table.type);
        const size_t blocks = table.width / block;
        std::vector<double> norm(order.size());
        for (size_t t = 0; t < order.size(); ++t) norm[t] = norms.at(order[t]);
        const size_t parts = std::max<size_t>(1, std::min(workers, blocks));
        parallel_for(parts, parts, [&](size_t part) {
            const size_t first_block = blocks * part / parts;
            const size_t a = first_block * block;
            const size_t columns = (blocks * (part + 1) / parts - first_block) * block;
            std::vector<float> piece(columns);
            std::vector<char> buffer;
            for (size_t t = 0; t < order.size(); ++t) {
                if (norm[t] < 0) continue;
                decode(table, source(table, order[t], buffer) + first_block * block_bytes, piece.data(), columns);
                for (auto & value : piece) value = static_cast<float>(value / norm[t]);
                for (const auto & [k, weight] : uses_of(t)) {
                    float * target = out + k * table.width + a;
                    for (size_t j = 0; j < columns; ++j) target[j] += weight * piece[j];
                }
            }
        });
    }

    static constexpr size_t block_lines = 2048;  // about 40 MB of 5,120-wide vectors

    const llama_vocab * vocab;
    std::ifstream file;
    MappedFile mapped;
    std::vector<Table> tables;
};

// Lines with rewrites in other words (doc2query, Nogueira et al. 2019): a line
// scores as its closest text, itself or one of its rewrites. A rewrite belongs
// to every text that contains its line's words, so a line split into sentences
// keeps them. The file is a JSON object {"<line words>": ["<rewrite>", ...]}.
class AliasRanker : public LineRanker {
public:
    AliasRanker(LineRanker & inner, const fs::path & path) : inner(inner) {
        std::ifstream file(path, std::ios::binary);
        require(bool(file), "could not open the line rewrites");
        const auto table = json::parse(file);
        for (const auto & [line, rewrites] : table.items()) {
            if (line.size() >= 6) entries.push_back({line, rewrites.get<std::vector<std::string>>()});
        }
    }

    double share() const override { return inner.share(); }

    std::vector<float> scores(const std::string & query, const std::vector<std::string> & texts) override {
        std::vector<std::string> all(texts);
        std::vector<size_t> owner;
        for (size_t i = 0; i < texts.size(); ++i) {
            for (const auto & entry : entries) {
                if (texts[i].find(entry.line) == std::string::npos) continue;
                for (const auto & rewrite : entry.rewrites) {
                    all.push_back(rewrite);
                    owner.push_back(i);
                }
                break;
            }
        }
        auto result = inner.scores(query, all);
        for (size_t k = 0; k < owner.size(); ++k) {
            result[owner[k]] = std::max(result[owner[k]], result[texts.size() + k]);
        }
        result.resize(texts.size());
        return result;
    }

private:
    struct Entry {
        std::string line;
        std::vector<std::string> rewrites;
    };
    LineRanker & inner;
    std::vector<Entry> entries;
};

struct RenderedUserSpan {
    int begin = 0;
    int end = 0;
};

class PromptRecall {
public:
    // Part of the extract budget that the line ranking fills first; below
    // zero, the ranker's own share.
    double selector_share = -1;
    // The question the last extract ranked lines against (for inspection).
    std::string last_question;
    // Time spent in the line ranker's scores(), for measurements.
    double rank_seconds = 0;
    // A question written before the document, which the last extract left
    // room for, to be repeated just before prompt[echo_at], the end of the
    // request.
    std::vector<llama_token> echo_tokens;
    int echo_at = -1;

    PromptRecall(const llama_vocab * vocab, const std::vector<llama_token> & prompt, int limit,
                 RenderedUserSpan rendered = {})
        : vocab(vocab), prompt(prompt), limit(limit), rendered(rendered) {
        if (limit == 0) {
            return;
        }
        // Freeze the lookup query at prefill. Model-generated tokens must not
        // change which old spans are relevant to the input question.
        const auto & s = span();
        int query_start = 0;
        int query_end = static_cast<int>(prompt.size());
        if (s.kind == UserSpan::Kind::inkling || s.kind == UserSpan::Kind::none) {
            constexpr int query_window = 32;
            const int query_lower = std::max(0, int(prompt.size()) - query_window);
            query_start = query_lower;
            for (int i = query_end - 1; i >= query_lower; --i) {
                const auto text = piece(prompt[i]);
                if (text.find('?') == std::string::npos && text.find("？") == std::string::npos) {
                    continue;
                }
                query_end = i + 1;
                for (int j = i - 1; j >= query_lower; --j) {
                    const auto prior = piece(prompt[j]);
                    if (llama_vocab_is_control(vocab, prompt[j]) ||
                        prior.find_first_of(".!?\n") != std::string::npos ||
                        prior.find("。") != std::string::npos || prior.find("！") != std::string::npos ||
                        prior.find("？") != std::string::npos) {
                        query_start = j + 1;
                        break;
                    }
                }
                break;
            }
        } else {
            query_end = s.content_end;
            while (query_end > s.content_start &&
                   piece(prompt[query_end - 1]).find_first_not_of(" \t\r\n") == std::string::npos) {
                --query_end;
            }
            constexpr int query_window = 64;
            const int query_lower = std::max(s.content_start, query_end - query_window);
            query_start = query_lower;
            bool found_question = false;
            for (int i = query_end - 1; i >= query_lower; --i) {
                const auto text = piece(prompt[i]);
                if (text.find('?') == std::string::npos && text.find("？") == std::string::npos) {
                    continue;
                }
                found_question = true;
                query_end = i + 1;
                for (int j = i - 1; j >= query_lower; --j) {
                    const auto prior = piece(prompt[j]);
                    if (llama_vocab_is_control(vocab, prompt[j]) ||
                        prior.find_first_of(".!?\n") != std::string::npos ||
                        prior.find("。") != std::string::npos || prior.find("！") != std::string::npos ||
                        prior.find("？") != std::string::npos) {
                        query_start = j + 1;
                        break;
                    }
                }
                break;
            }
            if (!found_question) {
                bool found_line = false;
                for (int i = query_end - 1; i >= query_lower; --i) {
                    const auto text = piece(prompt[i]);
                    const auto newline = text.find('\n');
                    // A merged final "。\n" or ".\n" ends the query line itself.
                    if (i == query_end - 1 && newline != std::string::npos &&
                        text.find_first_not_of(" \t\r\n", newline) == std::string::npos) continue;
                    if (newline != std::string::npos) {
                        query_start = text.back() == '\n' ? i + 1 : i;
                        found_line = true;
                        break;
                    }
                }
                if (!found_line) {
                    query_start = std::max(s.content_start, query_end - 32);
                }
            }
        }
        archive_end = query_start;
        std::unordered_map<std::string, int> query;
        for (int i = query_start; i < query_end; ++i) {
            const auto word = term(prompt[i]);
            if (!word.empty() && query.size() < 32) {
                query.try_emplace(word, static_cast<int>(query.size()));
            }
        }

        std::vector<int> counts(query.size());
        matches.reserve(archive_end);
        std::unordered_map<llama_token, int> cache;
        for (int i = 0; i < archive_end; ++i) {
            const auto token = prompt[i];
            auto [entry, missing] = cache.try_emplace(token, -1);
            if (missing) {
                const auto found = query.find(term(token));
                if (found != query.end()) {
                    entry->second = found->second;
                }
            }
            const int id = entry->second;
            matches.push_back(id);
            if (id >= 0) {
                ++counts[id];
            }
        }
        for (int count : counts) {
            weights.push_back(std::log1p(double(archive_end) / (1.0 + count)));
        }
        win_counts.assign(weights.size(), 0);
    }

    std::vector<llama_token> retrieve(int old_end) {
        const int end = std::clamp(old_end, 0, archive_end);
        if (limit == 0 || end == 0) {
            return {};
        }
        if (end < win_end) {
            win_end = 0;
            win_active = 0;
            win_score = 0;
            std::fill(win_counts.begin(), win_counts.end(), 0);
            best_score = 0;
            best_start = 0;
            best_end = 0;
        }
        if (end < limit) {
            // There is only one partial span. Its score changes as it grows.
            while (win_end < end) {
                const int enter = matches[win_end++];
                if (enter >= 0 && win_counts[enter]++ == 0) {
                    win_score += weights[enter];
                    ++win_active;
                }
            }
            best_score = win_active > 0 ? win_score : 0;
            best_start = 0;
            best_end = end;
        } else {
            if (best_end < limit) {
                best_score = 0;
                best_start = 0;
                best_end = 0;
            }
            // Slide incrementally in O(N). Stride-4 aligned windows break ties
            // in favor of the latest surrounding passage; unaligned windows
            // (including tail edges) win whenever they strictly improve coverage.
            while (win_end < end) {
                const int enter = matches[win_end];
                if (enter >= 0 && win_counts[enter]++ == 0) {
                    win_score += weights[enter];
                    ++win_active;
                }
                if (win_end >= limit) {
                    const int leave = matches[win_end - limit];
                    if (leave >= 0 && --win_counts[leave] == 0) {
                        win_score -= weights[leave];
                        if (--win_active == 0) {
                            win_score = 0;
                        }
                    }
                }
                ++win_end;
                if (win_end >= limit) {
                    const int begin = win_end - limit;
                    const bool aligned = (begin % 4 == 0);
                    if (win_active > 0 &&
                        (aligned ? (win_score + 1e-12 >= best_score)
                                 : (win_score > best_score + 1e-9))) {
                        best_score = win_score;
                        best_start = begin;
                        best_end = win_end;
                    }
                }
            }
        }
        if (best_score <= 0) {
            return {};
        }
        std::vector<llama_token> result;
        for (int i = best_start; i < best_end; ++i) {
            if (!llama_vocab_is_control(vocab, prompt[i])) {
                result.push_back(prompt[i]);
            }
        }
        return result;
    }

    json range() const {
        return best_score > 0 ? json::array({best_start, best_end}) : json(nullptr);
    }

    // HierGen's exact window can have several disjoint pieces of evidence.
    // Keep the original window unless two shorter windows cover additional
    // query terms under the same token budget. RecGen uses its legacy recall.
    std::vector<llama_token> retrieve_diverse(int old_end) {
        auto original = retrieve(old_end);
        restored_ranges = json::array();
        if (best_score > 0) restored_ranges.push_back({best_start, best_end});
        const int end = std::clamp(old_end, 0, archive_end);
        const int width = limit / 2;
        if (!width || end <= limit || original.empty()) return original;

        struct Window {
            int begin = 0;
            uint32_t terms = 0;
            double score = 0;
        };
        const auto score = [&](uint32_t terms) {
            double result = 0;
            while (terms) {
                const unsigned index = lowest_bit(terms);
                result += weights[index];
                terms &= terms - 1;
            }
            return result;
        };
        const auto visit = [&](const auto & consider_window) {
            std::array<int,32> counts{};
            uint32_t terms = 0;
            const auto bit = [](int id) { return uint32_t{1} << id; };
            for (int i = 0; i < end; ++i) {
                const int enter = matches[i];
                if (enter >= 0 && enter < 32 && counts[enter]++ == 0) terms |= bit(enter);
                if (i >= width) {
                    const int leave = matches[i - width];
                    if (leave >= 0 && leave < 32 && --counts[leave] == 0) terms &= ~bit(leave);
                }
                const int begin = i + 1 - width;
                if (begin >= 0 && (begin % 4 == 0 || i + 1 == end) && terms) {
                    consider_window(begin, terms);
                }
            }
        };
        Window first, second;
        visit([&](int begin, uint32_t terms) {
            const double value = score(terms);
            // Equal coverage often occurs on both sides of a label. Keep
            // the continuation after the label rather than earlier framing.
            if (value >= first.score) first = {begin, terms, value};
        });
        visit([&](int begin, uint32_t terms) {
            if (begin + width > first.begin && first.begin + width > begin) return;
            const double gain = score(terms & ~first.terms);
            if (gain > 0 && gain >= second.score) second = {begin, terms, gain};
        });
        if (second.score <= 0 || score(first.terms | second.terms) <= best_score + 1e-9) {
            return original;
        }

        if (first.begin > second.begin) std::swap(first, second);
        std::vector<llama_token> result;
        restored_ranges = json::array();
        for (const int begin : {first.begin, second.begin}) {
            restored_ranges.push_back({begin, begin + width});
            for (int i = begin; i < begin + width; ++i) {
                if (!llama_vocab_is_control(vocab, prompt[i])) result.push_back(prompt[i]);
            }
        }
        return result;
    }

    json restored() const { return restored_ranges; }

    std::pair<int, int> user_header_range() const {
        const auto & s = span();
        if (s.kind != UserSpan::Kind::chatml &&
            s.kind != UserSpan::Kind::llama3 &&
            s.kind != UserSpan::Kind::gemma &&
            s.kind != UserSpan::Kind::framed) {
            return {0, 0};
        }
        if (s.content_start <= s.turn_start || s.content_start - s.turn_start > 16) {
            return {0, 0};
        }
        return {s.turn_start, s.content_start};
    }

    int last_instruction_start(int maximum) const {
        const int end = static_cast<int>(prompt.size());
        const int lower = std::max(0, end - maximum);
        const auto & s = span();
        if (s.kind == UserSpan::Kind::none) return end;
        if (s.kind == UserSpan::Kind::inkling) {
            const int user_start = s.turn_start;
            const int content_end = s.content_end;
            int newest_text = content_end;
            while (newest_text > user_start + 1 &&
                   piece(prompt[newest_text - 1]).find_first_not_of(" \t\r\n") == std::string::npos) {
                --newest_text;
            }
            for (int i = newest_text - 1; i >= std::max(lower, user_start + 1); --i) {
                const auto text = piece(prompt[i]);
                if (text.find('\n') != std::string::npos) {
                    return text.back() == '\n' ? i + 1 : i;
                }
            }
            return std::max(lower, user_start);
        }
        const int content_start = s.content_start;
        const int content_end = s.content_end;
        if (content_end <= lower) return end;
        int newest_text = content_end;
        while (newest_text > content_start &&
               piece(prompt[newest_text - 1]).find_first_not_of(" \t\r\n") == std::string::npos) {
            --newest_text;
        }
        const int search_lo = std::max(lower, content_start);
        if (s.kind == UserSpan::Kind::plain && newest_text > search_lo) {
            std::string window;
            std::vector<size_t> offsets;
            offsets.reserve(newest_text - search_lo + 1);
            for (int i = search_lo; i < newest_text; ++i) {
                offsets.push_back(window.size());
                if (!llama_vocab_is_control(vocab, prompt[i])) {
                    window += piece(prompt[i]);
                }
            }
            offsets.push_back(window.size());
            const auto lower_ascii = ascii_lower(window);
            const auto tok_after = [&](size_t byte_pos) {
                const auto it = std::lower_bound(offsets.begin(), offsets.end(), byte_pos);
                return search_lo + static_cast<int>(std::min<size_t>(it - offsets.begin(), newest_text - search_lo));
            };
            const auto q_nl = lower_ascii.rfind("\nquestion:");
            if (q_nl != std::string::npos) {
                return std::min(newest_text, tok_after(q_nl + 1));
            }
            if (lower_ascii.rfind("question:", 0) == 0) {
                return search_lo;
            }
            const auto para = window.rfind("\n\n");
            if (para != std::string::npos) {
                size_t after = para + 2;
                while (after < window.size() && (window[after] == '\n' || window[after] == '\r')) {
                    ++after;
                }
                if (after < window.size()) {
                    return std::min(newest_text, tok_after(after));
                }
            }
        }
        for (int i = newest_text - 1; i >= search_lo; --i) {
            const auto text = piece(prompt[i]);
            const auto newline = text.find('\n');
            if (i == newest_text - 1 && newline != std::string::npos &&
                text.find_first_not_of(" \t\r\n", newline) == std::string::npos) {
                // Some tokenizers merge final punctuation and a trailing newline.
                // That ends the current line, rather than introducing a new one.
                continue;
            }
            if (newline != std::string::npos) {
                return text.back() == '\n' ? i + 1 : i;
            }
        }
        return search_lo;
    }

    // The newest complete lines of the request, through the reply header,
    // stay exact in the local window. Pooled latents cannot carry the exact
    // question, and a token tail of fixed length cuts it at an arbitrary point.
    int request_start(int maximum) const {
        const int end = static_cast<int>(prompt.size());
        if (maximum <= 0) return end;
        const int lower = std::max(0, end - maximum);
        const auto turn = user_turn();
        if (turn.header >= lower) return turn.header;
        const int first = turn.header >= 0 ? std::max(lower, turn.begin) : std::max(lower, 1);
        const int content_end = turn.header >= 0 ? turn.end : end;
        for (int i = first; i < content_end; ++i) {
            if (i == turn.begin || llama_vocab_is_control(vocab, prompt[i - 1]) ||
                piece(prompt[i - 1]).find('\n') != std::string::npos) {
                return i;
            }
        }
        // A single request line longer than the budget keeps its newest part.
        return lower;
    }

    // The user header of a request whose start has been archived.
    std::vector<llama_token> request_header(int start) const {
        const auto turn = user_turn();
        if (turn.header < 0 || start < turn.begin) return {};
        return {prompt.begin() + turn.header, prompt.begin() + turn.begin};
    }

    // The end-of-turn marker of the newest user turn, or -1 without one.
    int request_end() const {
        const auto turn = user_turn();
        return turn.header >= 0 ? turn.end : -1;
    }

    // The prompt's own turn markers, from its newest user turn: the end of a
    // turn ("<|im_end|>\n"), a user header ("<|im_start|>user\n"), and the end
    // of the user's turn with the reply's opening after it. Empty without a
    // chat template or without an opened reply.
    struct TurnFrame {
        std::vector<llama_token> close, user, reply;
    };
    TurnFrame turn_frame() const {
        const auto turn = user_turn();
        const int size = static_cast<int>(prompt.size());
        if (turn.header < 0 || turn.end >= size) return {};
        int next = turn.end + 1;
        while (next < size && !llama_vocab_is_control(vocab, prompt[next])) ++next;
        if (next >= size) return {};
        return {{prompt.begin() + turn.end, prompt.begin() + next},
                {prompt.begin() + turn.header, prompt.begin() + turn.begin},
                {prompt.begin() + turn.end, prompt.end()}};
    }

    // The lines of prompt[first, end), as {begin, end} and their text. Lines
    // end after a newline, at a control token, or after 96 tokens; a role
    // name after a control token ("user\n") is framing, not a line. The
    // request's own last line (the question), any part of it and a copy of it
    // written before the document are left out: a search would find them
    // first. A last line of more than 128 tokens is the document itself.
    struct PromptLine {
        int begin, end;
        std::string text;
    };
    std::vector<PromptLine> prompt_lines(int first, int end) const {
        end = std::clamp(end, first, static_cast<int>(prompt.size()));
        const auto trimmed = [](const std::string & text) {
            const auto a = text.find_first_not_of(" \t\r\n");
            if (a == std::string::npos) return std::string{};
            return text.substr(a, text.find_last_not_of(" \t\r\n") + 1 - a);
        };
        std::string question;
        int question_begin = -1, question_end = -1;
        if (const auto turn = user_turn(); turn.header >= 0 && turn.end > turn.begin) {
            int a = turn.end;
            while (a > turn.begin && piece(prompt[a - 1]).find('\n') == std::string::npos) --a;
            if (turn.end - a <= 128) {
                for (int i = a; i < turn.end; ++i) question += piece(prompt[i]);
                question = trimmed(question);
                question_begin = a;
                question_end = turn.end;
            }
        }
        std::vector<PromptLine> lines;
        std::string line;
        int a = first;
        const auto close = [&](int b) {
            const bool role = a > 0 && llama_vocab_is_control(vocab, prompt[a - 1]) && b - a <= 4;
            const auto text = trimmed(line);
            const bool asked = (b > question_begin && a < question_end) || (!question.empty() && text == question);
            if (b > a && !role && !text.empty() && !asked) {
                lines.push_back({a, b, line});
            }
            line.clear();
            a = b;
        };
        for (int i = first; i < end; ++i) {
            if (llama_vocab_is_control(vocab, prompt[i])) {
                close(i);
                a = i + 1;
                continue;
            }
            const auto text = piece(prompt[i]);
            line += text;
            if (text.find('\n') != std::string::npos || i + 1 - a >= 96 || i + 1 == end) close(i + 1);
        }
        return lines;
    }

    // At most count lines and capacity tokens of lines, in the given order.
    static std::vector<std::pair<int, int>> take_lines(const std::vector<PromptLine> & lines,
                                                       const std::vector<size_t> & order, int count, int capacity) {
        std::vector<std::pair<int, int>> result;
        int used = 0;
        for (const size_t k : order) {
            if (static_cast<int>(result.size()) >= count) break;
            const int size = lines[k].end - lines[k].begin;
            if (used + size > capacity) continue;
            used += size;
            result.push_back({lines[k].begin, lines[k].end});
        }
        return result;
    }

    // The lines of prompt[first, end) closest in meaning to query, closest
    // first: at most count lines and capacity tokens, as {begin, end}.
    std::vector<std::pair<int, int>> nearest_lines(int first, int end, const std::string & query,
                                                   LineRanker & ranker, int count, int capacity) {
        if (query.find_first_not_of(" \t\r\n") == std::string::npos) return {};
        const auto lines = prompt_lines(first, end);
        if (lines.empty()) return {};
        std::vector<std::string> texts;
        texts.reserve(lines.size());
        for (const auto & line : lines) texts.push_back(line.text);
        const auto ranking = std::chrono::steady_clock::now();
        const auto similarity = ranker.scores(query, texts);
        rank_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - ranking).count();
        std::vector<size_t> order(lines.size());
        std::iota(order.begin(), order.end(), size_t{0});
        std::stable_sort(order.begin(), order.end(), [&](size_t x, size_t y) { return similarity[x] > similarity[y]; });
        return take_lines(lines, order, count, capacity);
    }

    // The lines of prompt[first, end) that contain one of terms exactly, as
    // ARC's grep reads an archive (Dang et al. 2026): lines with more of the
    // terms first, then in the prompt's order. At most count lines and
    // capacity tokens; matched counts every line that contains a term.
    std::vector<std::pair<int, int>> matching_lines(int first, int end, const std::vector<std::string> & terms,
                                                    int count, int capacity, int & matched) const {
        matched = 0;
        if (terms.empty()) return {};
        const auto lines = prompt_lines(first, end);
        std::vector<size_t> order;
        std::vector<int> hits(lines.size(), 0);
        for (size_t k = 0; k < lines.size(); ++k) {
            for (const auto & term : terms) hits[k] += lines[k].text.find(term) != std::string::npos;
            if (hits[k]) order.push_back(k);
        }
        matched = static_cast<int>(order.size());
        std::stable_sort(order.begin(), order.end(), [&](size_t x, size_t y) { return hits[x] > hits[y]; });
        return take_lines(lines, order, count, capacity);
    }

    // Up to capacity of the prompt's own tokens from [first, old_end), in
    // their original order. Pooled latents keep little of a long document, so
    // the exact window holds as much of it as it can: the retrieved records,
    // the framing of every turn, the lines just before the request, the
    // sentences that share the rarest question terms, then sentences spread
    // evenly over the rest. Question terms come from prompt[query_begin, end).
    std::vector<llama_token> extract(int first, int old_end, int capacity, int query_begin,
                                     LineRanker * selector = nullptr) {
        const int end = std::clamp(old_end, first, static_cast<int>(prompt.size()));
        echo_tokens.clear();
        echo_at = -1;
        if (end <= first || capacity <= 0) return {};
        std::vector<char> keep(end, 0);
        int used = 0;
        const auto take = [&](int a, int b) {
            a = std::max(a, first);
            b = std::min(b, end);
            int added = 0;
            for (int i = a; i < b; ++i) added += !keep[i];
            if (a >= b || used + added > capacity) return false;
            std::fill(keep.begin() + a, keep.begin() + b, char(1));
            used += added;
            return true;
        };
        if (limit) {
            retrieve_records(end);
            for (const auto & range : restored_ranges) take(range[0].get<int>(), range[1].get<int>());
        }
        // Lines, cut after a newline and before and after a control token.
        // A line over 96 tokens is cut after its sentence ends, and at 96.
        std::unordered_map<llama_token, std::string> cache;
        const auto text = [&](llama_token token) -> const std::string & {
            auto [entry, added] = cache.try_emplace(token);
            if (added) entry->second = piece(token);
            return entry->second;
        };
        struct Sentence { int a, b; bool framing; double score; };
        std::vector<Sentence> sentences;
        constexpr int longest = 96;
        const auto add = [&](int a, int b) {
            if (b - a <= longest) {
                // A role name after a control token (ChatML "user\n") frames the turn too.
                const bool role = !sentences.empty() && sentences.back().framing && sentences.back().b == a &&
                                  llama_vocab_is_control(vocab, prompt[a - 1]) && b - a <= 4;
                sentences.push_back({a, b, role, 0});
                return;
            }
            // A period ends a sentence only before a space, so "13.0.2" and
            // "README.md" stay whole.
            const auto spaced = [&](int i) {
                if (i >= b) return true;
                const auto & next = text(prompt[i]);
                return next.empty() || next.front() == ' ' || next.front() == '\n';
            };
            for (int s = a, i = a; i < b; ++i) {
                const auto & t = text(prompt[i]);
                if (i + 1 == b || i + 1 - s >= longest || t.find_first_of("?!") != std::string::npos ||
                    t.find("。") != std::string::npos || t.find("！") != std::string::npos ||
                    t.find("？") != std::string::npos ||
                    (!t.empty() && (t.back() == ' ' ? t.size() > 1 && t[t.size() - 2] == '.' : t.back() == '.' && spaced(i + 1)))) {
                    sentences.push_back({s, i + 1, false, 0});
                    s = i + 1;
                }
            }
        };
        for (int a = first, i = first; i < end; ++i) {
            if (llama_vocab_is_control(vocab, prompt[i])) {
                if (i > a) add(a, i);
                sentences.push_back({i, i + 1, true, 0});
                a = i + 1;
            } else if (i + 1 == end || text(prompt[i]).find('\n') != std::string::npos) {
                add(a, i + 1);
                a = i + 1;
            }
        }
        for (const auto & s : sentences) {
            if (s.framing) take(s.a, s.b);
        }
        for (auto s = sentences.rbegin(); s != sentences.rend() && s->b > end - 64; ++s) take(s->a, s->b);
        // The head of the newest request, through its first blank line, is
        // kept when it reads as a question or instruction written before the
        // document.
        const auto turn = user_turn();
        const auto words = [&](int a, int b) {
            std::string out;
            for (int i = std::max(a, 0); i < b; ++i) {
                if (!llama_vocab_is_control(vocab, prompt[i])) out += text(prompt[i]);
            }
            return out;
        };
        const auto blank = [](const std::string & line) { return line.find_first_not_of(" \t\r\n") == std::string::npos; };
        int head_end = -1;
        if (turn.header >= 0) {
            const int head_limit = std::min(128, capacity / 16);
            int head = 0;
            for (const auto & s : sentences) {
                if (s.framing || s.a < turn.begin) continue;
                const auto line = words(s.a, s.b);
                if (s.a >= turn.end || blank(line) || head + (s.b - s.a) > head_limit) break;
                head += s.b - s.a;
                head_end = s.b;
                // A token can end a line and hold the blank line after it ("。\n\n").
                const auto content = line.find_last_not_of(" \t\r\n");
                if (content != std::string::npos && std::count(line.begin() + content, line.end(), '\n') >= 2) break;
            }
        }
        const bool head_asks = head_end > turn.begin && asks(words(turn.begin, head_end));
        if (head_asks) take(turn.begin, head_end);
        const int turn_end = turn.header >= 0 ? turn.end : static_cast<int>(prompt.size());
        // The request after a document can be longer than its last lines: a
        // question with its choices, then a line on the answer's format. Its
        // paragraphs are read back from the end of the turn to the one that
        // asks, within block_limit tokens. That block stays exact, and the
        // paragraph that asks ranks the lines. With only the last paragraph,
        // LongBench v2's prompt ranked lines against "Format your response
        // as follows" and often left the choices out of the window. A
        // paragraph with a question mark is the question; "answer" in a line
        // on the format also reads as a request, so it counts only without one.
        int block_begin = -1, ask_end = -1;
        {
            const int block_limit = std::min(1024, capacity / 2);
            const int turn_begin = turn.header >= 0 ? turn.begin : first;
            std::vector<int> starts;
            int newlines = 0;
            for (int i = std::max(turn_begin, turn_end - block_limit - 256); i < turn_end; ++i) {
                if (llama_vocab_is_control(vocab, prompt[i])) {
                    newlines = 2;
                    continue;
                }
                const auto & t = text(prompt[i]);
                if (newlines >= 2 && t.find_first_not_of(" \t\r\n") != std::string::npos) starts.push_back(i);
                for (const char c : t) {
                    if (c == '\n') ++newlines;
                    else if (c != ' ' && c != '\t' && c != '\r') newlines = 0;
                }
            }
            const auto marked = [](const std::string & paragraph) {
                return paragraph.find('?') != std::string::npos || paragraph.find("？") != std::string::npos;
            };
            for (const bool strict : {true, false}) {
                for (int k = static_cast<int>(starts.size()) - 1; k >= 0 && turn_end - starts[k] <= block_limit; --k) {
                    const int paragraph_end = k + 1 < static_cast<int>(starts.size()) ? starts[k + 1] : turn_end;
                    const auto paragraph = words(starts[k], paragraph_end);
                    if (strict ? marked(paragraph) : asks(paragraph)) {
                        block_begin = starts[k];
                        ask_end = paragraph_end;
                        break;
                    }
                }
                if (block_begin >= 0) break;
            }
        }
        if (block_begin >= 0) take(block_begin, end);
        // Without such a block, the request is the last paragraph of the
        // turn, unless only the head reads as one (a question mark or a
        // request word).
        std::string question = block_begin >= 0 ? words(block_begin, ask_end)
                                                : words(std::max(query_begin, turn.begin), turn_end);
        if (const auto last = question.find_last_not_of(" \t\r\n"); last != std::string::npos) {
            question.resize(last + 1);
            // The lines before it are usually the end of the document, and
            // would pull the query toward them.
            if (const auto paragraph = question.rfind("\n\n"); block_begin < 0 && paragraph != std::string::npos) {
                question.erase(0, paragraph + 2);
            }
        }
        int term_begin = block_begin >= 0 ? block_begin : std::max(query_begin, 0);
        int term_end = block_begin >= 0 ? ask_end : static_cast<int>(prompt.size());
        if (head_asks && head_end < std::max(query_begin, turn.begin) && !asks(question)) {
            question = words(turn.begin, head_end);
            term_begin = turn.begin;
            term_end = head_end;
            // A question far above the end of a long document is easily lost:
            // with the question at both ends, 48 of 48 reworded lookups in
            // 700-line documents were answered, against 38 with it only first.
            // The caller repeats it at the end of the request (before
            // echo_at), after a blank line, inside this budget.
            std::vector<llama_token> echo;
            for (int i = turn.begin; i < turn.end && echo.empty(); ++i) {
                if (text(prompt[i]) == "\n\n") echo.push_back(prompt[i]);
            }
            echo.insert(echo.end(), prompt.begin() + turn.begin, prompt.begin() + head_end);
            if (used + static_cast<int>(echo.size()) <= capacity) {
                capacity -= static_cast<int>(echo.size());
                echo_tokens = std::move(echo);
                echo_at = turn.end;
            }
        }
        last_question = question;
        // Rarer question terms weigh more. A term in more than a quarter of
        // the sentences does not tell them apart and weighs nothing.
        const double count = static_cast<double>(sentences.size());
        const auto rarity = [&](int frequency) {
            return frequency > 0 && frequency * 4 <= count ? std::log(count / frequency) : 0.0;
        };
        std::unordered_map<std::string, int> query;
        for (int i = term_begin; i < term_end && query.size() < 64; ++i) {
            auto word = term(prompt[i]);
            if (!word.empty()) query.try_emplace(std::move(word), static_cast<int>(query.size()));
        }
        if (!query.empty()) {
            std::unordered_map<llama_token, int> index;
            std::vector<std::vector<int>> found(sentences.size());
            std::vector<int> frequency(query.size());
            for (size_t s = 0; s < sentences.size(); ++s) {
                for (int i = sentences[s].a; i < sentences[s].b; ++i) {
                    auto [entry, added] = index.try_emplace(prompt[i], -1);
                    if (added) {
                        const auto word = query.find(term(prompt[i]));
                        if (word != query.end()) entry->second = word->second;
                    }
                    if (entry->second >= 0 && std::find(found[s].begin(), found[s].end(), entry->second) == found[s].end()) {
                        found[s].push_back(entry->second);
                        ++frequency[entry->second];
                    }
                }
            }
            for (size_t s = 0; s < sentences.size(); ++s) {
                for (const int id : found[s]) sentences[s].score += rarity(frequency[id]);
            }
        }
        std::vector<size_t> ranked;
        for (size_t s = 0; s < sentences.size(); ++s) {
            if (sentences[s].score > 0) ranked.push_back(s);
        }
        std::stable_sort(ranked.begin(), ranked.end(), [&](size_t x, size_t y) {
            return sentences[x].score > sentences[y].score;
        });
        // Unusual sentences: those whose three rarest tokens occur in few
        // other sentences. In a routine log they are the exceptions.
        std::unordered_map<llama_token, int> spread;
        for (const auto & s : sentences) {
            std::vector<llama_token> distinct(prompt.begin() + s.a, prompt.begin() + s.b);
            std::sort(distinct.begin(), distinct.end());
            distinct.erase(std::unique(distinct.begin(), distinct.end()), distinct.end());
            for (const auto token : distinct) ++spread[token];
        }
        std::vector<std::pair<double, size_t>> unusual;
        for (size_t s = 0; s < sentences.size(); ++s) {
            if (sentences[s].framing) continue;
            std::vector<double> values;
            for (int i = sentences[s].a; i < sentences[s].b; ++i) values.push_back(std::log(count / spread.at(prompt[i])));
            std::sort(values.rbegin(), values.rend());
            values.resize(std::min<size_t>(values.size(), 3));
            unusual.push_back({std::accumulate(values.begin(), values.end(), 0.0) / std::max<size_t>(values.size(), 1), s});
        }
        std::stable_sort(unusual.begin(), unusual.end(), [](const auto & x, const auto & y) { return x.first > y.first; });
        // With a line ranker, the sentences closest to the question in
        // meaning fill the first part of the budget (its share).
        if (selector) {
            const double portion = selector_share >= 0 ? selector_share : selector->share();
            std::vector<size_t> candidates;
            std::vector<std::string> texts;
            for (size_t s = 0; s < sentences.size(); ++s) {
                if (sentences[s].framing) continue;
                std::string line;
                for (int i = sentences[s].a; i < sentences[s].b; ++i) line += text(prompt[i]);
                if (line.find_first_not_of(" \t\r\n") == std::string::npos) continue;
                candidates.push_back(s);
                texts.push_back(std::move(line));
            }
            if (!candidates.empty() && question.find_first_not_of(" \t\r\n") != std::string::npos) {
                const auto ranking = std::chrono::steady_clock::now();
                const auto similarity = selector->scores(question, texts);
                rank_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - ranking).count();
                std::vector<size_t> order(candidates.size());
                std::iota(order.begin(), order.end(), size_t{0});
                std::stable_sort(order.begin(), order.end(), [&](size_t x, size_t y) { return similarity[x] > similarity[y]; });
                for (const size_t k : order) {
                    if (used >= capacity * portion) break;
                    take(sentences[candidates[k]].a, sentences[candidates[k]].b);
                }
            }
        }
        // Half of the budget for the question, a quarter for unusual
        // sentences, then even coverage, then the question again.
        for (const size_t s : ranked) {
            if (used >= capacity / 2) break;
            take(sentences[s].a, sentences[s].b);
        }
        for (const auto & [value, s] : unusual) {
            if (used >= capacity * 3 / 4) break;
            take(sentences[s].a, sentences[s].b);
        }
        int rest = 0;
        for (const auto & s : sentences) rest += static_cast<int>(std::count(keep.begin() + s.a, keep.begin() + s.b, char(0)));
        const double share = rest > 0 ? std::min(1.0, double(capacity - used) / rest) : 0;
        double credit = 0;
        for (const auto & s : sentences) {
            if (std::all_of(keep.begin() + s.a, keep.begin() + s.b, [](char k) { return k; })) continue;
            credit += share;
            if (credit >= 1.0 - 1e-9 && take(s.a, s.b)) credit -= 1.0;
        }
        for (const size_t s : ranked) take(sentences[s].a, sentences[s].b);
        for (const auto & s : sentences) take(s.a, s.b);
        restored_ranges = json::array();
        std::vector<llama_token> result;
        for (int i = first; i < end; ++i) {
            if (!keep[i]) continue;
            if (i == first || !keep[i - 1]) restored_ranges.push_back({i, i});
            restored_ranges.back()[1] = i + 1;
            result.push_back(prompt[i]);
        }
        return result;
    }

    // Record-oriented input needs the label and the value, which can be
    // separated by more than half a window. Score complete lines against the
    // final user paragraph and allow multiple records within a finite budget.
    std::vector<llama_token> retrieve_records(int old_end) {
        auto original = retrieve_records(old_end, false);
        if (std::none_of(records.begin(), records.end(), [old_end](const Record & record) {
                return record.start < old_end && record.suffix_excluded;
            })) return original;

        // A heading such as "Training example only" when the request says to
        // ignore the training examples. Keep the original spans if excluding
        // it would restore more tokens or decoded bytes.
        auto original_ranges = restored_ranges;
        auto candidate = retrieve_records(old_end, true);
        const auto bytes = [&](const std::vector<llama_token> & ids) {
            size_t n = 0;
            for (auto token : ids) n += piece(token).size();
            return n;
        };
        if (candidate.size() <= original.size() && bytes(candidate) <= bytes(original)) return candidate;
        restored_ranges = std::move(original_ranges);
        return original;
    }

    std::vector<llama_token> retrieve_records(int old_end, bool suffix_policy) {
        if (!limit || old_end <= 0) return {};
        const auto & s = span();
        if (s.kind == UserSpan::Kind::none) return retrieve_diverse(old_end);
        const int begin = s.content_start;
        const int end = s.content_end;
        const int cutoff = std::min(old_end, end);
        if (cutoff <= begin) return retrieve_diverse(old_end);
        if (record_prompt_end != end) build_records(begin, end);
        if (records.empty()) return retrieve_diverse(old_end);

        const auto excluded = [&](const Record & record) {
            return record.excluded || (suffix_policy && record.suffix_excluded);
        };
        std::vector<size_t> selected;
        uint32_t covered = 0;
        // Reserve space for three complete evidence records and a bounded
        // continuation of the record across the exact-window boundary.
        int remaining = 4 * limit;
        // Preserve the start of a short record that straddles the KV cut.
        // Its remainder is already present in the exact local window. A
        // record that ends at the cut does not straddle it.
        int bridge = cutoff;
        for (const auto & record : records) {
            if (!excluded(record) && record.start < cutoff && cutoff < record.end &&
                record.end - record.start <= 2 * limit &&
                cutoff - record.start <= limit) {
                bridge = record.start;
                remaining -= cutoff - bridge;
                break;
            }
        }
        const bool focused_reference = std::count_if(records.begin(), records.end(), [&](const Record & record) {
            return record.has_reference && record.end <= bridge && !excluded(record) && record.terms;
        }) >= 2;
        // Identifiers that a selected record shares with a few other records,
        // such as a code given for an alias. The record they name is the
        // second hop, even when it repeats no word of the question.
        std::vector<std::string> links;
        const auto linked = [&](const Record & record) {
            return std::any_of(links.begin(), links.end(), [&](const std::string & id) {
                return std::binary_search(record.ids.begin(), record.ids.end(), id);
            });
        };
        // Copied spans. An identified record grows over the lines that follow
        // its heading, since a block can put the value on a later line.
        std::vector<std::pair<int,int>> spans;
        for (int slot = 0; slot < 3; ++slot) {
            double best = 0;
            size_t found = records.size();
            bool found_link = false;
            for (size_t i = 0; i < records.size(); ++i) {
                const auto & record = records[i];
                if (record.end > bridge || record.end - record.start > remaining || excluded(record) ||
                    std::any_of(spans.begin(), spans.end(), [&](const auto & span) {
                        return span.first <= record.start && record.end <= span.second;
                    })) continue;
                const bool link = linked(record);
                if (focused_reference && !record.has_reference && !link) continue;
                const uint32_t new_terms = record.terms & ~covered;
                if (!new_terms && !link) continue;
                const double value = (record.phrase_score + record_score(record.terms) +
                                      record_score(new_terms)) * (record.has_reference ? 2 : 1) * (link ? 2 : 1);
                if (value > best) {
                    best = value;
                    found = i;
                    found_link = link;
                }
            }
            if (found == records.size()) break;
            const auto & record = records[found];
            const int stop = record.has_reference || found_link
                ? block_end(record, std::min({bridge, record.start + limit, record.start + remaining}))
                : record.end;
            covered |= record.terms | span_terms(record.end, stop);
            remaining -= stop - record.start;
            selected.push_back(found);
            spans.push_back({record.start, stop});
            for (const auto & id : record.ids) {
                // Short numbers after a word (月3 in 12月3日) are too common to link records.
                if (static_cast<unsigned char>(id.front()) >= 0x80) continue;
                const auto count = record_ids.find(id);
                if (count != record_ids.end() && count->second >= 2 && count->second <= 4 &&
                    !std::binary_search(query_ids.begin(), query_ids.end(), id)) links.push_back(id);
            }
        }
        // A record that names the question's identifier is the evidence.
        // Replacing it with a fixed window can cut it or pick a neighbour.
        const bool identified = selected.size() == 1 && records[selected.front()].has_reference;
        if (selected.size() < (s.kind == UserSpan::Kind::inkling ? 2u : 1u) && !identified &&
            std::none_of(records.begin(), records.end(), excluded)) {
            auto legacy = retrieve_diverse(old_end);
            if (legacy.empty() && !selected.empty()) {
                restored_ranges = json::array();
                std::vector<llama_token> result;
                const auto & record = records[selected.front()];
                restored_ranges.push_back({record.start, record.end});
                result.insert(result.end(), prompt.begin() + record.start, prompt.begin() + record.end);
                if (bridge < cutoff) {
                    restored_ranges.push_back({bridge, cutoff});
                    result.insert(result.end(), prompt.begin() + bridge, prompt.begin() + cutoff);
                }
                return result;
            }
            if (selected.empty() || restored_ranges.size() != 1 || legacy.size() != size_t(limit)) {
                return legacy;
            }
            const auto & record = records[selected.front()];
            // When the old window starts in the middle of a complete short
            // record, include its heading and keep the token budget fixed.
            // Do not realign unrelated or already complete windows.
            if (record.start >= best_start || best_start - record.start > limit / 4 ||
                best_start >= record.end || record.end > record.start + limit ||
                record.start + limit > cutoff) return legacy;
            const int stop = record.start + limit;
            if (std::any_of(prompt.begin()+record.start,prompt.begin()+stop,[&](llama_token token) {
                return llama_vocab_is_control(vocab,token);
            })) return legacy;
            restored_ranges = json::array({json::array({record.start,stop})});
            return {prompt.begin()+record.start,prompt.begin()+stop};
        }

        restored_ranges = json::array();
        std::vector<llama_token> result;
        const auto append = [&](int first, int last) {
            restored_ranges.push_back({first, last});
            result.insert(result.end(), prompt.begin() + first, prompt.begin() + last);
        };
        // A block selected later can cover lines selected earlier. Copy each
        // prompt token once.
        std::sort(spans.begin(), spans.end());
        int copied_end = 0;
        for (const auto & [first, last] : spans) {
            if (std::max(first, copied_end) < last) append(std::max(first, copied_end), last);
            copied_end = std::max(copied_end, last);
        }
        if (bridge < cutoff) append(bridge, cutoff);
        return result;
    }

private:
    struct UserSpan {
        enum class Kind { none, inkling, chatml, llama3, gemma, framed, plain };
        Kind kind = Kind::none;
        int turn_start = 0;
        int content_start = 0;
        int content_end = 0;
    };

    struct Record {
        int start, end;
        uint32_t terms;
        double phrase_score;
        bool excluded;
        bool suffix_excluded;  // "<excluded label> only" as the heading
        bool has_reference;
        std::vector<std::string> ids;  // sorted identifiers in the line
    };

    // Codes and numbers (NX-349, SKU-946, 47320) compared as whole words.
    // Tokenizers split digits, so token terms cannot tell such records apart.
    // Full-width ASCII is folded, so ＮＸ－３４９ is NX-349.
    static std::vector<std::string> identifiers(std::string_view text) {
        std::string folded;
        folded.reserve(text.size());
        for (size_t i = 0; i < text.size(); ++i) {
            const auto c = static_cast<unsigned char>(text[i]);
            if (c == 0xEF && i + 2 < text.size()) {
                const unsigned code = ((c & 0x0Fu) << 12) | ((static_cast<unsigned char>(text[i + 1]) & 0x3Fu) << 6) |
                                      (static_cast<unsigned char>(text[i + 2]) & 0x3Fu);
                if (code >= 0xFF01 && code <= 0xFF5E) {
                    folded += static_cast<char>(code - 0xFF01 + 0x21);
                    i += 2;
                    continue;
                }
            }
            folded += static_cast<char>(c);
        }
        const auto alnum = [](char c) {
            return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
        };
        std::vector<std::string> result;
        for (size_t i = 0; i < folded.size();) {
            if (!alnum(folded[i])) {
                ++i;
                continue;
            }
            size_t j = i;
            int digits = 0;
            bool letters = false;
            while (j < folded.size()) {
                const char c = folded[j];
                if (alnum(c)) {
                    digits += c >= '0' && c <= '9';
                    letters |= c > '9';
                    ++j;
                } else if (std::string_view("-_./:").find(c) != std::string_view::npos &&
                           j + 1 < folded.size() && alnum(folded[j + 1])) {
                    ++j;
                } else {
                    break;
                }
            }
            // Short counts such as "3" or "10" are not identifiers, except
            // right after a word character of another script: 議題12, 第3.
            if ((letters && digits) || digits >= 3) {
                result.push_back(folded.substr(i, j - i));
            } else if (!letters && j - i <= 2 && i > 0 && static_cast<unsigned char>(folded[i - 1]) >= 0x80) {
                size_t lead = i - 1;
                while (lead > 0 && (static_cast<unsigned char>(folded[lead]) & 0xC0) == 0x80) --lead;
                const auto mark = std::string_view(folded).substr(lead, i - lead);
                // Not after CJK punctuation (U+3000-U+303F) such as 、。「
                if (!(mark.size() == 3 && static_cast<unsigned char>(mark[0]) == 0xE3 &&
                      static_cast<unsigned char>(mark[1]) == 0x80)) {
                    result.push_back(folded.substr(lead, j - lead));
                }
            }
            i = j;
        }
        std::sort(result.begin(), result.end());
        result.erase(std::unique(result.begin(), result.end()), result.end());
        return result;
    }

    static std::string ascii_lower(std::string_view text) {
        std::string out;
        out.reserve(text.size());
        for (unsigned char c : text) {
            out += (c >= 'A' && c <= 'Z') ? char(c + ('a' - 'A')) : char(c);
        }
        return out;
    }

    static std::string_view trim_spaces(std::string_view text) {
        while (!text.empty() && (text.front() == ' ' || text.front() == '\t' || text.front() == '\r')) {
            text.remove_prefix(1);
        }
        while (!text.empty() && (text.back() == ' ' || text.back() == '\t' || text.back() == '\r')) {
            text.remove_suffix(1);
        }
        return text;
    }

    const UserSpan & span() const {
        if (!span_ready) {
            user_span = detect_user_span();
            if (rendered.end > rendered.begin && user_span.kind != UserSpan::Kind::inkling) {
                // Preserve recognized user markers only when the template-derived
                // boundary confirms them. Ignore role-like strings in documents.
                const bool marker_matches = user_span.kind != UserSpan::Kind::plain &&
                    user_span.kind != UserSpan::Kind::none &&
                    std::abs(user_span.content_start - rendered.begin) <= 1 &&
                    std::abs(user_span.content_end - rendered.end) <= 1;
                user_span = {UserSpan::Kind::framed,
                    marker_matches ? std::min(user_span.turn_start, rendered.begin) : rendered.begin,
                    rendered.begin, rendered.end};
            }
            span_ready = true;
        }
        return user_span;
    }

    UserSpan detect_user_span() const {
        const int length = static_cast<int>(prompt.size());
        if (length == 0) return {};

        // 1. Inkling special tokens (preserved verbatim).
        const auto inkling_user = marker("<|message_user|>");
        if (inkling_user != LLAMA_TOKEN_NULL) {
            const auto it = std::find(prompt.rbegin(), prompt.rend(), inkling_user);
            if (it != prompt.rend()) {
                const auto inkling_end = marker("<|end_message|>");
                const int turn_start = static_cast<int>(it.base() - prompt.begin()) - 1;
                const int content_start = turn_start + 1;
                const int content_end = inkling_end != LLAMA_TOKEN_NULL
                    ? static_cast<int>(std::find(prompt.begin() + content_start, prompt.end(), inkling_end) - prompt.begin())
                    : length;
                return {UserSpan::Kind::inkling, turn_start, content_start, content_end};
            }
        }

        // Helper for "<start>user\n...<end>" single-token special templates (ChatML, Gemma).
        const auto match_role_newline = [&](UserSpan::Kind kind, std::string_view start_text,
                                            std::string_view end_text) -> UserSpan {
            const auto start_tok = marker(start_text);
            if (start_tok == LLAMA_TOKEN_NULL) return {};
            const auto end_tok = marker(end_text);
            for (int i = length - 1; i >= 0; --i) {
                if (prompt[i] != start_tok) continue;
                std::string header;
                int body = -1;
                for (int j = i + 1; j < length && header.size() < 24; ++j) {
                    if (llama_vocab_is_control(vocab, prompt[j])) break;
                    const auto p = piece(prompt[j]);
                    header += p;
                    const auto nl = header.find('\n');
                    if (nl != std::string::npos) {
                        if (trim_spaces(std::string_view(header.data(), nl)) == "user") {
                            const auto local_nl = p.find('\n');
                            body = (local_nl != std::string::npos && local_nl + 1 < p.size()) ? j : j + 1;
                        }
                        break;
                    }
                }
                if (body >= 0) {
                    int content_end = length;
                    for (int k = body; k < length; ++k) {
                        if ((end_tok != LLAMA_TOKEN_NULL && prompt[k] == end_tok) || prompt[k] == start_tok) {
                            content_end = k;
                            break;
                        }
                    }
                    return {kind, i, body, content_end};
                }
            }
            return {};
        };

        // 2. ChatML (Qwen2 / Qwen3) special tokens.
        if (auto found = match_role_newline(UserSpan::Kind::chatml, "<|im_start|>", "<|im_end|>");
            found.kind != UserSpan::Kind::none) {
            return found;
        }

        // 3. Llama-3 special tokens.
        const auto l3_start = marker("<|start_header_id|>");
        const auto l3_end = marker("<|end_header_id|>");
        if (l3_start != LLAMA_TOKEN_NULL && l3_end != LLAMA_TOKEN_NULL) {
            const auto l3_eot = marker("<|eot_id|>");
            for (int i = length - 1; i >= 0; --i) {
                if (prompt[i] != l3_start) continue;
                std::string role;
                int header_end = -1;
                const int scan_limit = std::min(length, i + 16);
                for (int j = i + 1; j < scan_limit; ++j) {
                    if (prompt[j] == l3_end) {
                        header_end = j;
                        break;
                    }
                    if (llama_vocab_is_control(vocab, prompt[j])) break;
                    role += piece(prompt[j]);
                }
                if (header_end >= 0 && trim_spaces(role) == "user") {
                    int body = header_end + 1;
                    while (body < length && !llama_vocab_is_control(vocab, prompt[body]) &&
                           piece(prompt[body]).find_first_not_of(" \t\r\n") == std::string::npos) {
                        ++body;
                    }
                    int content_end = length;
                    for (int k = body; k < length; ++k) {
                        if ((l3_eot != LLAMA_TOKEN_NULL && prompt[k] == l3_eot) || prompt[k] == l3_start) {
                            content_end = k;
                            break;
                        }
                    }
                    return {UserSpan::Kind::llama3, i, body, content_end};
                }
            }
        }

        // 4. Gemma special tokens.
        if (auto found = match_role_newline(UserSpan::Kind::gemma, "<start_of_turn>", "<end_of_turn>");
            found.kind != UserSpan::Kind::none) {
            return found;
        }

        // Gemma 4 renamed the role delimiters while retaining the same framing.
        if (auto found = match_role_newline(UserSpan::Kind::gemma, "<|turn>", "<turn|>");
            found.kind != UserSpan::Kind::none) {
            return found;
        }

        // 5. Text-level chat template fallback + plain-text fallback.
        std::unordered_map<llama_token, std::string> cache;
        std::string full_text;
        std::vector<size_t> offsets;
        offsets.reserve(length + 1);
        for (int i = 0; i < length; ++i) {
            offsets.push_back(full_text.size());
            if (!llama_vocab_is_control(vocab, prompt[i])) {
                auto [entry, inserted] = cache.try_emplace(prompt[i]);
                if (inserted) entry->second = piece(prompt[i]);
                full_text += entry->second;
            }
        }
        offsets.push_back(full_text.size());

        const auto token_at_byte = [&](size_t b) {
            const auto it = std::upper_bound(offsets.begin(), offsets.end(), b);
            const int idx = static_cast<int>(it - offsets.begin()) - 1;
            return std::clamp(idx, 0, length);
        };
        const auto token_after_byte = [&](size_t b) {
            const auto it = std::lower_bound(offsets.begin(), offsets.end(), b);
            return std::clamp(static_cast<int>(it - offsets.begin()), 0, length);
        };
        const auto match_text_template = [&](UserSpan::Kind kind, std::string_view open_a,
                                             std::string_view open_b, std::string_view close_a,
                                             std::string_view close_b, bool skip_leading_ws) -> UserSpan {
            size_t pos = full_text.rfind(open_a);
            size_t len = open_a.size();
            if (!open_b.empty()) {
                const size_t pos_b = full_text.rfind(open_b);
                if (pos_b != std::string::npos && (pos == std::string::npos || pos_b > pos)) {
                    pos = pos_b;
                    len = open_b.size();
                }
            }
            if (pos == std::string::npos) return {};
            size_t body_byte = pos + len;
            if (skip_leading_ws) {
                while (body_byte < full_text.size() &&
                       (full_text[body_byte] == '\n' || full_text[body_byte] == '\r')) {
                    ++body_byte;
                }
            }
            size_t end_byte = full_text.size();
            for (std::string_view closer : {close_a, close_b}) {
                if (closer.empty()) continue;
                const size_t cpos = full_text.find(closer, body_byte);
                if (cpos != std::string::npos && cpos < end_byte) end_byte = cpos;
            }
            return {kind, token_at_byte(pos), token_after_byte(body_byte), token_after_byte(end_byte)};
        };

        if (auto found = match_text_template(UserSpan::Kind::chatml, "<|im_start|>user\n",
                                             "<|im_start|>user\r\n", "<|im_end|>", "<|im_start|>", false);
            found.kind != UserSpan::Kind::none) {
            return found;
        }
        if (auto found = match_text_template(UserSpan::Kind::llama3, "<|start_header_id|>user<|end_header_id|>",
                                             "", "<|eot_id|>", "<|start_header_id|>", true);
            found.kind != UserSpan::Kind::none) {
            return found;
        }
        if (auto found = match_text_template(UserSpan::Kind::gemma, "<start_of_turn>user\n",
                                             "<start_of_turn>user\r\n", "<end_of_turn>", "<start_of_turn>", false);
            found.kind != UserSpan::Kind::none) {
            return found;
        }

        if (auto found = match_text_template(UserSpan::Kind::gemma, "<|turn>user\n",
                                             "<|turn>user\r\n", "<turn|>", "<|turn>", false);
            found.kind != UserSpan::Kind::none) {
            return found;
        }

        // Plain-text fallback: strip trailing "Answer:" / "assistant:" cue if present.
        int content_start = 0;
        while (content_start < length && llama_vocab_is_control(vocab, prompt[content_start])) {
            ++content_start;
        }
        int turn_start = content_start;
        int content_end = length;
        size_t trimmed_end = full_text.size();
        while (trimmed_end > 0 &&
               (full_text[trimmed_end - 1] == ' ' || full_text[trimmed_end - 1] == '\t' ||
                full_text[trimmed_end - 1] == '\r' || full_text[trimmed_end - 1] == '\n')) {
            --trimmed_end;
        }
        if (trimmed_end > 0) {
            const size_t last_nl = full_text.rfind('\n', trimmed_end - 1);
            if (last_nl != std::string::npos) {
                const auto last_line = trim_spaces(
                    std::string_view(full_text.data() + last_nl + 1, trimmed_end - (last_nl + 1)));
                const auto lowered = ascii_lower(last_line);
                if (lowered == "answer:" || lowered == "assistant:" ||
                    last_line == "回答:" || last_line == "回答：") {
                    content_end = token_after_byte(last_nl);
                    if (lowered == "assistant:") {
                        const auto prefix_lower = ascii_lower(std::string_view(full_text.data(), last_nl));
                        size_t upos = prefix_lower.rfind("\nuser: ");
                        size_t ulen = 7;
                        if (upos != std::string::npos) {
                            turn_start = token_after_byte(upos + 1);
                            content_start = token_after_byte(upos + ulen);
                        } else if (prefix_lower.rfind("user: ", 0) == 0) {
                            turn_start = content_start;
                            content_start = token_after_byte(6);
                        }
                    }
                }
            }
        }
        return {UserSpan::Kind::plain, turn_start, content_start, content_end};
    }

    llama_token marker(std::string_view text) const {
        llama_token token;
        return llama_tokenize(vocab, text.data(), text.size(), &token, 1, false, true) == 1
            ? token : LLAMA_TOKEN_NULL;
    }

    struct UserTurn {
        int header = -1;  // first token of the newest user header
        int begin = -1;   // first content token
        int end = -1;     // end-of-turn marker, or the prompt end
    };

    // The newest user turn of a chat template (Inkling, ChatML, Llama 3,
    // Gemma), as span() finds it. Plain text without a template has none.
    UserTurn user_turn() const {
        const auto & s = span();
        if (s.kind == UserSpan::Kind::none || s.kind == UserSpan::Kind::plain) return {};
        return {s.turn_start, s.content_start, s.content_end};
    }

    double record_score(uint32_t terms) const {
        double score = 0;
        while (terms) {
            const unsigned index = lowest_bit(terms);
            score += record_weights[index];
            terms &= terms - 1;
        }
        return score;
    }

    static std::vector<std::string> excluded_labels(const std::string & query) {
        std::vector<std::string> labels;
        static const std::regex english(
            R"((?:^|[.!?]\s+)(?:please\s+)?(?:ignore|omit|exclude|do not use)\s+(?:the\s+)?([^.!?,;]+))",
            std::regex::icase);
        for (std::sregex_iterator it(query.begin(),query.end(),english), end; it!=end; ++it) {
            const auto label = (*it)[1].str();
            if (label.size() <= 48) labels.push_back(label);
        }
        // Extract the object of an explicit exclusion from the user's text.
        // Match only the record heading, so an audit record describing an
        // exclusion does not itself become excluded.
        for (std::string_view verb : {"は除外", "を除外", "を採用しない", "は採用しない",
                                      "を使わない", "は使わない", "は採用せず"}) {
            const auto at = query.find(verb);
            if (at == std::string::npos) continue;
            size_t first = 0;
            for (std::string_view separator : {"。", "、", "\n"}) {
                const auto boundary = query.rfind(separator, at);
                if (boundary != std::string::npos) first = std::max(first,boundary+separator.size());
            }
            auto label = query.substr(first,at-first);
            for (std::string_view generic : {"の記録", "の文書", "の項目"}) {
                if (label.size() > generic.size() &&
                    label.compare(label.size()-generic.size(),generic.size(),generic)==0) {
                    label.resize(label.size()-generic.size());
                    break;
                }
            }
            if (!label.empty() && label.size() <= 36) labels.push_back(std::move(label));
        }
        return labels;
    }

    static std::string_view record_heading(std::string_view line) {
        const auto start = line.find_first_not_of(" \t\r");
        if (start == std::string_view::npos) return {};
        line.remove_prefix(start);
        for (const auto & shape : {std::pair{std::string_view("【"),std::string_view("】")},
                                   std::pair{std::string_view("["),std::string_view("]")}}) {
            if (line.compare(0,shape.first.size(),shape.first) != 0) continue;
            const auto end = line.find(shape.second,shape.first.size());
            if (end != std::string_view::npos)
                return line.substr(shape.first.size(),end-shape.first.size());
        }
        const auto end = line.find_first_of(":|\r\n");
        return end > 48 ? std::string_view{} : line.substr(0,end);
    }

    // Reference IDs use ASCII letters, digits, hyphens and underscores.
    // A clipped token window is not an identifier boundary.
    static bool reference_char(unsigned char c) {
        return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
               (c >= '0' && c <= '9') || c == '-' || c == '_';
    }

    static bool reference_boundary(std::string_view text, size_t first, size_t last,
                                   bool left_continues, bool right_continues) {
        return !(first ? reference_char(text[first - 1]) : left_continues) &&
               !(last < text.size() ? reference_char(text[last]) : right_continues);
    }

    void build_records(int begin, int end) {
        record_prompt_end = end;
        records.clear();
        // Cache token pieces once, including newlines. Never re-tokenize
        // normalized text as evidence.
        std::unordered_map<llama_token,std::string> cache;
        std::vector<std::pair<int,int>> lines;
        int start = begin;
        for (int i = begin; i < end; ++i) {
            const auto token = prompt[i];
            auto [entry, inserted] = cache.try_emplace(token);
            if (inserted) entry->second = piece(token);
            if (entry->second.find('\n') != std::string::npos || llama_vocab_is_control(vocab, token)) {
                if (i + 1 > start) lines.push_back({start, i + 1});
                start = i + 1;
            }
        }
        if (start < end) lines.push_back({start, end});
        while (!lines.empty() && std::all_of(prompt.begin() + lines.back().first,
                 prompt.begin() + lines.back().second, [&](llama_token id) {
                     return cache.at(id).find_first_not_of(" \t\n\r") == std::string::npos;
                 })) lines.pop_back();
        line_bounds = lines;
        token_terms.clear();
        if (lines.size() < 3) return;
        const int query_start = std::max(lines.back().first, end - 128);
        const auto reference_continues = [&](int token, int step) {
            for (int i = token; i >= begin && i < end; i += step) {
                if (llama_vocab_is_control(vocab, prompt[i])) return false;
                const auto & text = cache.at(prompt[i]);
                if (!text.empty()) return reference_char(step < 0 ? text.back() : text.front());
            }
            return false;
        };
        const int query_begin = std::max(lines.back().first, end - 256);
        std::string query_text;
        for (int i = query_begin; i < end; ++i) query_text += cache.at(prompt[i]);
        const auto labels = excluded_labels(query_text);
        // A window that starts inside an identifier clips it: that part is
        // not one of the question's identifiers.
        std::string_view query_view(query_text);
        if (reference_continues(query_begin - 1, -1)) {
            size_t clipped = 0;
            while (clipped < query_view.size() && reference_char(static_cast<unsigned char>(query_view[clipped]))) ++clipped;
            query_view.remove_prefix(clipped);
        }
        query_ids = identifiers(query_view);
        record_ids.clear();
        std::unordered_map<std::string,int> query;
        std::unordered_map<uint64_t,int> phrases;
        const auto join = [](llama_token a, llama_token b) {
            return (static_cast<uint64_t>(a) << 32) | static_cast<uint32_t>(b);
        };
        for (int i = query_start; i < end; ++i) {
            const auto token = prompt[i];
            auto word = term(token);
            if (!word.empty() && query.size() < 32) query.try_emplace(std::move(word),query.size());
            if (i > query_start) phrases.try_emplace(join(prompt[i - 1], token),0);
        }
        if (query.empty()) return;
        std::unordered_map<llama_token,int> index;
        std::array<int,32> counts{};
        token_terms_begin = begin;
        token_terms.assign(query_start - begin, -1);
        for (int i = begin; i < query_start; ++i) {
            auto [entry, added] = index.try_emplace(prompt[i], -1);
            if (added) {
                const auto word = query.find(term(prompt[i]));
                if (word != query.end()) entry->second = word->second;
            }
            token_terms[i - begin] = static_cast<int8_t>(entry->second);
            if (entry->second >= 0) ++counts[entry->second];
            if (i > begin) {
                const auto hit = phrases.find(join(prompt[i-1], prompt[i]));
                if (hit != phrases.end()) ++hit->second;
            }
        }
        for (size_t i = 0; i < query.size(); ++i)
            record_weights[i] = std::log1p(double(query_start - begin) / (1.0 + counts[i]));
        std::vector<std::pair<int,int>> candidates;
        candidates.reserve(lines.size());
        const int max_rec = std::max(4, 2 * limit);
        const int step_rec = std::max(4, limit);
        for (const auto & line : lines) {
            const auto [la, lb] = line;
            if (lb > query_start || lb - la < 3) continue;
            if (lb - la <= max_rec) {
                candidates.push_back({la, lb});
            } else {
                for (int s = la; s < lb; s += step_rec) {
                    const int e = std::min(lb, s + max_rec);
                    if (e - s >= 3) candidates.push_back({s, e});
                    if (e == lb) break;
                }
            }
        }
        for (const auto & line : candidates) {
            const auto [a,b] = line;
            if (b > query_start || b-a < 3 || b-a > max_rec ||
                std::any_of(prompt.begin()+a,prompt.begin()+b,[&](llama_token token) {
                    return llama_vocab_is_control(vocab,token);
                })) continue;
            uint32_t terms = 0;
            double score = 0;
            for (int i=a; i<b; ++i) {
                const int k = index.at(prompt[i]);
                if (k >= 0) terms |= uint32_t{1} << k;
                if (i > a) {
                    const auto p = phrases.find(join(prompt[i-1], prompt[i]));
                    if (p != phrases.end()) score += std::log1p(double(query_start-begin) / (1.0+p->second));
                }
            }
            std::string raw;
            for (int i = a; i < b; ++i) raw += cache.at(prompt[i]);
            const auto heading = record_heading(raw);
            const auto normalized = labels.empty() ? std::string{} : ascii_lower(trim_spaces(heading));
            const bool excluded = std::any_of(labels.begin(), labels.end(), [&](const std::string & label) {
                return heading.find(label) != std::string_view::npos;
            });
            constexpr std::string_view suffix = " only";
            bool suffix_excluded = false;
            if (!excluded && normalized.size() > suffix.size() &&
                normalized.compare(normalized.size() - suffix.size(), suffix.size(), suffix) == 0) {
                const auto parent_heading = normalized.substr(0, normalized.size() - suffix.size());
                suffix_excluded = std::any_of(labels.begin(), labels.end(), [&](const std::string & label) {
                    return parent_heading == label || parent_heading + "s" == label;
                });
            }
            auto ids = identifiers(raw);
            const bool has_reference = std::any_of(query_ids.begin(), query_ids.end(), [&](const std::string & id) {
                return std::binary_search(ids.begin(), ids.end(), id);
            });
            for (const auto & id : ids) ++record_ids[id];
            records.push_back({a,b,terms,score,excluded,suffix_excluded,has_reference,std::move(ids)});
        }
    }

    // Query terms that occur in prompt[first, last).
    uint32_t span_terms(int first, int last) const {
        uint32_t terms = 0;
        for (int i = std::max(first, token_terms_begin);
             i < last && i - token_terms_begin < static_cast<int>(token_terms.size()); ++i) {
            if (const int id = token_terms[i - token_terms_begin]; id >= 0) terms |= uint32_t{1} << id;
        }
        return terms;
    }

    // The end of the block that a record heads: the lines after it, up to a
    // line that opens like the record itself (its next sibling), a blank or
    // framing line, or max_end. Digits are ignored when comparing openings,
    // so lines that start with different numbers are still siblings.
    int block_end(const Record & record, int max_end) const {
        const auto opening = [&](int index) {
            auto text = piece(prompt[index]);
            for (char & c : text) {
                if (c >= '0' && c <= '9') c = '0';
            }
            return text;
        };
        const auto first = opening(record.start);
        int stop = record.end;
        for (auto line = std::lower_bound(line_bounds.begin(), line_bounds.end(), std::pair{record.end, 0});
             line != line_bounds.end() && line->first == stop && line->second <= max_end; ++line) {
            const auto [a, b] = *line;
            if (opening(a) == first) break;
            bool blank = true;
            for (int i = a; i < b; ++i) {
                if (llama_vocab_is_control(vocab, prompt[i])) return stop;
                blank = blank && piece(prompt[i]).find_first_not_of(" \t\r\n") == std::string::npos;
            }
            if (blank) break;
            stop = b;
        }
        return stop;
    }

    static bool word_char(unsigned char c) {
        return c >= 128 || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
               (c >= '0' && c <= '9');
    }

    std::string piece(llama_token token) const {
        char bytes[256];
        const int size = llama_token_to_piece(vocab, token, bytes, sizeof(bytes), 0, false);
        return size > 0 ? std::string(bytes, size) : std::string{};
    }

    std::string term(llama_token token) const {
        if (llama_vocab_is_control(vocab, token)) {
            return {};
        }
        std::string result;
        bool non_ascii = false;
        for (const unsigned char c : piece(token)) {
            if (!word_char(c)) {
                continue;
            }
            non_ascii |= c >= 128;
            result += c >= 'A' && c <= 'Z' ? char(c + ('a' - 'A')) : char(c);
        }
        return result.size() >= 3 || non_ascii ? result : std::string{};
    }

    const llama_vocab * vocab;
    const std::vector<llama_token> & prompt;
    int limit;
    RenderedUserSpan rendered;
    mutable bool span_ready = false;
    mutable UserSpan user_span;
    int archive_end = 0;
    std::vector<int8_t> matches;
    std::vector<double> weights;
    std::vector<int> win_counts;
    int win_end = 0;
    int win_active = 0;
    double win_score = 0;
    int best_start = 0;
    int best_end = 0;
    double best_score = 0;
    json restored_ranges = json::array();
    int record_prompt_end = -1;
    std::array<double,32> record_weights{};
    std::vector<Record> records;
    std::vector<std::string> query_ids;                  // sorted identifiers in the question
    std::unordered_map<std::string,int> record_ids;      // records naming each identifier
    std::vector<std::pair<int,int>> line_bounds;         // every line of the request
    std::vector<int8_t> token_terms;                     // query term per archived token, or -1
    int token_terms_begin = 0;
};

using TokenObserver = std::function<bool(const std::vector<llama_token> &)>;
using ResponseStarts = std::vector<std::vector<llama_token>>;

class ResponsePrefix {
public:
    explicit ResponsePrefix(ResponseStarts candidates) : starts(std::move(candidates)) {}

    bool active() const { return !starts.empty(); }

    llama_token sample(Session & session, llama_sampler * sampler, int vocabulary, int output_index = -1) {
        allowed.clear();
        for (const auto & start : starts) {
            allowed.push_back(start[position]);
        }
        const auto token = session.sample(sampler, vocabulary, allowed, output_index);
        const auto complete = [&](const auto & start) {
            return start[position] == token && start.size() == position + 1;
        };
        if (std::any_of(starts.begin(), starts.end(), complete)) {
            starts.clear();
        } else {
            starts.erase(std::remove_if(starts.begin(), starts.end(), [&](const auto & start) {
                return start[position] != token;
            }), starts.end());
        }
        ++position;
        return token;
    }

private:
    ResponseStarts starts;
    std::vector<llama_token> allowed;
    size_t position = 0;
};

struct TextBoundary {
    llama_token end = LLAMA_TOKEN_NULL;
    llama_token thinking = LLAMA_TOKEN_NULL;
    llama_token text = LLAMA_TOKEN_NULL;

    bool ends(const llama_vocab * vocab, llama_token token, bool & in_text) const {
        if (token == thinking) {
            in_text = false;
        } else if (token == text) {
            in_text = true;
        }
        return llama_vocab_is_eog(vocab, token) || (in_text && token == end);
    }
};

// The state after the earlier turns of a chat. Each turn sends the whole
// history again; when the next prompt starts with these tokens, only the rest
// is read. The state is saved where the reply header starts, so the previous
// answer is read again as the template renders it into the history.
struct PromptCache {
    std::vector<llama_token> tokens;
    std::vector<uint8_t> state;
    bool compact_kv = false;
    int snapshots = 0;
};

// Prompt lookup: where the newest few tokens of the prompt and reply appeared
// before, the tokens that followed them there, at most count of them. Replies
// often copy names, numbers and phrases from the prompt or from themselves.
static std::vector<llama_token> lookup_draft(const std::vector<llama_token> & prompt,
                                             const std::vector<llama_token> & reply, int count) {
    constexpr int longest = 4;
    const int shortest = lookup_match;
    const size_t total = prompt.size() + reply.size();
    const auto at = [&](size_t i) { return i < prompt.size() ? prompt[i] : reply[i - prompt.size()]; };
    for (int match = longest; match >= shortest; --match) {
        if (total <= static_cast<size_t>(match)) {
            continue;
        }
        const size_t tail = total - match;
        // The newest earlier occurrence.
        for (size_t start = tail; start-- > 0;) {
            int same = 0;
            while (same < match && at(start + same) == at(tail + same)) {
                ++same;
            }
            if (same == match) {
                std::vector<llama_token> draft;
                for (size_t i = start + match; i < total && static_cast<int>(draft.size()) < count; ++i) {
                    draft.push_back(at(i));
                }
                return draft;
            }
        }
    }
    return {};
}

// Where the newest turn header starts (ChatML, Llama 3, Gemma, Inkling), or
// the last prompt token. The prompt's state up to there can be reused.
static size_t reply_start(const llama_vocab * vocab, const std::vector<llama_token> & prompt) {
    std::vector<llama_token> openers;
    for (std::string_view marker : {"<|im_start|>", "<|start_header_id|>", "<start_of_turn>", "<|message_model|>"}) {
        llama_token token;
        if (llama_tokenize(vocab, marker.data(), marker.size(), &token, 1, false, true) == 1 &&
                llama_vocab_is_control(vocab, token)) {
            openers.push_back(token);
        }
    }
    const auto last = std::find_first_of(prompt.rbegin(), prompt.rend(), openers.begin(), openers.end());
    const size_t start = last == prompt.rend() ? prompt.size() : static_cast<size_t>(prompt.rend() - last) - 1;
    // At least the last prompt token is read, for the first answer's logits.
    return std::min(start, prompt.size() - 1);
}

struct SamplingParams {
    float temperature = 0.0f;
    float top_p = 1.0f;
    uint32_t seed = 0;
};

static json full_context(llama_model * model, const std::vector<llama_token> & prompt,
                         int budget, int threads, llama_sampler * sampler = nullptr,
                         const TextBoundary & boundary = {}, const TokenObserver & observe = {},
                         ResponseStarts starts = {}, const std::vector<llama_token> & draft = {},
                         PromptCache * cache = nullptr, int lookup = 0) {
    using Clock = std::chrono::steady_clock;
    const auto started = Clock::now();
    double prefill_seconds = 0;
    const auto * vocab = llama_model_get_vocab(model);
    const size_t split = cache ? reply_start(vocab, prompt) : 0;
    size_t reused = 0;
    // Inkling also stores short-convolution state. Retain enough snapshots
    // to roll that state back alongside the attention keys and values.
    // Prompt lookup keeps the reply exactly as greedy decoding would.
    const int guesses = sampler ? 0 : lookup;
    const int rollback = std::max(draft.size() > 1 ? static_cast<int>(draft.size()) - 1 : 0, guesses);
    // Reserve room for ordinary answers before growing towards the caller's
    // full token budget. Cache allocation must not depend on the user supplying
    // a small output limit.
    int room = std::min(budget, 512);
    std::unique_ptr<Session> target;
    bool compact_kv = false;
    // Only the last prompt token and the draft rows return logits. Bounding
    // the output rows keeps the compute buffer small for large batches.
    const auto outputs = static_cast<uint32_t>(std::max<size_t>({1, draft.size(), static_cast<size_t>(guesses) + 1}));
    const auto allocate = [&](int snapshots) {
        target.reset();
        const int limit = static_cast<int>(prompt.size()) + room;
        try {
            target = std::make_unique<Session>(model, limit, threads, false, outputs, snapshots, compact_kv);
        } catch (const std::runtime_error &) {
            if (compact_kv) {
                throw;
            }
            compact_kv = true;
            target = std::make_unique<Session>(model, limit, threads, false, outputs, snapshots, compact_kv);
        }
        const auto before_prefill = Clock::now();
        size_t read = 0;
        if (cache && (snapshots == 0 || draft.empty())) {
            if (!cache->state.empty() && cache->compact_kv == compact_kv && cache->snapshots == snapshots &&
                    cache->tokens.size() < prompt.size() &&
                    std::equal(cache->tokens.begin(), cache->tokens.end(), prompt.begin()) &&
                    target->load_state(cache->state, static_cast<llama_pos>(cache->tokens.size()))) {
                read = cache->tokens.size();
            }
            reused = read;
            if (split > read) {
                target->append(prompt.data() + read, split - read);
                cache->state = target->save_state();
                cache->tokens.assign(prompt.begin(), prompt.begin() + split);
                cache->compact_kv = compact_kv;
                cache->snapshots = snapshots;
                read = split;
            }
        }
        target->append(prompt.data() + read, prompt.size() - read);
        target->synchronize();
        prefill_seconds += std::chrono::duration<double>(Clock::now() - before_prefill).count();
    };
    allocate(rollback);
    const double initial_prefill_seconds = prefill_seconds;
    const int vocabulary = llama_vocab_n_tokens(vocab);
    ResponsePrefix prefix(std::move(starts));
    std::vector<llama_token> tokens;
    bool stopped = false;
    bool in_text = true;
    size_t accepted = 0;
    auto sampled_first = started, sampled_last = started;
    const auto commit = [&](llama_token token) {
        sampled_last = Clock::now();
        if (tokens.empty()) {
            sampled_first = sampled_last;
        }
        tokens.push_back(token);
        stopped = boundary.ends(vocab, token, in_text) || (observe && !observe(tokens));
    };

    if (!draft.empty()) {
        const auto first = prefix.sample(*target, sampler, vocabulary);
        commit(first);
        if (first == draft.front()) {
            ++accepted;
            if (!stopped && draft.size() > 1) {
                // Verify the remaining proposal in one causal batch. Only the
                // target sampler advances. Discard speculative KV on mismatch.
                target->append_draft(draft.data(), draft.size() - 1);
                for (size_t i = 1; i < draft.size(); ++i) {
                    const auto token = prefix.sample(*target, sampler, vocabulary, i - 1);
                    commit(token);
                    if (token == draft[i]) {
                        ++accepted;
                    }
                    if (stopped) {
                        break;
                    }
                    if (token != draft[i]) {
                        if (!target->discard_after(prompt.size() + i)) {
                            target->reset();
                            target->append(prompt.data(), prompt.size());
                            target->append(tokens.data(), i);
                        }
                        break;
                    }
                }
            }
        }
    }
    size_t guessed = 0, guessed_right = 0;
    std::vector<llama_token> guess;
    while (!stopped && tokens.size() < static_cast<size_t>(budget)) {
        if (!tokens.empty()) {
            if (target->position == static_cast<llama_pos>(prompt.size()) + room) {
                room = std::min(budget, room * 2);
                allocate(guesses);
                target->append(tokens.data(), tokens.size() - 1);
            }
            // The newest token goes in one batch with the guessed tokens after
            // it. Each row's logits check the next guess; the first mismatch
            // is replaced by the model's own token and the rest is discarded.
            const int fits = std::min({guesses,
                                       static_cast<int>(prompt.size()) + room - static_cast<int>(target->position) - 1,
                                       budget - static_cast<int>(tokens.size()) - 1});
            guess = fits > 0 ? lookup_draft(prompt, tokens, fits) : std::vector<llama_token>{};
            if (!guess.empty()) {
                const llama_pos base = target->position;
                guess.insert(guess.begin(), tokens.back());
                target->append_draft(guess.data(), static_cast<int>(guess.size()));
                guessed += guess.size() - 1;
                for (size_t i = 0; i < guess.size(); ++i) {
                    const auto token = prefix.sample(*target, sampler, vocabulary, static_cast<int>(i));
                    commit(token);
                    const bool right = i + 1 < guess.size() && token == guess[i + 1];
                    guessed_right += right;
                    if (right && !stopped) {
                        continue;
                    }
                    if (i + 1 < guess.size() && !target->discard_after(base + static_cast<llama_pos>(i) + 1)) {
                        target->reset();
                        target->append(prompt.data(), prompt.size());
                        target->append(tokens.data(), tokens.size() - 1);
                    }
                    break;
                }
                continue;
            }
            target->step(tokens.back());
        }
        commit(prefix.sample(*target, sampler, vocabulary));
    }
    if (!stopped && !tokens.empty() && target->position < static_cast<llama_pos>(prompt.size()) + room) {
        target->step(tokens.back());
    }
    return {{"mode", "baseline"}, {"tokens", tokens}, {"text", detokenize(vocab, tokens)},
            {"global_positions", target->position}, {"prompt_tokens", prompt.size()}, {"stopped", stopped},
            {"draft_proposed", draft.size()}, {"draft_accepted", accepted},
            {"lookup_proposed", guessed}, {"lookup_accepted", guessed_right},
            {"cached_prompt_tokens", reused},
            {"prefill_seconds", initial_prefill_seconds},
            {"first_seconds", std::chrono::duration<double>(sampled_first - started).count()},
            {"decode_seconds", std::chrono::duration<double>(sampled_last - sampled_first).count()},
            {"total_seconds", std::chrono::duration<double>(Clock::now() - started).count()},
            {"kv_type", kv_type_name(compact_kv)}};
}

static json recgen(Weights & weights, llama_model * model, const std::vector<llama_token> & prompt,
                   int chunk, int history_limit, int recall_limit, int budget, int threads,
                   llama_sampler * sampler = nullptr, const TextBoundary & boundary = {},
                   const TokenObserver & observe = {}, ResponseStarts starts = {}) {
    const int complete = static_cast<int>(prompt.size()) / chunk;
    const float scale = rms(weights.embedding(prompt.front()));
    require(std::isfinite(scale) && scale > 0, "invalid original embedding RMS");
    Session coarse(model, std::max(1, static_cast<int>((prompt.size() + budget) / chunk)), threads);
    const auto * vocab = llama_model_get_vocab(model);
    PromptRecall recall(vocab, prompt, recall_limit);
    // One parent prefix, retrieved span, recent history, and at most chunk - 1 new positions.
    Session local(model, recall_limit + history_limit + chunk + 1, threads);
    std::vector<std::vector<float>> states;
    states.reserve(chunk);
    int consumed = complete * chunk;
    int coarse_prefixes = 0;
    int recall_prefixes = 0;
    int max_retrieved = 0;
    std::vector<llama_token> history(
        prompt.begin() + std::max(0, consumed - history_limit), prompt.begin() + consumed);
    const auto remember = [&](llama_token token) {
        ++consumed;
        if (history_limit > 0) {
            if (static_cast<int>(history.size()) == history_limit) {
                history.erase(history.begin());
            }
            history.push_back(token);
        }
    };
    const auto start_chunk = [&] {
        local.reset();
        if (coarse.position > 0 && consumed > static_cast<int>(history.size())) {
            local.step(at_scale(coarse.hidden(), scale));
            ++coarse_prefixes;
        }
        const auto retrieved = recall.retrieve(consumed - static_cast<int>(history.size()));
        if (!retrieved.empty()) {
            local.append(retrieved.data(), static_cast<int>(retrieved.size()));
            ++recall_prefixes;
            max_retrieved = std::max(max_retrieved, static_cast<int>(retrieved.size()));
        }
        if (!history.empty()) {
            local.append(history.data(), static_cast<int>(history.size()));
        }
    };

    constexpr int prefill_batch = 128;
    std::vector<std::vector<float>> latents;
    latents.reserve(prefill_batch);
    for (int block = 0; block < complete; ++block) {
        for (int offset = 0; offset < chunk; ++offset) {
            states.push_back(weights.embedding(prompt[block * chunk + offset]));
        }
        latents.push_back(chunk_summary(states, scale));
        states.clear();
        const bool final_batch = block + 1 == complete;
        if (final_batch || static_cast<int>(latents.size()) == prefill_batch) {
            coarse.prefill_latents(latents, final_batch);
            latents.clear();
        }
    }
    start_chunk();
    for (size_t i = complete * chunk; i < prompt.size(); ++i) {
        states.push_back(local.position == 0 ? weights.embedding(prompt[i]) : local.hidden());
        local.step(prompt[i]);
        remember(prompt[i]);
    }

    std::vector<llama_token> tokens;
    int local_peak = local.position;
    int recursive_updates = 0;
    bool stopped = false;
    bool in_text = true;
    ResponsePrefix prefix(std::move(starts));
    for (int i = 0; i < budget; ++i) {
        const auto token = prefix.sample(local, sampler, llama_vocab_n_tokens(vocab));
        tokens.push_back(token);
        if (boundary.ends(vocab, token, in_text)) {
            stopped = true;
            break;
        }
        if (observe && !observe(tokens)) {
            stopped = true;
            break;
        }
        // The hidden row that predicted this token is its top-down reconstruction.
        states.push_back(local.hidden());
        remember(token);
        if (static_cast<int>(states.size()) == chunk) {
            coarse.step(chunk_summary(states, scale));
            ++recursive_updates;
            if (consumed == static_cast<int>(history.size())) {
                local.step(token);
            } else {
                start_chunk();
            }
            states.clear();
        } else {
            local.step(token);
        }
        local_peak = std::max(local_peak, local.position);
    }
    require(local_peak <= recall_limit + history_limit + chunk &&
                coarse.position == complete + recursive_updates,
            "RecGen violated its position budget");
    return {{"mode", "recgen"}, {"tokens", tokens}, {"text", detokenize(vocab, tokens)},
            {"prompt_tokens", prompt.size()}, {"stopped", stopped},
            {"prefill_chunks", complete}, {"recursive_updates", recursive_updates},
            {"global_positions", coarse.position}, {"max_local_positions", local_peak},
            {"coarse_prefixes", coarse_prefixes}, {"exact_history_limit", history_limit},
            {"recall_prefixes", recall_prefixes}, {"max_retrieved_positions", max_retrieved},
            {"recall_source_range", recall.range()}};
}

#include "hiergen_model.h"
#include "photon_retrofit.h"

static json receive_bundle_config() {
    std::string line;
    require(bool(std::getline(std::cin, line)), "missing PHOTON bundle initialization");
    auto manifest = json::parse(line);
    require(manifest.at("format") == portable_format, "unsupported PHOTON bundle configuration");
    const auto source = manifest.at("source").at("path").get<std::string>();
    const auto weights = manifest.at("hierarchy").at("weights").get<std::string>();
    require(fs::u8path(source).is_absolute() && fs::u8path(weights).is_absolute(), "invalid PHOTON cache paths");
    return manifest;
}

static std::vector<llama_token> tokenize(llama_model * model, const std::string & text, int prompt_limit) {
    require(!text.empty() && text.size() <= 4 * 1024 * 1024, "invalid prompt size");
    const auto * vocab = llama_model_get_vocab(model);
    const int count = -llama_tokenize(vocab, text.data(), text.size(), nullptr, 0, true, true);
    require(count > 0 && count <= prompt_limit, "prompt exceeds the model context");
    std::vector<llama_token> prompt(count);
    require(llama_tokenize(vocab, text.data(), text.size(), prompt.data(), count, true, true) == count,
            "could not tokenize the prompt");
    return prompt;
}

// Project byte offsets from the rendered template onto the already-tokenized
// prompt. A boundary-spanning token belongs to the span at the start, but not
// at the end: avoid feeding a following role marker into retrieval.
static RenderedUserSpan rendered_user_span(llama_model * model, const std::string & text,
                                            const std::vector<llama_token> & prompt,
                                            const json & bounds) {
    if (!bounds.is_array() || bounds.size() != 2 ||
        !bounds[0].is_number_integer() || !bounds[1].is_number_integer()) return {};
    const auto begin = bounds[0].get<int64_t>();
    const auto end = bounds[1].get<int64_t>();
    if (begin < 0 || end <= begin || end > static_cast<int64_t>(text.size())) return {};
    const auto utf8_boundary = [&](int64_t offset) {
        return offset == static_cast<int64_t>(text.size()) ||
               (static_cast<unsigned char>(text[offset]) & 0xc0) != 0x80;
    };
    if (!utf8_boundary(begin) || !utf8_boundary(end)) return {};
    const auto * vocab = llama_model_get_vocab(model);
    const auto align = [&](int64_t bytes) {
        if (bytes == static_cast<int64_t>(text.size())) return static_cast<int>(prompt.size());
        const int count = -llama_tokenize(vocab, text.data(), bytes, nullptr, 0, true, true);
        if (count < 0 || count > static_cast<int>(prompt.size()) + 8) return -1;
        std::vector<llama_token> prefix(count);
        if (llama_tokenize(vocab, text.data(), bytes, prefix.data(), count, true, true) != count) return -1;
        const auto mismatch = std::mismatch(prefix.begin(), prefix.end(), prompt.begin(), prompt.end());
        if (prefix.end() - mismatch.first > 8) return -1;
        return static_cast<int>(mismatch.second - prompt.begin());
    };
    const int a = align(begin), b = align(end);
    return a >= 0 && b > a ? RenderedUserSpan{a, b} : RenderedUserSpan{};
}

class Runtime {
public:
    explicit Runtime(json config, const GpuOptions & options = {})
        : manifest(std::move(config)), weights(fs::u8path(manifest.at("source").at("path").get<std::string>()),
                                                  manifest.at("format") == portable_format),
          model(load_checked(options)) {
        const auto & version = manifest.at("format");
        if (version == hiergen_format || version == portable_format ||
            version == retrofit_format || version == retrofit_pooling_format ||
            version == retrofit_split_pooling_format) {
            const auto & description = manifest.at("hierarchy");
            const auto path = fs::u8path(description.at("weights").get<std::string>());
            if (version != hiergen_format && version != portable_format) {
                retrofit = std::make_unique<RetrofitHierarchy>(path, weights.width, description);
            } else {
                learned = std::make_unique<LearnedHierarchy>(path, weights.width, description);
                // An optional embedding model that ranks lines for the exact window.
                if (const auto found = description.find("selector");
                        found != description.end() && found->is_string() && !found->get<std::string>().empty()) {
                    selector = std::make_unique<Selector>(fs::u8path(found->get<std::string>()), options.gpu);
                    selector->instruction = description.value("selector_instruction", selector->instruction);
                    selector->resident = description.value("selector_resident", false);
                }
                // Otherwise the main model's own word vectors rank the lines.
                if (!selector && description.value("word_vectors", true)) {
                    word_vectors = std::make_unique<WordVectors>(weights.path, llama_model_get_vocab(model.get()));
                }
                // Rewrites of the lines, ranked with them.
                if (const auto found = description.find("line_rewrites");
                        found != description.end() && found->is_string() && !found->get<std::string>().empty()) {
                    LineRanker * inner = selector ? static_cast<LineRanker *>(selector.get()) : word_vectors.get();
                    require(inner != nullptr, "line_rewrites needs a selector or word vectors");
                    rewrites = std::make_unique<AliasRanker>(*inner, fs::u8path(found->get<std::string>()));
                }
            }
        }
    }

    bool portable_mode() const { return manifest.at("format") == portable_format; }
    bool supports_header_first() const {
        return portable_mode() && learned && learned->has_learned_converter();
    }

    // Offline studies compare exact budgets on one loaded model; -1 uses the manifest's.
    int exact_override = -1;
    std::unique_ptr<Selector> selector;
    std::unique_ptr<WordVectors> word_vectors;
    std::unique_ptr<AliasRanker> rewrites;
    // Offline studies turn the word-vector ranking off, or set the ranked
    // share of the budget (-1: the ranker's own), to compare.
    bool word_ranking = true;
    double ranker_share = -1;
    // A chat about one document reads only each turn's new tokens.
    PromptCache prompt_cache;
    bool prompt_caching = true;

    json generate(const std::vector<llama_token> & prompt, int budget, int threads,
                  llama_sampler * sampler = nullptr, const TextBoundary & boundary = {},
                  const TokenObserver & observe = {}, ResponseStarts starts = {},
                  SamplingParams sampling = {}, RenderedUserSpan rendered = {},
                  bool header_first = false, int inkling_header_begin = -1) {
        if (learned) {
            const int exact = exact_override >= 0 ? exact_override : learned->exact_tokens;
            // A prompt that fits the exact budget is read in full, as the
            // original model would. Compression only applies beyond it.
            if (exact > 0 && static_cast<int>(prompt.size()) <= exact) {
                auto result = full_context(model.get(), prompt, budget, threads, sampler, boundary, observe,
                                           std::move(starts), {}, prompt_caching ? &prompt_cache : nullptr,
                                           lookup_tokens);
                result["exact_tokens"] = exact;
                return result;
            }
            return hiergen(*learned, weights, model.get(), prompt, budget, threads, sampler, boundary,
                           observe, std::move(starts), nullptr, sampling, exact,
                           rewrites ? static_cast<LineRanker *>(rewrites.get())
                           : selector ? static_cast<LineRanker *>(selector.get())
                                      : word_ranking ? word_vectors.get() : nullptr,
                           ranker_share, learned->search_steps, rendered, header_first, inkling_header_begin);
        }
        if (retrofit) {
            return generate_retrofit(*retrofit, weights, model.get(), prompt, budget, threads, sampler,
                                     boundary, observe, std::move(starts));
        }
        if (manifest.at("format") != format) {
            return generate_hierarchy(prompt, budget, threads, sampler, boundary, observe, std::move(starts));
        }
        const int count = std::min(budget, manifest.at("verification").at("draft_tokens").get<int>());
        std::vector<llama_token> draft;
        try {
            draft = generate_hierarchy(prompt, count, threads, nullptr, boundary, {}, starts)
                        .at("tokens").get<std::vector<llama_token>>();
        } catch (const std::runtime_error & error) {
            // The hierarchy is optional for a validated answer.
            std::cerr << "PHOTON draft unavailable: " << error.what() << '\n';
        }
        auto result = full_context(model.get(), prompt, budget, threads, sampler, boundary, observe,
                                   std::move(starts), draft);
        result["mode"] = "verified";
        return result;
    }

    json generate_hierarchy(const std::vector<llama_token> & prompt, int budget, int threads,
                            llama_sampler * sampler = nullptr, const TextBoundary & boundary = {},
                            const TokenObserver & observe = {}, ResponseStarts starts = {}) {
        require(!learned && !retrofit, "trained PHOTON manifest uses HierGen; use configured mode");
        return recgen(weights, model.get(), prompt, manifest.at("chunk_size").get<int>(),
                      manifest.at("exact_history").get<int>(), manifest.value("recall_tokens", 0),
                      budget, threads, sampler, boundary, observe, std::move(starts));
    }

    llama_model * get() const { return model.get(); }

    json retrofit_study(const std::vector<llama_token> & prompt, llama_token target, int threads,
                        bool study_retention = false) {
        require(bool(retrofit), "study requires a retrofit manifest");
        const auto * vocab = llama_model_get_vocab(model.get());
        json scores;
        generate_retrofit(*retrofit, weights, model.get(), prompt, 1, threads,
                          nullptr, {}, {}, {}, &scores, target, nullptr, false, nullptr, study_retention);
        Session flat(model.get(), prompt.size(), threads, false);
        flat.append(prompt.data(), prompt.size());
        scores["flat"] = retrofit_token_score(flat.logits(llama_vocab_n_tokens(vocab)), target);
        for (auto & score : scores) {
            const auto token = score.at("argmax").get<llama_token>();
            score["argmax_text"] = detokenize(vocab, {token}, true);
        }
        return {{"tokens", prompt.size()}, {"target", target}, {"scores", scores},
                {"target_text", detokenize(vocab, {target}, true)}};
    }

    json probe_state_footprint(const std::vector<llama_token> & prompt, int budget, int threads, bool reference) {
        if (reference) {
            Session flat(model.get(), prompt.size() + budget, threads, false);
            const auto started = std::chrono::steady_clock::now();
            flat.append(prompt.data(), prompt.size());
            flat.synchronize();
            const auto prefilled = std::chrono::steady_clock::now();
            return {{"mode", "original_gguf"}, {"prompt_tokens", prompt.size()},
                    {"prefill_seconds", std::chrono::duration<double>(prefilled - started).count()},
                    {"sessions", {{"flat", flat.state_footprint()}}}, {"retained_latent_bytes", 0}};
        }
        require(bool(retrofit), "state footprint requires a retrofit manifest");
        json study;
        generate_retrofit(*retrofit, weights, model.get(), prompt, budget, threads,
                          nullptr, {}, {}, {}, nullptr, LLAMA_TOKEN_NULL, &study);
        return study;
    }

    json probe_first_transition(const std::vector<llama_token> & tokens, int split, int threads) {
        require(bool(retrofit) && tokens.size() == static_cast<size_t>(retrofit->levels.front().chunk) &&
                    split > 0 && split < tokens.size(),
                "first transition requires exactly one chunk and a split inside it");
        const auto * vocab = llama_model_get_vocab(model.get());
        const int vocabulary = llama_vocab_n_tokens(vocab);
        require(std::all_of(tokens.begin(), tokens.end(), [&](llama_token token) {
            return token >= 0 && token < vocabulary;
        }), "first transition input contains an invalid token");
        const std::vector<llama_token> prefix(tokens.begin(), tokens.begin() + split);
        const std::vector<llama_token> forced(tokens.begin() + split, tokens.end());
        require(std::none_of(forced.begin(), forced.end(), [&](llama_token token) {
            return llama_vocab_is_eog(vocab, token);
        }), "forced continuation must not contain end-of-generation tokens");
        json transition;
        auto generated = generate_retrofit(*retrofit, weights, model.get(), prefix, forced.size() + 1, threads,
                                           nullptr, {}, {}, {forced}, nullptr, LLAMA_TOKEN_NULL, nullptr, false,
                                           &transition);
        const auto emitted = generated.at("tokens").get<std::vector<llama_token>>();
        require(!transition.is_null() && emitted.size() == forced.size() + 1 &&
                    std::equal(forced.begin(), forced.end(), emitted.begin()),
                "first transition did not consume the forced continuation");
        auto prefilled = first_retrofit_logits(tokens, threads);
        Session reference(model.get(), tokens.size(), threads, false);
        reference.append(tokens.data(), tokens.size());
        const auto logits = reference.logits(vocabulary);
        const auto target = static_cast<llama_token>(std::max_element(logits.begin(), logits.end()) - logits.begin());
        const auto learned = prefilled.at("local_prefix").get<RetrofitHierarchy::Rows>();
        Session local(model.get(), learned.size() + 8, threads, false);
        json boundary_context = json::object();
        for (const int retained : {1, 4, 8}) {
            if (tokens.size() < static_cast<size_t>(retained)) {
                continue;
            }
            RetrofitHierarchy::Rows suffix;
            for (auto token = tokens.end() - retained; token != tokens.end(); ++token) {
                suffix.push_back(weights.normalized_embedding(*token));
            }
            auto conditioned = learned;
            conditioned.insert(conditioned.end(), suffix.begin(), suffix.end());
            local.reset();
            local.append_latents(conditioned);
            auto with_condition = local.logits(vocabulary);
            local.reset();
            local.append_latents(suffix);
            boundary_context[std::to_string(retained)] = {
                {"condition_and_suffix", with_condition}, {"suffix_only", local.logits(vocabulary)}};
        }
        return {{"tokens", tokens}, {"split", split}, {"incremental", std::move(transition)},
                {"prefilled", {{"logits", prefilled.at("logits")},
                               {"preceding_parent", prefilled.at("preceding_parent")}}},
                {"reference_logits", logits}, {"reference_argmax", target},
                {"boundary_context", std::move(boundary_context)},
                {"parent_variants", retrofit_study(tokens, target, threads)}};
    }

    json probe_pair_choice(const std::vector<llama_token> & tokens, const std::array<llama_token, 2> & choices,
                          int threads, bool reference) {
        const int vocabulary = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
        const auto valid = [vocabulary](llama_token token) { return token >= 0 && token < vocabulary; };
        require(!tokens.empty() && std::all_of(tokens.begin(), tokens.end(), valid) &&
                    choices[0] != choices[1] && std::all_of(choices.begin(), choices.end(), valid),
                "invalid paired choice tokens");
        std::vector<float> logits;
        if (reference) {
            Session flat(model.get(), tokens.size(), threads, false);
            flat.append(tokens.data(), tokens.size());
            logits = flat.logits(vocabulary);
        } else {
            require(bool(retrofit), "paired choice requires a retrofit manifest");
            json diagnostic;
            generate_retrofit(*retrofit, weights, model.get(), tokens, 1, threads, nullptr, {}, {}, {},
                              &diagnostic);
            logits = diagnostic.at("logits").get<std::vector<float>>();
        }
        return {{"input_tokens", tokens.size()}, {"choices", choices},
                {"correct", retrofit_token_score(logits, choices[0])},
                {"alternative", retrofit_token_score(logits, choices[1])},
                {"correct_log_odds", double(logits[choices[0]]) - logits[choices[1]]}};
    }

    json probe_without_initial_prefix(const std::vector<llama_token> & prompt, int budget, int threads,
                                      llama_sampler * sampler, const TextBoundary & boundary,
                                      ResponseStarts starts) {
        require(bool(retrofit), "initial prefix ablation requires a retrofit");
        auto result = generate_retrofit(*retrofit, weights, model.get(), prompt, budget, threads, sampler,
                                        boundary, {}, std::move(starts), nullptr, LLAMA_TOKEN_NULL, nullptr, true);
        result["initial_prefix_ablated"] = true;
        return result;
    }

    json probe_local_start_logits(const std::vector<llama_token> & prompt, int threads) {
        require(bool(retrofit) && !prompt.empty(), "local start probe requires a retrofit and input");
        const auto & fine = retrofit->levels.front();
        require(prompt.size() < static_cast<size_t>(fine.chunk), "input already contains a complete chunk");
        const int vocabulary = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
        RetrofitHierarchy::Rows embeddings;
        for (const auto token : prompt) {
            embeddings.push_back(weights.normalized_embedding(token));
        }
        Session local(model.get(), fine.prefix + fine.chunk, threads, false);
        local.append(prompt.data(), prompt.size());
        json scores = {{"token_ids", local.logits(vocabulary)}};
        local.reset();
        local.append_latents(embeddings);
        scores["normalized_embeddings"] = local.logits(vocabulary);
        local.reset();
        local.position = fine.prefix;
        local.append_latents(embeddings);
        scores["position_offset"] = local.logits(vocabulary);
        const auto with_prefix = [&](RetrofitHierarchy::Rows slots) {
            local.reset();
            slots.insert(slots.end(), embeddings.begin(), embeddings.end());
            local.append_latents(slots);
            return local.logits(vocabulary);
        };
        scores["zero_prefix"] = with_prefix(RetrofitHierarchy::Rows(fine.prefix,
            RetrofitHierarchy::Row(weights.width, 0.0f)));
        scores["learned_prefix"] = with_prefix(fine.condition(fine.start));
        return {{"prompt_tokens", prompt.size()}, {"prefix_positions", fine.prefix}, {"scores", std::move(scores)}};
    }

    json probe_embedding_logits(const std::vector<llama_token> & prompt, int threads, bool layer_states) {
        require(!prompt.empty() && prompt.size() <= 512, "embedding probe expects 1 to 512 input tokens");
        const auto vocabulary = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
        json layer_outputs = json::object();
        const auto capture = [](ggml_tensor * tensor, bool ask, void * data) -> bool {
            const std::string_view name(ggml_get_name(tensor));
            const bool experts = name.substr(0, 13) == "ffn_moe_topk-" && tensor->type == GGML_TYPE_I32;
            const bool hidden = (name.substr(0, 6) == "l_out-" || name == "result_norm" ||
                                 name.substr(0, 8) == "ffn_inp-" || name.substr(0, 8) == "ffn_out-") &&
                                tensor->type == GGML_TYPE_F32;
            const bool selected = (experts || hidden) && tensor->ne[2] == 1 && tensor->ne[3] == 1 &&
                                  tensor->nb[0] == ggml_type_size(tensor->type);
            if (ask) {
                return selected;
            }
            if (selected && experts) {
                std::vector<int32_t> row(tensor->ne[0]);
                ggml_backend_tensor_get(tensor, row.data(), (tensor->ne[1] - 1) * tensor->nb[1],
                                        row.size() * sizeof(int32_t));
                (*static_cast<json *>(data))[std::string(name)].push_back(std::move(row));
            } else if (selected) {
                std::vector<float> row(tensor->ne[0]);
                ggml_backend_tensor_get(tensor, row.data(), (tensor->ne[1] - 1) * tensor->nb[1],
                                        row.size() * sizeof(float));
                (*static_cast<json *>(data))[std::string(name)].push_back(std::move(row));
            }
            return true;
        };
        Session tokens(model.get(), prompt.size(), threads, false, 0, 0, false,
                       layer_states ? +capture : nullptr, &layer_outputs);
        tokens.append(prompt.data(), prompt.size());
        RetrofitHierarchy::Rows embeddings;
        embeddings.reserve(prompt.size());
        for (const auto token : prompt) {
            embeddings.push_back(weights.normalized_embedding(token));
        }
        Session latents(model.get(), prompt.size(), threads, false);
        latents.append_latents(embeddings);
        json result = {{"input_ids", prompt}, {"token_logits", tokens.logits(vocabulary)},
                       {"embedding_logits", latents.logits(vocabulary)}};
        if (layer_states) {
            result["layer_outputs"] = std::move(layer_outputs);
        }
        return result;
    }

    json first_retrofit_logits(const std::vector<llama_token> & prompt, int threads) {
        require(bool(retrofit), "first-logit probe requires a retrofit manifest");
        json diagnostic;
        auto result = generate_retrofit(*retrofit, weights, model.get(), prompt, 1, threads,
                                        nullptr, {}, {}, {}, &diagnostic);
        result.update(diagnostic);
        result["input_ids"] = prompt;
        return result;
    }

private:
    Model load_checked(const GpuOptions & options) {
        require(weights.identity == manifest.at("source"), "source GGUF metadata changed");
        Model loaded = load_model(weights.path, options);
        const bool projected = manifest.contains("compatibility") &&
            manifest.at("compatibility").value("hidden_interface", "direct") == "backend-result";
        require(llama_model_n_embd_inp(loaded.get()) == weights.width &&
                    (llama_model_n_embd_out(loaded.get()) == weights.width || projected),
                "runtime embedding width differs from GGUF");
        return loaded;
    }

    json manifest;
    Weights weights;
    Model model;
    std::unique_ptr<LearnedHierarchy> learned;
    std::unique_ptr<RetrofitHierarchy> retrofit;
};

static void write_json(const json & value) {
    std::cout << value.dump(-1, ' ', false, json::error_handler_t::replace) << std::endl;
}

static void list_devices() {
    json devices = json::array();
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        const auto device = ggml_backend_dev_get(i);
        ggml_backend_dev_props props{};
        ggml_backend_dev_get_props(device, &props);
        const char * type = "meta";
        switch (ggml_backend_dev_type(device)) {
            case GGML_BACKEND_DEVICE_TYPE_CPU:   type = "cpu";   break;
            case GGML_BACKEND_DEVICE_TYPE_GPU:   type = "gpu";   break;
            case GGML_BACKEND_DEVICE_TYPE_IGPU:  type = "igpu";  break;
            case GGML_BACKEND_DEVICE_TYPE_ACCEL: type = "accel"; break;
            case GGML_BACKEND_DEVICE_TYPE_META:  break;
        }
        devices.push_back({{"index", i},
                           {"name", ggml_backend_dev_name(device)},
                           {"description", ggml_backend_dev_description(device)},
                           {"type", type},
                           {"memory_free", props.memory_free},
                           {"memory_total", props.memory_total}});
    }
    write_json({{"devices", devices},
                {"cuda", !cuda_devices().empty()},
                {"gpu_offload", llama_supports_gpu_offload()}});
}

static void check_portable(const char * path) {
    Weights weights(fs::u8path(path), true);
    const auto model = load_model(weights.path);
    require(llama_model_has_decoder(model.get()) && !llama_model_has_encoder(model.get()) &&
                !llama_model_is_diffusion(model.get()),
            "PHOTON HierGen requires an autoregressive text decoder");
    require(llama_model_n_embd_inp(model.get()) == weights.width,
            "base model needs a model-specific input projection");
    require(llama_model_n_ctx_train(model.get()) >= 8, "insufficient base context");
    const auto * vocab = llama_model_get_vocab(model.get());
    const int vocab_size = llama_vocab_n_tokens(vocab);
    require(vocab_size > 0, "base model has no text vocabulary");
    const auto tokens = tokenize(model.get(), "A short test: alpha 123. 次の手順", 128);
    const int sampled = std::min<int>(tokens.size(), 8);
    Session by_id(model.get(), sampled, 2, true);
    Session by_vector(model.get(), sampled, 2, true);
    double max_error = 0;
    double squared_error = 0;
    double squared_logits = 0;
    for (int i = 0; i < sampled; ++i) {
        by_id.step(tokens[i]);
        by_vector.step(weights.normalized_embedding(tokens[i]));
        const auto expected = by_id.logits(vocab_size);
        const auto actual = by_vector.logits(vocab_size);
        const auto hidden = by_vector.hidden();
        require(std::all_of(hidden.begin(),hidden.end(),[](float x) { return std::isfinite(x); }),
                "non-finite hidden state in embedding input mode");
        for (int j = 0; j < vocab_size; ++j) {
            require(std::isfinite(expected[j]) && std::isfinite(actual[j]),
                    "non-finite logits during embedding input check");
            const double error = static_cast<double>(expected[j]) - actual[j];
            max_error = std::max(max_error, std::abs(error));
            squared_error += error * error;
            squared_logits += static_cast<double>(expected[j]) * expected[j];
        }
    }
    const double relative_error = std::sqrt(squared_error / std::max(1.0e-30,squared_logits));
    const bool matches_tokens = max_error <= 0.05 && relative_error <= 0.005;
    if (!matches_tokens) {
        require(weights.token_conditioned,
                "direct embeddings do not reproduce token input; model-specific preprocessor required");
        // Per-layer tables use token identity for text. The backend supplies
        // its own neutral identity for continuous latents. Validate that
        // the latent input affects the logits after returning to text.
        require(tokens.size() >= 2, "insufficient tokens for latent input check");
        by_id.reset();
        by_vector.reset();
        auto latent = weights.normalized_embedding(tokens.front());
        by_id.step(latent);
        for (auto & value : latent) value = -value;
        by_vector.step(latent);
        by_id.step(tokens[1]);
        by_vector.step(tokens[1]);
        const auto first = by_id.logits(vocab_size);
        const auto second = by_vector.logits(vocab_size);
        double effect = 0;
        for (int i = 0; i < vocab_size; ++i) {
            require(std::isfinite(first[i]) && std::isfinite(second[i]), "non-finite mixed latent/text logits");
            effect = std::max(effect, std::abs(double(first[i]) - second[i]));
        }
        require(effect > 1e-4, "backend ignores the continuous latent input");
    }
    write_json({{"source",weights.identity}, {"sampled_tokens",sampled},
                {"logits_max_abs_error",max_error},{"logits_relative_l2",relative_error},
                {"embedding_interface",matches_tokens ? "direct" : "token-conditioned"},
                {"hidden_interface",llama_model_n_embd_out(model.get()) == weights.width
                    ? "direct" : "backend-result"},
                {"context",llama_model_n_ctx_train(model.get())}});
}

static void calibrate_portable(const char * path, int threads, const GpuOptions & options) {
    Weights weights(fs::u8path(path), true);
    const auto model = load_model(weights.path, options);
    std::string line;
    while (std::getline(std::cin, line)) {
        try {
            const auto request = json::parse(line);
            const auto description = request.at("hierarchy");
            const LearnedHierarchy hierarchy(fs::u8path(description.at("weights").get<std::string>()),
                                             weights.width, description);
            const auto & rows = request.at("examples");
            double loss = 0;
            size_t count = 0;
            for (const auto & row : rows) {
                auto ids = row.at("ids").get<std::vector<llama_token>>();
                const auto offset = row.at("prompt_tokens").get<size_t>();
                require(offset >= static_cast<size_t>(hierarchy.chunk) && offset < ids.size(),
                        "calibration row must contain compressed prompt and a response");
                std::vector<llama_token> response(ids.begin() + offset, ids.end());
                ids.resize(offset);
                loss += hiergen(hierarchy, weights, model.get(), ids, response.size(), threads,
                                nullptr, {}, {}, {}, &response).at("teacher_nll").get<double>();
                count += response.size();
            }
            require(count > 0 && std::isfinite(loss), "invalid native calibration result");
            write_json({{"tokens", count}, {"nll", loss / count}});
        } catch (const std::exception & error) {
            write_json({{"error", error.what()}});
        }
    }
}

static void tokenize_portable(const char * path) {
    auto params = llama_model_default_params();
    params.n_gpu_layers = 0;
    params.vocab_only = true;
    Model model(llama_model_load_from_file(path,params),llama_model_free);
    require(bool(model), "llama.cpp could not load the source vocabulary");
    std::string line;
    while (std::getline(std::cin,line)) {
        const auto item = json::parse(line);
        const auto prompt = item.at("prompt").get<std::string>();
        const auto response = item.at("response").get<std::string>();
        // Vocab-only loads do not initialize a decoder's context metadata.
        constexpr int bound = 1048576;
        const auto first = tokenize(model.get(),prompt,bound);
        const auto joined = tokenize(model.get(),prompt+response,bound);
        require(first.size() < joined.size() && std::equal(first.begin(),first.end(),joined.begin()),
                "response must begin on a token boundary and contain at least one token");
        write_json({{"ids",joined},{"prompt_tokens",first.size()}});
    }
}

static void run(json config, int budget, int threads, const GpuOptions & options) {
    Runtime runtime(std::move(config), options);
    const std::string text{std::istreambuf_iterator<char>(std::cin), {}};
    const auto prompt = tokenize(runtime.get(), text, llama_model_n_ctx_train(runtime.get()) - budget);

    write_json(runtime.generate(prompt, budget, threads));
}

// Keep the short suffix that the tokenizer's punctuation cleanup can still
// rewrite. Raw byte frames let the gateway assemble split UTF-8 characters.
class TokenStream {
public:
    bool emit(const std::string & text, bool final = false) {
        if (cancelled) {
            return false;
        }
        constexpr size_t suffix = 4;
        const size_t end = final ? text.size() : text.size() > suffix ? text.size() - suffix : 0;
        require(text.compare(0, committed.size(), committed) == 0, "unstable decoded token prefix");
        if (end <= committed.size()) {
            return true;
        }
        const std::vector<uint8_t> bytes(text.begin() + committed.size(), text.begin() + end);
        committed.assign(text, 0, end);
        write_json({{"piece", bytes}});
        std::string command;
        require(bool(std::getline(std::cin, command)) && (command == "continue" || command == "stop"),
                "invalid stream acknowledgement");
        cancelled = command == "stop";
        return !cancelled;
    }

private:
    std::string committed;
    bool cancelled = false;
};

static void worker(json config, int context, int threads, GpuOptions options, bool offline_probe = false) {
    // On an RTX 4070 with Qwen3.8 27B, 512-token batches read prompts
    // 4-9% faster with Vulkan and 2-3% with CUDA than 256, in the same
    // memory. A batch of guessed tokens costs little more than one
    // token on a GPU: copied text such as rewrites and code came 1.4-1.9
    // times faster, other replies at the same speed. On a CPU, each
    // guess costs nearly a token. The environment variables are for
    // measurements.
    if (options.gpu) {
        prompt_batch = 512;
        lookup_tokens = 4;
    }
    if (const char * kv = std::getenv("SHINO_KV_TYPE")) {
        const std::string types(kv);
        const auto slash = types.find('/');
        kv_type_k = kv_cache_type(types.substr(0, slash));
        kv_type_v = slash == std::string::npos ? kv_type_k : kv_cache_type(types.substr(slash + 1));
    }
    if (const char * batch = std::getenv("SHINO_PROMPT_BATCH")) {
        prompt_batch = argument(batch, 1, 8192);
    }
    if (const char * lookup = std::getenv("SHINO_LOOKUP")) {
        lookup_tokens = argument(lookup, 0, 32);
    }
    if (const char * match = std::getenv("SHINO_LOOKUP_MIN")) {
        lookup_match = argument(match, 1, 99);
    }
    if (offline_probe && options.gpu) {
        if (const char * layers = std::getenv("SHINO_PHOTON_PROBE_GPU_LAYERS")) {
            options.gpu_layers = argument(layers, 1, 256);
        }
    }
    Runtime runtime(std::move(config), options);
    const auto * vocab = llama_model_get_vocab(runtime.get());
    const bool portable = runtime.portable_mode();
    const auto control_token = [vocab,portable](std::string_view marker) {
        llama_token token = LLAMA_TOKEN_NULL;
        const auto count = llama_tokenize(vocab,marker.data(),marker.size(),&token,1,false,true);
        if (portable && count != 1) return LLAMA_TOKEN_NULL;
        require(count == 1,
                "missing Inkling control token");
        return token;
    };
    const TextBoundary text_boundary{
        control_token("<|end_message|>"), control_token("<|content_thinking|>"), control_token("<|content_text|>"),
    };
    const int context_limit = std::min(context, llama_model_n_ctx_train(runtime.get()));
    write_json({{"ready", true}, {"device", options.gpu ? (any_gpu ? "gpu" : "cuda") : "cpu"},
                {"framed_tools", !portable}, {"header_first", runtime.supports_header_first()}});
    std::string line;
    while (std::getline(std::cin, line)) {
        int budget;
        bool stream, framed, stop_at_text_end, reference, omit_initial_prefix, header_first;
        int inkling_header_begin = -1;
        std::vector<llama_token> prompt;
        RenderedUserSpan rendered;
        ResponseStarts starts;
        float temperature, top_p;
        uint32_t seed;
        try {
            const auto request = json::parse(line);
            if (offline_probe && request.contains("study_pair_choices")) {
                const auto tokens = request.at("input_ids").get<std::vector<llama_token>>();
                const auto choices = request.at("study_pair_choices").get<std::vector<llama_token>>();
                require(tokens.size() < context_limit && choices.size() == 2,
                        "paired choice exceeds context or does not have two options");
                write_json(runtime.probe_pair_choice(tokens, {choices[0], choices[1]}, threads,
                    request.value("reference", false)));
                continue;
            }
            if (offline_probe && request.contains("first_transition_split")) {
                write_json(runtime.probe_first_transition(request.at("input_ids").get<std::vector<llama_token>>(),
                    request.at("first_transition_split").get<int>(), threads));
                continue;
            }
            if (offline_probe && request.contains("study_target_token")) {
                const auto tokens = request.at("input_ids").get<std::vector<llama_token>>();
                const auto target = request.at("study_target_token").get<llama_token>();
                const int vocabulary = llama_vocab_n_tokens(vocab);
                require(!tokens.empty() && tokens.size() < context_limit && target >= 0 && target < vocabulary &&
                            std::all_of(tokens.begin(), tokens.end(), [vocabulary](llama_token token) {
                                return token >= 0 && token < vocabulary;
                            }), "invalid tokenized study request");
                write_json(runtime.retrofit_study(tokens, target, threads,
                                                  request.value("study_retention", false)));
                continue;
            }
            if (offline_probe && request.contains("teacher_positions")) {
                const auto positions = request.at("teacher_positions").get<std::vector<int>>();
                const auto tokens = request.at("input_ids").get<std::vector<llama_token>>();
                const int vocabulary = llama_vocab_n_tokens(vocab);
                require(!positions.empty() && positions.size() <= 64 && positions.front() > 0 &&
                            std::adjacent_find(positions.begin(), positions.end(), std::greater_equal<int>()) ==
                                positions.end() &&
                            positions.back() < tokens.size() && tokens.size() <= context_limit &&
                            std::all_of(tokens.begin(), tokens.end(), [vocabulary](llama_token token) {
                                return token >= 0 && token < vocabulary;
                            }), "invalid native teacher request");
                std::vector<float> normalized;
                const auto capture = [](ggml_tensor * tensor, bool ask, void * data) -> bool {
                    if (std::string_view(ggml_get_name(tensor)) != "result_norm") {
                        return false;
                    }
                    if (!ask) {
                        require(tensor->type == GGML_TYPE_F32 && ggml_is_contiguous(tensor),
                                "unexpected native teacher state storage");
                        auto & values = *static_cast<std::vector<float> *>(data);
                        values.resize(ggml_nelements(tensor));
                        ggml_backend_tensor_get(tensor, values.data(), 0, values.size() * sizeof(float));
                    }
                    return true;
                };
                Session session(runtime.get(), tokens.size() - 1, threads, false, 0, 0, false, +capture, &normalized);
                write_json({{"rows", session.teacher_rows(
                    {tokens.begin(), tokens.end() - 1}, positions, vocabulary, normalized)}});
                continue;
            }
            const auto & limit = request.at("budget");
            require(limit.is_number_integer() && limit >= 1 && limit <= INT32_MAX,
                    "invalid generation budget");
            const int requested = limit.get<int>();
            stream = request.value("stream", false);
            reference = offline_probe && request.value("reference", false);
            runtime.exact_override = offline_probe ? request.value("exact_tokens", -1) : -1;
            runtime.prompt_caching = !offline_probe || request.value("prompt_cache", true);
            runtime.word_ranking = !offline_probe || request.value("word_vectors", true);
            runtime.ranker_share = offline_probe ? request.value("ranker_share", -1.0) : -1.0;
            require(runtime.ranker_share == -1.0 || (runtime.ranker_share >= 0 && runtime.ranker_share <= 1),
                    "ranker_share must be between 0 and 1");
            require(runtime.exact_override == -1 || runtime.exact_override == 0 ||
                        (runtime.exact_override >= 256 && runtime.exact_override <= 1 << 20),
                    "invalid exact token budget");
            omit_initial_prefix = offline_probe && request.value("omit_initial_prefix", false);
            require(!omit_initial_prefix || (!reference && !stream), "initial prefix ablation is offline only");
            header_first = request.value("header_first", false);
            require(!header_first || runtime.supports_header_first(),
                    "header-first requires a portable bundle with a learned converter");
            framed = request.value("framed", false);
            stop_at_text_end = request.value("stop_at_text_end", !framed);
            temperature = request.at("temperature").get<float>();
            top_p = request.at("top_p").get<float>();
            seed = request.at("seed").get<uint32_t>();
            require(temperature >= 0 && temperature <= 2 &&
                        top_p > 0 && top_p <= 1, "invalid generation settings");
            std::string text;
            if (portable && request.contains("messages")) {
                const auto messages = request.at("messages");
                require(messages.is_array() && !messages.empty() && messages.size() <= 512,
                        "invalid chat message count");
                std::vector<std::string> roles, bodies;
                for (const auto & message : messages) {
                    const auto role = message.at("role").get<std::string>();
                    require(role == "system" || role == "user" || role == "assistant", "invalid chat role");
                    roles.push_back(role);
                    bodies.push_back(message.at("content").get<std::string>());
                }
                std::vector<llama_chat_message> chat;
                for (size_t i=0;i<roles.size();++i) chat.push_back({roles[i].c_str(),bodies[i].c_str()});
                const auto * pattern = llama_model_chat_template(runtime.get(),nullptr);
                if (pattern) {
                    const int n = llama_chat_apply_template(pattern,chat.data(),chat.size(),true,nullptr,0);
                    require(n > 0 && n <= 4 * 1024 * 1024, "unsupported native chat template");
                    text.resize(n);
                    require(llama_chat_apply_template(pattern,chat.data(),chat.size(),true,text.data(),n)==n,
                            "could not render native chat template");
                } else {
                    for (size_t i=0;i<roles.size();++i) text += roles[i]+": "+bodies[i]+"\n";
                    text += "assistant: ";
                }
            } else {
                text = request.at("prompt").get<std::string>();
            }
            prompt = tokenize(runtime.get(), text, context_limit - 1);
            if (portable && request.contains("rendered_user_bytes"))
                rendered = rendered_user_span(runtime.get(), text, prompt, request["rendered_user_bytes"]);
            if (header_first && request.contains("header_user_bytes")) {
                const auto bounds = rendered_user_span(runtime.get(), text, prompt, request["header_user_bytes"]);
                const auto user = control_token("<|message_user|>");
                const auto content = control_token("<|content_text|>");
                if (user != LLAMA_TOKEN_NULL && content != LLAMA_TOKEN_NULL &&
                    bounds.begin >= 2 && prompt[bounds.begin - 2] == user && prompt[bounds.begin - 1] == content) {
                    inkling_header_begin = bounds.begin - 2;
                }
            }
            budget = std::min(requested, context_limit - static_cast<int>(prompt.size()));
            if (offline_probe && request.value("state_footprint", false)) {
                require(!stream, "state footprint is an offline diagnostic");
                write_json(runtime.probe_state_footprint(prompt, budget, threads, reference));
                continue;
            }
            if (offline_probe && request.value("embedding_logits", false)) {
                require(!stream, "embedding parity is an offline diagnostic");
                write_json(runtime.probe_embedding_logits(prompt, threads, request.value("layer_states", false)));
                continue;
            }
            if (offline_probe && request.value("local_start_logits", false)) {
                require(!stream, "local start parity is an offline diagnostic");
                write_json(runtime.probe_local_start_logits(prompt, threads));
                continue;
            }
            if (offline_probe && request.contains("study_continuation")) {
                const auto joined = tokenize(runtime.get(), request.at("prompt").get<std::string>() +
                    request.at("study_continuation").get<std::string>(), context_limit);
                const auto offset = request.value("study_offset", 0);
                require(!stream && offset >= 0 && joined.size() > prompt.size() + static_cast<size_t>(offset) &&
                            std::equal(prompt.begin(), prompt.end(), joined.begin()),
                        "invalid or retokenized study continuation");
                const auto target_index = prompt.size() + offset;
                prompt.assign(joined.begin(), joined.begin() + target_index);
                write_json(runtime.retrofit_study(prompt, joined[target_index], threads,
                                                  request.value("study_retention", false)));
                continue;
            }
            for (const auto & start : request.value("response_starts", std::vector<std::string>{})) {
                const int count = -llama_tokenize(vocab, start.data(), start.size(), nullptr, 0, false, true);
                require(count > 0, "invalid Inkling response prefix");
                std::vector<llama_token> ids(count);
                require(llama_tokenize(vocab, start.data(), start.size(), ids.data(), count, false, true) == count,
                        "could not tokenize the Inkling response prefix");
                starts.push_back(std::move(ids));
            }
        } catch (const std::exception &) {
            write_json({{"error", "Invalid generation settings or model context exceeded"}});
            continue;
        }
        std::unique_ptr<llama_sampler, decltype(&llama_sampler_free)> sampler(nullptr, llama_sampler_free);
        if (temperature > 0) {
            sampler.reset(llama_sampler_chain_init(llama_sampler_chain_default_params()));
            llama_sampler_chain_add(sampler.get(), llama_sampler_init_temp(temperature));
            llama_sampler_chain_add(sampler.get(), llama_sampler_init_top_p(top_p, 1));
            llama_sampler_chain_add(sampler.get(), llama_sampler_init_dist(seed));
        }
        TokenStream output;
        TokenObserver observe;
        if (stream) {
            write_json({{"accepted", true}});
            observe = [&](const std::vector<llama_token> & tokens) {
                return output.emit(detokenize(vocab, tokens, framed));
            };
        }
        try {
            const TextBoundary boundary = stop_at_text_end ? text_boundary : TextBoundary{};
            auto result = omit_initial_prefix
                ? runtime.probe_without_initial_prefix(prompt, budget, threads, sampler.get(), boundary, std::move(starts))
                : reference
                    ? full_context(runtime.get(), prompt, budget, threads, sampler.get(), boundary, observe, std::move(starts))
                    : runtime.generate(prompt, budget, threads, sampler.get(), boundary, observe, std::move(starts),
                                       SamplingParams{temperature, top_p, seed}, rendered, header_first, inkling_header_begin);
            if (framed) {
                result["text"] = detokenize(vocab, result.at("tokens").get<std::vector<llama_token>>(), true);
            }
            if (stream) {
                output.emit(result.at("text").get<std::string>(), true);
            }
            write_json(result);
        } catch (const std::exception & error) {
            std::cerr << "Inkling generation failed: " << error.what() << '\n';
            write_json({{"error", "Inkling generation failed"}, {"status", 502}});
        }
    }
}

// "cuda" and "gpu" both offload to a GPU: "cuda" to a CUDA device only, "gpu"
// to a CUDA device first and else to another GPU (see load_model).
static bool gpu_device(const std::string & device) {
    require(device == "cpu" || device == "cuda" || device == "gpu", "device must be cpu, cuda or gpu");
    any_gpu = device == "gpu";
    return device != "cpu";
}

static llama_split_mode split_mode_argument(const char * value) {
    const std::string mode(value);
    if (mode == "none") return LLAMA_SPLIT_MODE_NONE;
    if (mode == "layer") return LLAMA_SPLIT_MODE_LAYER;
    throw std::runtime_error("invalid split mode (use none or layer)");
}

static std::vector<float> tensor_split_argument(const char * value) {
    std::vector<float> weights;
    const std::string text(value);
    size_t start = 0;
    while (start <= text.size()) {
        const size_t end = text.find(',', start);
        const std::string item = text.substr(start, end == std::string::npos ? std::string::npos : end - start);
        require(!item.empty(), "tensor split contains an empty weight");
        size_t consumed = 0;
        const float weight = std::stof(item, &consumed);
        require(consumed == item.size() && std::isfinite(weight) && weight >= 0,
                "invalid tensor split weight");
        weights.push_back(weight);
        if (end == std::string::npos) break;
        start = end + 1;
    }
    require(!weights.empty() && std::any_of(weights.begin(), weights.end(),
                [](float weight) { return weight > 0; }),
            "tensor split needs at least one positive weight");
    require(weights.size() <= llama_max_devices(), "too many tensor split weights");
    return weights;
}

static GpuOptions gpu_options(bool gpu, int argc, char ** argv, int first) {
    GpuOptions options;
    options.gpu = gpu;
    for (int i = first; i < argc; ++i) {
        const std::string name = argv[i];
        require(i + 1 < argc, "missing GPU option value");
        const char * value = argv[++i];
        if (name == "--gpu-layers") {
            options.gpu_layers = argument(value, -1, 1000);
        } else if (name == "--split-mode") {
            options.split_mode = split_mode_argument(value);
        } else if (name == "--main-gpu") {
            options.main_gpu = argument(value, 0, static_cast<int>(llama_max_devices()) - 1);
        } else if (name == "--tensor-split") {
            options.tensor_split = tensor_split_argument(value);
            options.tensor_split_set = true;
        } else {
            require(false, "unknown GPU option");
        }
    }
    require(gpu || (options.gpu_layers == -1 && options.split_mode == LLAMA_SPLIT_MODE_LAYER &&
                        options.main_gpu == 0 && !options.tensor_split_set),
            "GPU options require a GPU device");
    return options;
}

static int worker_main(int argc, char ** argv) {
#ifdef PHOTON_LOAD_BACKENDS
    // A llama.cpp built with loadable backends (GGML_BACKEND_DL, as in its
    // release archives) registers no device, not even the CPU, until they load.
    ggml_backend_load_all();
#endif
    try {
        if (argc == 3 && std::string(argv[1]) == "check-portable") {
            llama_backend_init();
            check_portable(argv[2]);
            llama_backend_free();
        } else if (argc == 3 && std::string(argv[1]) == "tokenize-portable") {
            llama_backend_init();
            tokenize_portable(argv[2]);
            llama_backend_free();
        } else if (argc == 2 && std::string(argv[1]) == "devices") {
            llama_backend_init();
            list_devices();
            llama_backend_free();
        } else if (argc >= 5 && std::string(argv[1]) == "calibrate-portable") {
            require(argc == 5, "invalid calibration arguments");
            const std::string device = argv[4];
            GpuOptions options;
            options.gpu = gpu_device(device);
            llama_backend_init();
            calibrate_portable(argv[2], argument(argv[3], 1, 256), options);
            llama_backend_free();
        } else if (argc >= 5 && std::string(argv[1]) == "run-internal") {
            const std::string device = argv[4];
            const GpuOptions options = gpu_options(gpu_device(device), argc, argv, 5);
            llama_backend_init();
            run(receive_bundle_config(), argument(argv[2], 1, 4096),
                argument(argv[3], 1, 256), options);
            llama_backend_free();
        } else if ((argc == 3 || argc == 4) && std::string(argv[1]) == "rank-words") {
            // Offline ranking studies: each stdin line {"query", "texts"} gets
            // {"scores"} from the model's word vectors, as _search ranks lines.
            llama_backend_init();
            auto params = llama_model_default_params();
            params.vocab_only = true;
            Model vocabulary(llama_model_load_from_file(argv[2], params), llama_model_free);
            require(bool(vocabulary), "could not load the model's vocabulary");
            WordVectors words(fs::u8path(argv[2]), llama_model_get_vocab(vocabulary.get()));
            std::unique_ptr<AliasRanker> rewritten;
            if (argc == 4) rewritten = std::make_unique<AliasRanker>(words, fs::u8path(argv[3]));
            LineRanker & ranker = rewritten ? static_cast<LineRanker &>(*rewritten) : words;
            for (std::string line; std::getline(std::cin, line);) {
                if (line.empty()) continue;
                const auto request = json::parse(line);
                const auto scores = ranker.scores(request.at("query").get<std::string>(),
                                                  request.at("texts").get<std::vector<std::string>>());
                std::cout << json{{"scores", scores}}.dump() << std::endl;
            }
            llama_backend_free();
        } else if (argc == 4 && std::string(argv[1]) == "extract-words") {
            // Offline inspection of the exact window: each stdin line
            // {"prompt", "request"} gets {"question", "kept_tokens", "kept"}:
            // the text that ranked the lines and the prompt's own tokens that
            // the window keeps, as HierGen's extract chooses them by words.
            llama_backend_init();
            auto params = llama_model_default_params();
            params.vocab_only = true;
            Model vocabulary(llama_model_load_from_file(argv[2], params), llama_model_free);
            require(bool(vocabulary), "could not load the model's vocabulary");
            const auto * vocab = llama_model_get_vocab(vocabulary.get());
            const int capacity = argument(argv[3], 16, 1 << 20);
            for (std::string line; std::getline(std::cin, line);) {
                if (line.empty()) continue;
                const auto request = json::parse(line);
                const auto text = request.at("prompt").get<std::string>();
                const int count = -llama_tokenize(vocab, text.data(), static_cast<int32_t>(text.size()), nullptr, 0, false, true);
                std::vector<llama_token> ids(count);
                require(llama_tokenize(vocab, text.data(), static_cast<int32_t>(text.size()), ids.data(), count, false, true) == count,
                        "could not tokenize the prompt");
                PromptRecall recall(vocab, ids, 32);
                const int requested = request.value("request", 32);
                const int start = recall.request_start(requested);
                const auto kept = recall.extract(1, start, capacity, recall.request_start(64));
                std::string kept_text;
                for (const auto token : kept) {
                    char buffer[256];
                    const int n = llama_token_to_piece(vocab, token, buffer, sizeof buffer, 0, false);
                    if (n > 0) kept_text.append(buffer, n);
                }
                std::cout << json{{"question", recall.last_question}, {"kept_tokens", kept.size()},
                                  {"prompt_tokens", ids.size()}, {"kept", kept_text}}.dump(-1, ' ', false,
                                  json::error_handler_t::replace) << std::endl;
            }
            llama_backend_free();
        } else if (argc >= 5 && std::string(argv[1]) == "serve-internal") {
            const std::string device = argv[4];
            const GpuOptions options = gpu_options(gpu_device(device), argc, argv, 5);
            llama_log_set([](ggml_log_level level, const char * message, void *) {
                if (level == GGML_LOG_LEVEL_WARN || level == GGML_LOG_LEVEL_ERROR) {
                    std::cerr << message;
                }
            }, nullptr);
            llama_backend_init();
            worker(receive_bundle_config(), argument(argv[2], 1, 1048576),
                   argument(argv[3], 1, 256), options);
            llama_backend_free();
        } else {
            std::cerr << "Use photon.py chat MODEL.photon to start inference.\n";
            return 2;
        }
    } catch (const std::exception & error) {
        std::cerr << "convert_unlock: " << error.what() << '\n';
        return 1;
    }
    return 0;
}

#ifdef _WIN32
#ifdef PHOTON_CUDA_BIN
extern "C" __declspec(dllimport) int __stdcall SetDllDirectoryW(const wchar_t * path);

// cuBLAS is delay-loaded (see CMakeLists.txt), so it can come from the CUDA
// toolkit this worker was built with when PATH does not name it, as with a
// toolkit unpacked without its installer.
static void use_cuda_toolkit() {
    for (const char * sub : {"/x64", ""}) {
        const auto dir = fs::u8path(std::string(PHOTON_CUDA_BIN) + sub).make_preferred();
        std::error_code error;
        if (fs::exists(dir / PHOTON_CUBLAS_DLL, error)) {
            SetDllDirectoryW(dir.wstring().c_str());
            return;
        }
    }
}
#endif

int wmain(int argc, wchar_t ** argv) {
#ifdef PHOTON_CUDA_BIN
    use_cuda_toolkit();
#endif
    std::vector<std::string> encoded;
    encoded.reserve(argc);
    for (int i = 0; i < argc; ++i) {
        encoded.push_back(fs::path(argv[i]).u8string());
    }
    std::vector<char *> args;
    args.reserve(argc);
    for (auto & value : encoded) {
        args.push_back(value.data());
    }
    return worker_main(argc, args.data());
}
#else
int main(int argc, char ** argv) {
    return worker_main(argc, argv);
}
#endif
