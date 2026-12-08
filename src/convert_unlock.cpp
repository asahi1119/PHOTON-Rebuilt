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
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <iterator>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include <regex>

using json = nlohmann::json;
namespace fs = std::filesystem;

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

static int argument(const char * value, int min, int max) {
    size_t consumed = 0;
    const int number = std::stoi(value, &consumed);
    require(value[consumed] == '\0' && number >= min && number <= max,
            "integer argument outside the supported range");
    return number;
}

// Read only the GGUF directory. Each embedding row is read on demand from the
// same file that supplies the original quantized MoE and attention tensors.
class Weights {
public:
    explicit Weights(const fs::path & path, bool portable = false)
        : path(fs::canonical(path)), file(this->path, std::ios::binary) {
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


    std::vector<float> embedding(llama_token token) {
        require(token >= 0 && token < rows, "token outside the GGUF embedding table");
        file.seekg(offset + row_bytes * token);
        std::vector<char> encoded(row_bytes);
        require(bool(file.read(encoded.data(), encoded.size())), "could not read token embedding");
        std::vector<float> result(width);
        if (embedding_type == GGML_TYPE_F32) {
            std::memcpy(result.data(), encoded.data(), row_bytes);
        } else {
            const auto convert = ggml_get_type_traits(embedding_type)->to_float;
            require(convert != nullptr, "unsupported token embedding quantization");
            convert(encoded.data(), result.data(), width);
        }
        return result;
    }

    std::vector<float> normalized_embedding(llama_token token) {
        if (!inkling_input) return embedding(token);
        if (embedding_norm.empty()) {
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
        auto row = embedding(token);
        const double squared = std::inner_product(row.begin(), row.end(), row.begin(), 0.0);
        const auto inverse_rms = 1.0f / std::sqrt(static_cast<float>(squared / width) + embedding_epsilon);
        for (int column = 0; column < width; ++column) {
            row[column] = row[column] * inverse_rms * embedding_norm[column];
        }
        return row;
    }

    fs::path path;
    int width = 0;
    bool token_conditioned = false;
    json identity;

private:
    bool inkling_input = false;
    std::ifstream file;
    std::vector<float> embedding_norm;
    float embedding_epsilon = 0.0f;
    int64_t rows = 0;
    size_t offset = 0;
    size_t row_bytes = 0;
    ggml_type embedding_type{};
};

using Model = std::unique_ptr<llama_model, decltype(&llama_model_free)>;

// `cuda` selects GPU offload: the first CUDA device, or else the first other
// GPU backend device (Vulkan on Windows builds made with build.py --vulkan).
static Model load_model(const fs::path & path, bool cuda, int gpu_layers = -1) {
    auto params = llama_model_default_params();
    ggml_backend_dev_t devices[] = {nullptr, nullptr};
    if (cuda) {
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            const auto device = ggml_backend_dev_get(i);
            if (std::string(ggml_backend_dev_name(device)).rfind("CUDA", 0) == 0) {
                devices[0] = device;
                break;
            }
        }
        for (size_t i = 0; !devices[0] && i < ggml_backend_dev_count(); ++i) {
            const auto device = ggml_backend_dev_get(i);
            if (ggml_backend_dev_type(device) == GGML_BACKEND_DEVICE_TYPE_GPU) devices[0] = device;
        }
        require(devices[0] && llama_supports_gpu_offload(), "PHOTON requires a visible CUDA or Vulkan GPU");
    }
    params.devices = devices;
    params.n_gpu_layers = cuda ? gpu_layers : 0;
    params.load_mode = LLAMA_LOAD_MODE_MMAP;
    params.use_extra_bufts = false;
    Model model(llama_model_load_from_file(path.u8string().c_str(), params), llama_model_free);
    require(bool(model), "llama.cpp could not load the original Unlock model");
    return model;
}

class Session {
public:
    // With sequences > 1, further Sessions can share this context (see below).
    // Each llama context reserves its own scheduler, compute buffer and thread
    // pool, so spans that alternate share one context instead of using two.
    Session(llama_model * model, int limit, int threads, bool embeddings = true, int rollback = 0,
            bool compact_kv = false, ggml_backend_sched_eval_callback callback = nullptr, void * callback_data = nullptr,
            int sequences = 1)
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
        params.n_batch = std::min(limit, 256);
        params.n_ubatch = params.n_batch;
        params.n_threads = params.n_threads_batch = threads;
        params.n_rs_seq = rollback;
        if (compact_kv) {
            params.type_k = GGML_TYPE_Q8_0;
            params.type_v = GGML_TYPE_Q8_0;
        }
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

    json state_footprint() const {
        return {{"positions", position}, {"capacity_positions", llama_n_ctx_seq(ctx.get())},
                {"serialized_sequence_bytes", llama_state_seq_get_size(ctx.get(), seq)}};
    }

    void step(llama_token token) {
        append(&token, 1);
    }

    void append(const llama_token * tokens, int count) {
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

    std::vector<float> hidden() {
        if (use_graph_hidden) {
            require(graph_hidden.size() == static_cast<size_t>(width),
                    "backend did not expose a final hidden state in the input embedding width");
            return graph_hidden;
        }
        require_last();
        const float * state = llama_get_embeddings_ith(ctx.get(), -1);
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
            session.graph_hidden.resize(session.width);
            ggml_backend_tensor_get(tensor, session.graph_hidden.data(),
                                    (tensor->ne[1] - 1) * tensor->nb[1],
                                    session.width * sizeof(float));
        }
        return true;
    }

    void attach(int index) {
        // M-RoPE takes a full position tuple for latents. Match the backend's text positions.
        const std::array<llama_pos, 4> positions{position, position, position, 0};
        require(index >= 0 && llama_batch_ext_set_pos(batch.get(), index, positions.data()),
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
        const std::string instructed = "Instruct: Given a question, retrieve the passage that answers it\nQuery:" + query;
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
        const auto model = load_model(path, gpu);
        auto params = llama_context_default_params();
        params.n_ctx = params.n_batch = params.n_ubatch = batch_tokens;
        params.n_seq_max = sequences;
        params.kv_unified = true;
        params.embeddings = true;
        params.pooling_type = LLAMA_POOLING_TYPE_LAST;
        std::unique_ptr<llama_context, decltype(&llama_free)> ctx(llama_init_from_model(model.get(), params), llama_free);
        require(bool(ctx), "could not allocate the PHOTON selector context");
        std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> batch(llama_batch_ext_init(ctx.get()),
                                                                                 llama_batch_ext_free);
        require(bool(batch), "could not allocate the PHOTON selector batch");
        const auto end = tokens(model.get(), "<|endoftext|>", true);
        std::vector<std::vector<llama_token>> inputs;
        for (const auto * text : texts) {
            auto ids = tokens(model.get(), *text, false);
            if (ids.size() > 255) ids.resize(255);
            ids.push_back(end.front());
            inputs.push_back(std::move(ids));
        }
        const int width = llama_model_n_embd(model.get());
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

    static constexpr int batch_tokens = 2048;
    static constexpr int sequences = 128;
    static constexpr size_t max_vectors = 20000;  // about 80 MB of 1,024-wide vectors
    fs::path path;
    bool gpu;
    std::unordered_map<std::string, std::vector<float>> vectors;
};

// The main model's own word vectors: each line is the mean of its tokens'
// rows in the input and output embedding tables, weighted by how rare each
// token is in the document and centered on the document's mean line.
// Weaker than an embedding model, but it needs no download and no GPU.
class WordVectors : public LineRanker {
public:
    WordVectors(const fs::path & path, const llama_vocab * vocab)
        : vocab(vocab), file(path, std::ios::binary) {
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
        // Row n is the query.
        std::vector<std::vector<llama_token>> lines;
        for (const auto & text : texts) lines.push_back(tokens(text));
        lines.push_back(tokens(query));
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
            std::vector<float> row(width);
            std::vector<char> encoded(table.row_bytes);
            // The mean line, from each token's summed weight over all lines.
            std::unordered_map<llama_token, double> common;
            for (size_t i = 0; i < n; ++i) {
                for (const auto & [token, weight] : weights[i]) common[token] += weight / n;
            }
            std::vector<float> mean(width, 0.0f);
            for (const auto & [token, weight] : common) {
                if (!read(table, token, row, encoded)) continue;
                for (size_t j = 0; j < width; ++j) mean[j] += static_cast<float>(weight) * row[j];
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
                for (const auto & [token, list] : uses) {
                    if (!read(table, token, row, encoded)) continue;
                    for (const auto & [k, weight] : list) {
                        float * out = sums.data() + k * width;
                        for (size_t j = 0; j < width; ++j) out[j] += weight * row[j];
                    }
                }
                for (size_t k = 0; k < count; ++k) {
                    float * v = sums.data() + k * width;
                    double norm = 0;
                    for (size_t j = 0; j < width; ++j) {
                        v[j] -= mean[j];
                        norm += double(v[j]) * v[j];
                    }
                    const float scale = static_cast<float>(1.0 / std::sqrt(std::max(norm, 1e-12)));
                    for (size_t j = 0; j < width; ++j) v[j] *= scale;
                }
                if (skip) query_vector.assign(sums.begin(), sums.begin() + width);
                for (size_t i = first; i < last; ++i) {
                    const float * v = sums.data() + (i - first + skip) * width;
                    result[i] += std::inner_product(query_vector.begin(), query_vector.end(), v, 0.0f);
                }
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

    // Row `token` of the table, scaled to unit length; false if outside it.
    bool read(const Table & table, llama_token token, std::vector<float> & row, std::vector<char> & encoded) {
        if (token < 0 || token >= table.rows) return false;
        file.seekg(table.offset + table.row_bytes * static_cast<uint64_t>(token));
        require(bool(file.read(encoded.data(), encoded.size())), "could not read a word vector");
        if (table.type == GGML_TYPE_F32) std::memcpy(row.data(), encoded.data(), encoded.size());
        else ggml_get_type_traits(table.type)->to_float(encoded.data(), row.data(), table.width);
        const double norm = std::sqrt(std::max(std::inner_product(row.begin(), row.end(), row.begin(), 0.0), 1e-12));
        for (auto & value : row) value = static_cast<float>(value / norm);
        return true;
    }

    static constexpr size_t block_lines = 2048;  // about 40 MB of 5,120-wide vectors

    const llama_vocab * vocab;
    std::ifstream file;
    std::vector<Table> tables;
};

class PromptRecall {
public:
    // Part of the extract budget that the line ranking fills first; below
    // zero, the ranker's own share.
    double selector_share = -1;
    // The question the last extract ranked lines against (for inspection).
    std::string last_question;
    // A question written before the document, which the last extract left
    // room for, to be repeated just before prompt[echo_at], the end of the
    // request.
    std::vector<llama_token> echo_tokens;
    int echo_at = -1;

    PromptRecall(const llama_vocab * vocab, const std::vector<llama_token> & prompt, int limit)
        : vocab(vocab), prompt(prompt), limit(limit) {
        if (limit == 0) {
            return;
        }
        // Freeze the lookup query at prefill. Model-generated tokens must not
        // change which old spans are relevant to the input question.
        constexpr int query_window = 32;
        const int query_lower = std::max(0, int(prompt.size()) - query_window);
        int query_start = query_lower;
        int query_end = static_cast<int>(prompt.size());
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
        archive_end = query_start;
        std::unordered_map<std::string, int> query;
        for (int i = query_start; i < query_end; ++i) {
            const auto word = term(prompt[i]);
            if (!word.empty()) {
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
        seen.resize(weights.size());
    }

    std::vector<llama_token> retrieve(int old_end) {
        const int end = std::clamp(old_end, 0, archive_end);
        if (limit == 0 || end == 0) {
            return {};
        }
        if (end < limit) {
            // There is only one partial span. Its score changes as it grows.
            best_score = 0;
            consider(0, end);
        } else {
            if (next == 0) {
                best_score = 0;
            }
            // Inspect each full overlapping span once as it leaves the exact
            // window. Four token stride gives a passage surrounding a match.
            for (; next + limit <= end; next += 4) {
                consider(next, next + limit);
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
                const unsigned index = __builtin_ctz(terms);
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
                if (enter >= 0 && counts[enter]++ == 0) terms |= bit(enter);
                if (i >= width) {
                    const int leave = matches[i - width];
                    if (leave >= 0 && --counts[leave] == 0) terms &= ~bit(leave);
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

    int last_instruction_start(int maximum) const {
        const int end = static_cast<int>(prompt.size());
        const int lower = std::max(0,end-maximum);
        const auto turn = user_turn();
        if (turn.header < 0) return end;
        const int user_start = turn.header;
        const int content_end = turn.end;
        int newest_text = content_end;
        while (newest_text > user_start+1 &&
               piece(prompt[newest_text-1]).find_first_not_of(" \t\r\n") == std::string::npos) {
            --newest_text;
        }
        for (int i=newest_text-1; i>=std::max(lower,user_start+1); --i) {
            const auto text = piece(prompt[i]);
            if (text.find('\n') != std::string::npos) {
                return text.back() == '\n' ? i+1 : i;
            }
        }
        return std::max(lower,user_start);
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
        // The request is the last paragraph of the turn, unless only the head
        // reads as one (a question mark or a request word).
        const int turn_end = turn.header >= 0 ? turn.end : static_cast<int>(prompt.size());
        std::string question = words(std::max(query_begin, turn.begin), turn_end);
        if (const auto last = question.find_last_not_of(" \t\r\n"); last != std::string::npos) {
            question.resize(last + 1);
            // The lines before it are usually the end of the document, and
            // would pull the query toward them.
            if (const auto paragraph = question.rfind("\n\n"); paragraph != std::string::npos) {
                question.erase(0, paragraph + 2);
            }
        }
        int term_begin = std::max(query_begin, 0), term_end = static_cast<int>(prompt.size());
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
                const auto similarity = selector->scores(question, texts);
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
        if (!limit || old_end <= 0) return {};
        const auto turn = user_turn();
        if (turn.header < 0) return retrieve_diverse(old_end);
        const int begin = turn.begin;
        const int end = turn.end;
        const int cutoff = std::min(old_end, end);
        if (cutoff <= begin) return retrieve_diverse(old_end);
        if (record_prompt_end != end) build_records(begin, end);
        if (records.empty()) return retrieve_diverse(old_end);

        std::vector<size_t> selected;
        uint32_t covered = 0;
        // Reserve space for three complete evidence records and a bounded
        // continuation of the record across the exact-window boundary.
        int remaining = 4 * limit;
        // Preserve the start of a short record that straddles the KV cut.
        // Its remainder is already present in the exact local window.
        int bridge = cutoff;
        for (const auto & record : records) {
            if (!record.excluded && record.start < cutoff && cutoff <= record.end &&
                record.end - record.start <= 2 * limit &&
                cutoff - record.start <= limit) {
                bridge = record.start;
                remaining -= cutoff - bridge;
                break;
            }
        }
        const bool focused_reference = std::count_if(records.begin(), records.end(), [&](const Record & record) {
            return record.has_reference && record.end <= bridge && !record.excluded && record.terms;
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
                if (record.end > bridge || record.end - record.start > remaining || record.excluded ||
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
        if (selected.size() < 2 && !identified && std::none_of(records.begin(),records.end(),
                [](const Record & record) { return record.excluded; })) {
            auto legacy = retrieve_diverse(old_end);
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
    struct Record {
        int start, end;
        uint32_t terms;
        double phrase_score;
        bool excluded;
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

    // Inkling opens a turn with one role token. ChatML (Qwen), Llama 3 and
    // Gemma open it with a control token followed by the role name.
    UserTurn user_turn() const {
        const int length = static_cast<int>(prompt.size());
        const auto finish = [&](int header, int begin, llama_token stop) {
            const auto last = std::find(prompt.begin() + begin, prompt.end(), stop);
            return UserTurn{header, begin, static_cast<int>(last - prompt.begin())};
        };
        if (const auto user = marker("<|message_user|>"); user != LLAMA_TOKEN_NULL) {
            const auto found = std::find(prompt.rbegin(), prompt.rend(), user);
            if (found != prompt.rend()) {
                const int header = static_cast<int>(found.base() - prompt.begin()) - 1;
                return finish(header, header + 1, marker("<|end_message|>"));
            }
        }
        static constexpr std::array<std::pair<std::string_view, std::string_view>, 3> formats{{
            {"<|im_start|>", "<|im_end|>"},
            {"<|start_header_id|>", "<|eot_id|>"},
            {"<start_of_turn>", "<end_of_turn>"},
        }};
        for (const auto & [open, close] : formats) {
            const auto start = marker(open);
            const auto stop = marker(close);
            if (start == LLAMA_TOKEN_NULL || stop == LLAMA_TOKEN_NULL) continue;
            for (int i = length - 2; i >= 0; --i) {
                if (prompt[i] != start || piece(prompt[i + 1]) != "user") continue;
                // Skip the header terminator, such as <|end_header_id|> or a newline.
                int begin = i + 2;
                while (begin < length && begin < i + 4 && prompt[begin] != stop &&
                       (llama_vocab_is_control(vocab, prompt[begin]) ||
                        piece(prompt[begin]).find_first_not_of(" \t\r\n") == std::string::npos)) {
                    ++begin;
                }
                return finish(i, begin, stop);
            }
        }
        return {};
    }

    double record_score(uint32_t terms) const {
        double score = 0;
        while (terms) {
            const unsigned index = __builtin_ctz(terms);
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
        std::string query_text;
        for (int i = std::max(lines.back().first, end - 256); i < end; ++i) query_text += cache.at(prompt[i]);
        const auto labels = excluded_labels(query_text);
        query_ids = identifiers(query_text);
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
        for (const auto & line : lines) {
            const auto [a,b] = line;
            if (b > query_start || b-a < 3 || b-a > 2*limit ||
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
            const bool excluded = std::any_of(labels.begin(),labels.end(),[&](const std::string & label) {
                return heading.find(label) != std::string_view::npos;
            });
            auto ids = identifiers(raw);
            const bool has_reference = std::any_of(query_ids.begin(), query_ids.end(), [&](const std::string & id) {
                return std::binary_search(ids.begin(), ids.end(), id);
            });
            for (const auto & id : ids) ++record_ids[id];
            records.push_back({a,b,terms,score,excluded,has_reference,std::move(ids)});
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

    void consider(int begin, int end) {
        std::fill(seen.begin(), seen.end(), false);
        double score = 0;
        for (int i = begin; i < end; ++i) {
            const int id = matches[i];
            if (id >= 0 && !seen[id]) {
                score += weights[id];
                seen[id] = true;
            }
        }
        if (score > 0 && score >= best_score) {
            best_score = score;
            best_start = begin;
            best_end = end;
        }
    }

    const llama_vocab * vocab;
    const std::vector<llama_token> & prompt;
    int limit;
    int archive_end = 0;
    std::vector<int8_t> matches;
    std::vector<double> weights;
    std::vector<bool> seen;
    int next = 0;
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
};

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

static json full_context(llama_model * model, const std::vector<llama_token> & prompt,
                         int budget, int threads, llama_sampler * sampler = nullptr,
                         const TextBoundary & boundary = {}, const TokenObserver & observe = {},
                         ResponseStarts starts = {}, const std::vector<llama_token> & draft = {},
                         PromptCache * cache = nullptr) {
    using Clock = std::chrono::steady_clock;
    const auto started = Clock::now();
    double prefill_seconds = 0;
    const auto * vocab = llama_model_get_vocab(model);
    const size_t split = cache ? reply_start(vocab, prompt) : 0;
    size_t reused = 0;
    // Inkling also stores short-convolution state. Retain enough snapshots
    // to roll that state back alongside the attention keys and values.
    const int rollback = draft.size() > 1 ? static_cast<int>(draft.size()) - 1 : 0;
    // Reserve room for ordinary answers before growing towards the caller's
    // full token budget. Cache allocation must not depend on the user supplying
    // a small output limit.
    int room = std::min(budget, 512);
    std::unique_ptr<Session> target;
    bool compact_kv = false;
    const auto allocate = [&](int snapshots) {
        target.reset();
        const int limit = static_cast<int>(prompt.size()) + room;
        try {
            target = std::make_unique<Session>(model, limit, threads, false, snapshots, compact_kv);
        } catch (const std::runtime_error &) {
            if (compact_kv) {
                throw;
            }
            compact_kv = true;
            target = std::make_unique<Session>(model, limit, threads, false, snapshots, compact_kv);
        }
        const auto before_prefill = Clock::now();
        size_t read = 0;
        if (cache && snapshots == 0) {
            if (!cache->state.empty() && cache->compact_kv == compact_kv && cache->tokens.size() < prompt.size() &&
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
    while (!stopped && tokens.size() < static_cast<size_t>(budget)) {
        if (!tokens.empty()) {
            if (target->position == static_cast<llama_pos>(prompt.size()) + room) {
                room = std::min(budget, room * 2);
                allocate(0);
                target->append(tokens.data(), tokens.size() - 1);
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
            {"cached_prompt_tokens", reused},
            {"prefill_seconds", initial_prefill_seconds},
            {"first_seconds", std::chrono::duration<double>(sampled_first - started).count()},
            {"decode_seconds", std::chrono::duration<double>(sampled_last - sampled_first).count()},
            {"total_seconds", std::chrono::duration<double>(Clock::now() - started).count()},
            {"kv_type", compact_kv ? "q8_0" : "f16"}};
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

class Runtime {
public:
    explicit Runtime(json config, bool cuda = false, int gpu_layers = -1)
        : manifest(std::move(config)), weights(fs::u8path(manifest.at("source").at("path").get<std::string>()),
                                                  manifest.at("format") == portable_format),
          model(load_checked(cuda, gpu_layers)) {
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
                    selector = std::make_unique<Selector>(fs::u8path(found->get<std::string>()), cuda);
                }
                // Otherwise the main model's own word vectors rank the lines.
                if (!selector && description.value("word_vectors", true)) {
                    word_vectors = std::make_unique<WordVectors>(weights.path, llama_model_get_vocab(model.get()));
                }
            }
        }
    }

    bool portable_mode() const { return manifest.at("format") == portable_format; }

    // Offline studies compare exact budgets on one loaded model; -1 uses the manifest's.
    int exact_override = -1;
    std::unique_ptr<Selector> selector;
    std::unique_ptr<WordVectors> word_vectors;
    // Offline studies turn the word-vector ranking off, or set the ranked
    // share of the budget (-1: the ranker's own), to compare.
    bool word_ranking = true;
    double ranker_share = -1;
    // A chat about one document reads only each turn's new tokens.
    PromptCache prompt_cache;
    bool prompt_caching = true;

    json generate(const std::vector<llama_token> & prompt, int budget, int threads,
                  llama_sampler * sampler = nullptr, const TextBoundary & boundary = {},
                  const TokenObserver & observe = {}, ResponseStarts starts = {}) {
        if (learned) {
            const int exact = exact_override >= 0 ? exact_override : learned->exact_tokens;
            // A prompt that fits the exact budget is read in full, as the
            // original model would. Compression only applies beyond it.
            if (exact > 0 && static_cast<int>(prompt.size()) <= exact) {
                auto result = full_context(model.get(), prompt, budget, threads, sampler, boundary, observe,
                                           std::move(starts), {}, prompt_caching ? &prompt_cache : nullptr);
                result["exact_tokens"] = exact;
                return result;
            }
            return hiergen(*learned, weights, model.get(), prompt, budget, threads, sampler, boundary,
                           observe, std::move(starts), nullptr, exact,
                           selector ? static_cast<LineRanker *>(selector.get())
                                    : word_ranking ? word_vectors.get() : nullptr,
                           ranker_share);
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
        Session tokens(model.get(), prompt.size(), threads, false, 0, false,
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
    Model load_checked(bool cuda, int gpu_layers) {
        require(weights.identity == manifest.at("source"), "source GGUF metadata changed");
        Model loaded = load_model(weights.path, cuda, gpu_layers);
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

static void check_portable(const char * path) {
    Weights weights(fs::u8path(path), true);
    const auto model = load_model(weights.path, false);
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

static void calibrate_portable(const char * path, int threads, bool cuda) {
    Weights weights(fs::u8path(path), true);
    const auto model = load_model(weights.path, cuda);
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

static void run(json config, int budget, int threads, bool cuda) {
    Runtime runtime(std::move(config), cuda);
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

static void worker(json config, int context, int threads, bool cuda, bool offline_probe = false) {
    int gpu_layers = -1;
    if (offline_probe && cuda) {
        if (const char * layers = std::getenv("SHINO_PHOTON_PROBE_GPU_LAYERS")) {
            gpu_layers = argument(layers, 1, 256);
        }
    }
    Runtime runtime(std::move(config), cuda, gpu_layers);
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
    write_json({{"ready", true}, {"device", cuda ? "cuda" : "cpu"}, {"framed_tools", !portable}});
    std::string line;
    while (std::getline(std::cin, line)) {
        int budget;
        bool stream, framed, stop_at_text_end, reference, omit_initial_prefix;
        std::vector<llama_token> prompt;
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
                Session session(runtime.get(), tokens.size() - 1, threads, false, 0, false, +capture, &normalized);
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
                    : runtime.generate(prompt, budget, threads, sampler.get(), boundary, observe, std::move(starts));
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

// "cuda" and "gpu" both offload to a GPU; see load_model for the device order.
static bool gpu_device(const std::string & device) {
    require(device == "cpu" || device == "cuda" || device == "gpu", "device must be cpu, cuda or gpu");
    return device != "cpu";
}

static int worker_main(int argc, char ** argv) {
    try {
        if (argc == 3 && std::string(argv[1]) == "check-portable") {
            llama_backend_init();
            check_portable(argv[2]);
            llama_backend_free();
        } else if (argc == 3 && std::string(argv[1]) == "tokenize-portable") {
            llama_backend_init();
            tokenize_portable(argv[2]);
            llama_backend_free();
        } else if (argc == 5 && std::string(argv[1]) == "calibrate-portable") {
            const std::string device = argv[4];
            llama_backend_init();
            calibrate_portable(argv[2], argument(argv[3], 1, 256), gpu_device(device));
            llama_backend_free();
        } else if (argc == 5 && std::string(argv[1]) == "run-internal") {
            const std::string device = argv[4];
            llama_backend_init();
            run(receive_bundle_config(), argument(argv[2], 1, 4096),
                argument(argv[3], 1, 256), gpu_device(device));
            llama_backend_free();
        } else if (argc == 5 && std::string(argv[1]) == "serve-internal") {
            const std::string device = argv[4];
            const bool gpu = gpu_device(device);
            llama_log_set([](ggml_log_level level, const char * message, void *) {
                if (level == GGML_LOG_LEVEL_WARN || level == GGML_LOG_LEVEL_ERROR) {
                    std::cerr << message;
                }
            }, nullptr);
            llama_backend_init();
            worker(receive_bundle_config(), argument(argv[2], 1, 1048576),
                   argument(argv[3], 1, 256), gpu);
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
int wmain(int argc, wchar_t ** argv) {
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
