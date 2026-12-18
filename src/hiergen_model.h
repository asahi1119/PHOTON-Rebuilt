#pragma once

// Learned PHOTON hierarchy. The encoder and local decoder share the original
// weights, while their KV states and their attention spans are independent.
class LearnedHierarchy {
public:
    LearnedHierarchy(const fs::path & path, int width, const json & description) : width(width) {
        std::ifstream file(path, std::ios::binary);
        require(bool(file), "could not open the learned PHOTON weights");
        std::unique_ptr<gguf_context, decltype(&gguf_free)> header(
            gguf_init_from_file(path.u8string().c_str(), {true, nullptr}), gguf_free);
        require(bool(header), "could not read learned PHOTON weights");
        const auto uint_value = [&](const char * name) {
            const auto key = gguf_find_key(header.get(), name);
            require(key >= 0 && gguf_get_kv_type(header.get(), key) == GGUF_TYPE_UINT32,
                    "invalid PHOTON integer metadata");
            return gguf_get_val_u32(header.get(), key);
        };
        const auto optional_uint_value = [&](const char * name, uint32_t fallback) {
            const auto key = gguf_find_key(header.get(), name);
            if (key < 0) {
                return fallback;
            }
            require(gguf_get_kv_type(header.get(), key) == GGUF_TYPE_UINT32,
                    "invalid PHOTON integer metadata");
            return gguf_get_val_u32(header.get(), key);
        };
        const auto string_value = [&](const char * name) {
            const auto key = gguf_find_key(header.get(), name);
            require(key >= 0 && gguf_get_kv_type(header.get(), key) == GGUF_TYPE_STRING,
                    "invalid PHOTON string metadata");
            return std::string(gguf_get_val_str(header.get(), key));
        };
        chunk = uint_value("photon.chunk_size");
        prefix = uint_value("photon.prefix_tokens");
        rank = uint_value("photon.rank");
        // Sidecars trained for the latent reader (with the backbone, e.g. by LoRA)
        // pool each chunk in more groups and let the local window attend to
        // every archived latent instead of a prefix made from the last one.
        groups = static_cast<int>(optional_uint_value("photon.groups", 4));
        reader = static_cast<int>(optional_uint_value("photon.reader", 0));
        require(groups >= 1 && groups <= 2048 && (reader == 0 || reader == 1), "invalid PHOTON reader metadata");
        prompt_tail = description.value("prompt_tail_tokens", 0);
        retrieval_tokens = description.value("retrieval_tokens", 0);
        tool_context_tokens = description.value("tool_context_tokens", 0);
        active_turn_tokens = description.value("active_turn_tokens", 0);
        request_tokens = description.value("request_tokens", 0);
        exact_tokens = description.value("exact_tokens", 0);
        search_steps = description.value("search_steps", 0);
        require(search_steps >= 0 && search_steps <= 8, "search_steps must be between 0 and 8");
        search_guess = description.value("search_guess", false);
        search_check = description.value("search_check", false);
        require(retrieval_tokens >= 0 && retrieval_tokens <= 64 &&
                    tool_context_tokens >= 0 && tool_context_tokens <= 768 &&
                    active_turn_tokens >= 0 && active_turn_tokens <= 512 &&
                    request_tokens >= 0 && request_tokens <= 256 &&
                    (exact_tokens == 0 || (exact_tokens >= 256 && exact_tokens <= 1 << 20)),
                "invalid bounded PHOTON context support");
        if (prompt_tail != 0) {
            require(prompt_tail >= 1 && prompt_tail < chunk && uint_value("photon.prompt_tail_tokens") == static_cast<uint32_t>(prompt_tail),
                    "invalid learned PHOTON prompt alignment");
        }
        const auto sidecar_architecture = string_value("general.architecture");
        require((sidecar_architecture == "inkling2_photon" || sidecar_architecture == "photon_hiergen") &&
                    string_value("photon.source_sha256") == description.at("source_sha256") &&
                    uint_value("photon.training_steps") == description.at("training_steps") &&
                    uint_value("photon.training_steps") > 0 &&
                    chunk >= groups && chunk <= 2048 && chunk % groups == 0 &&
                    prefix >= 2 && prefix <= 32 && rank >= 1 && rank <= 256 &&
                    chunk == description.at("chunk_size") && prefix == description.at("prefix_tokens"),
                "learned PHOTON metadata does not match the manifest");
        const auto read = [&](const char * name, int columns, int rows = 1) {
            const auto index = gguf_find_tensor(header.get(), name);
            require(index >= 0 && gguf_get_tensor_type(header.get(), index) == GGML_TYPE_F32,
                    "missing learned PHOTON tensor");
            const auto * shape = gguf_get_tensor_ne(header.get(), index);
            require(shape[0] == columns && shape[1] == rows && shape[2] == 1 && shape[3] == 1,
                    "invalid learned PHOTON tensor shape");
            std::vector<float> values(static_cast<size_t>(columns) * rows);
            file.seekg(gguf_get_data_offset(header.get()) + gguf_get_tensor_offset(header.get(), index));
            require(bool(file.read(reinterpret_cast<char *>(values.data()), values.size() * sizeof(float))) &&
                        std::all_of(values.begin(), values.end(), [](float value) { return std::isfinite(value); }),
                    "invalid learned PHOTON tensor data");
            return values;
        };
        chunk_weights = read("photon.chunk_weights", chunk);
        chunk_down = read("photon.chunk_down", groups * width, rank);
        chunk_up = read("photon.chunk_up", rank, width);
        converter_down = read("photon.converter_down", width, rank);
        converter_up = read("photon.converter_up", rank, prefix * width);
        converter_gate = read("photon.converter_gate", width, prefix);
        converter_bias = read("photon.converter_bias", width, prefix);
        if (gguf_find_tensor(header.get(), "photon.salience") >= 0) {
            salience = read("photon.salience", width);
        }
        mtp_steps = static_cast<int>(optional_uint_value("photon.mtp_steps", 0));
        mtp_rank = static_cast<int>(optional_uint_value("photon.mtp_rank", static_cast<uint32_t>(rank)));
        require(mtp_steps >= 0 && mtp_steps <= 4, "invalid learned PHOTON MTP step count");
        if (description.contains("mtp_steps")) {
            require(description.at("mtp_steps") == mtp_steps,
                    "learned PHOTON MTP metadata does not match the manifest");
        }
        if (mtp_steps > 0) {
            require(mtp_rank >= 1 && mtp_rank <= 256, "invalid learned PHOTON MTP rank");
            mtp_down = read("photon.mtp_down", 2 * width, mtp_rank);
            mtp_up = read("photon.mtp_up", mtp_rank, mtp_steps * width);
        }
        scale = read("photon.embedding_rms", 1).front();
        require(scale > 0 &&
                    std::abs(std::accumulate(chunk_weights.begin(), chunk_weights.end(), 0.0) - 1.0) < 1e-4 &&
                    std::all_of(chunk_weights.begin(), chunk_weights.end(), [](float value) { return value >= 0; }),
                "invalid learned PHOTON chunk normalization");
    }

    std::vector<float> summarize(Weights & weights, const llama_token * tokens, int count) const {
        require(count > 0 && count <= chunk, "invalid learned PHOTON input chunk");
        const int pad = chunk - count;
        const int group_size = chunk / groups;
        std::vector<float> pooled(groups * width, 0.0f);
        std::vector<std::vector<float>> rows;
        std::vector<float> logits;
        rows.reserve(count);
        logits.reserve(count);
        for (int i = 0; i < count; ++i) {
            // block_predictions() trains the chunker on Inkling2LoopNormedEmbedding outputs.
            rows.push_back(weights.normalized_embedding(tokens[i]));
            const auto & row = rows.back();
            float * group = pooled.data() + ((pad + i) / group_size) * width;
            for (int j = 0; j < width; ++j) {
                group[j] += row[j] / group_size;
            }
            const float score = salience.empty() ? 0.0f :
                std::inner_product(salience.begin(), salience.end(), row.begin(), 0.0f) /
                    (scale * std::sqrt(static_cast<float>(width)));
            logits.push_back(std::log(std::max(chunk_weights[pad + i], 1.0e-20f)) + score);
        }
        const float maximum = *std::max_element(logits.begin(), logits.end());
        std::vector<float> mean(width, 0.0f);
        float sum = 0.0f;
        for (int i = 0; i < count; ++i) {
            const float weight = std::exp(logits[i] - maximum);
            sum += weight;
            for (int j = 0; j < width; ++j) {
                mean[j] += rows[i][j] * weight;
            }
        }
        const auto delta = multiply(chunk_up, multiply(chunk_down, pooled));
        for (int i = 0; i < width; ++i) {
            mean[i] = mean[i] / sum + delta[i];
        }
        return normalize(std::move(mean), scale);
    }

    std::vector<std::vector<float>> condition(std::vector<float> parent) const {
        parent = normalize(std::move(parent), 1.0f);
        const auto expanded = multiply(converter_up, multiply(converter_down, parent));
        std::vector<std::vector<float>> rows(prefix, std::vector<float>(width));
        for (int i = 0; i < prefix; ++i) {
            for (int j = 0; j < width; ++j) {
                const int k = i * width + j;
                rows[i][j] = scale * (parent[j] * converter_gate[k] + expanded[k] + converter_bias[k]);
            }
        }
        return rows;
    }

    bool has_learned_converter() const {
        const auto any_nz = [](const std::vector<float> & v) {
            return std::any_of(v.begin(), v.end(), [](float x) { return x != 0.0f; });
        };
        return any_nz(chunk_down) || any_nz(chunk_up) ||
               any_nz(converter_down) || any_nz(converter_up) || any_nz(converter_bias);
    }

    bool has_mtp() const {
        return mtp_steps > 0;
    }

    std::vector<float> predict_mtp(const std::vector<float> & hidden,
                                   const std::vector<float> & token_emb,
                                   int steps) const {
        require(steps > 0 && steps <= mtp_steps, "invalid MTP draft step count");
        require(static_cast<int>(hidden.size()) == width &&
                    static_cast<int>(token_emb.size()) == width,
                "invalid MTP input state width");
        const float hidden_rms = std::max(rms(hidden), 1.0e-6f);
        const float emb_rms = std::max(rms(token_emb), 1.0e-6f);
        std::vector<float> input(static_cast<size_t>(2) * width);
        for (int i = 0; i < width; ++i) {
            input[i] = hidden[i] / hidden_rms;
            input[width + i] = token_emb[i] / emb_rms;
        }
        auto latent = multiply(mtp_down, input);
        for (float & value : latent) {
            value = silu(value);
        }
        std::vector<float> states(static_cast<size_t>(steps) * width);
        for (int row = 0; row < steps * width; ++row) {
            states[row] = hidden_rms * std::inner_product(
                latent.begin(), latent.end(),
                mtp_up.begin() + static_cast<size_t>(row) * mtp_rank, 0.0f);
        }
        return states;
    }

    int chunk = 0;
    int prefix = 0;
    // Chunk pooling groups (chunk_down has groups * width inputs).
    int groups = 4;
    // 0: the local window starts with condition(parent) (the paper's converter).
    // 1: the local window is a copy of the coarse span [sink, latents...]
    //    followed by its tokens, so it attends to every archived latent.
    int reader = 0;
    int prompt_tail = 0;
    int retrieval_tokens = 0;
    int tool_context_tokens = 0;
    int active_turn_tokens = 0;
    int request_tokens = 0;
    // Prompts up to this many tokens are read in full. Longer ones keep this
    // many of their own tokens exact in the local window. 0 disables both.
    int exact_tokens = 0;
    // How many times the model may search a long prompt's lines by meaning
    // before it answers (hiergen); 0 turns searching off.
    int search_steps = 0;
    // With searching: the reply always starts with a search for the line the
    // model expects to find, written as the text would record it (HyDE,
    // Gao et al. 2022), and its first answer is checked against the lines
    // that contain it before it is given.
    bool search_guess = false;
    bool search_check = false;
    int mtp_steps = 0;
    int mtp_rank = 0;

private:
    static float silu(float x) {
        return x >= 0.0f ? x / (1.0f + std::exp(-x))
                         : (x * std::exp(x)) / (1.0f + std::exp(x));
    }

    static std::vector<float> multiply(const std::vector<float> & matrix, const std::vector<float> & input) {
        std::vector<float> output(matrix.size() / input.size());
        for (size_t i = 0; i < output.size(); ++i) {
            output[i] = std::inner_product(input.begin(), input.end(), matrix.begin() + i * input.size(), 0.0f);
        }
        return output;
    }

    static std::vector<float> normalize(std::vector<float> row, float scale) {
        const float factor = scale / std::max(rms(row), 1.0e-6f);
        for (float & value : row) {
            value *= factor;
        }
        return row;
    }

    int width;
    int rank = 0;
    float scale = 0.0f;
    std::vector<float> chunk_weights, chunk_down, chunk_up, salience;
    std::vector<float> converter_down, converter_up, converter_gate, converter_bias;
    std::vector<float> mtp_down, mtp_up;
};

// Tool schemas belong to the control plane. When explicitly enabled, keep
// the declaration as a small fixed prefix so the locally decoded tool call
// is conditioned on its exact name and argument schema.
static std::vector<llama_token> photon_tool_prefix(const llama_vocab * vocab,
                                                   const std::vector<llama_token> & prompt,
                                                   int archived, int limit) {
    if (archived == 0 || limit == 0) {
        return {};
    }
    constexpr std::string_view declaration = "<|message_system|>tool_declare<|content_xml|>";
    constexpr std::string_view end = "<|end_message|>";
    llama_token start[16], stop;
    const int count = llama_tokenize(vocab, declaration.data(), declaration.size(), start, 16, false, true);
    if (count <= 0 || llama_tokenize(vocab, end.data(), end.size(), &stop, 1, false, true) != 1) {
        return {};
    }
    const auto header_end = prompt.begin() + std::min(archived, count + 2);
    const auto first = std::search(prompt.begin(), header_end, start, start + count);
    if (first == header_end) {
        return {};
    }
    const auto maximum = std::min(prompt.begin() + archived, first + std::min(limit, archived - int(first - prompt.begin())));
    if (maximum - first <= count) {
        return {};
    }
    const auto last = std::find(first + count, maximum, stop);
    return last == maximum ? std::vector<llama_token>{} : std::vector<llama_token>(first, last + 1);
}

struct PhotonTurnState {
    int tail;
    std::vector<llama_token> prefix;
};

// Preserve the active request and latest complete call/result pair when they
// would otherwise be cut by compression. These are original framed tokens,
// with a hard budget. The volatile tool result itself is never fabricated.
static PhotonTurnState photon_turn_state(const llama_vocab * vocab, const std::vector<llama_token> & prompt,
                                          int tail, int chunk, int limit) {
    PhotonTurnState result{tail, {}};
    const int length = static_cast<int>(prompt.size());
    if (limit == 0 || length <= chunk) {
        return result;
    }
    const auto boundary = [&](std::string_view text) {
        llama_token token = LLAMA_TOKEN_NULL;
        if (llama_tokenize(vocab, text.data(), text.size(), &token, 1, false, true) != 1) {
            return LLAMA_TOKEN_NULL;
        }
        return token;
    };
    const auto user = boundary("<|message_user|>");
    const auto model = boundary("<|message_model|>");
    const auto tool = boundary("<|message_tool|>");
    const auto end = boundary("<|end_message|>");
    const auto user_it = user != LLAMA_TOKEN_NULL
        ? std::find(prompt.rbegin(), prompt.rend(), user) : prompt.rend();
    if (user_it != prompt.rend()) {
        const auto request_first = user_it.base() - 1;
        const auto result_it = tool != LLAMA_TOKEN_NULL
            ? std::find(prompt.rbegin(), user_it, tool) : user_it;
        if (result_it == user_it) {
            // Keep the whole latest request when it fits a short local tail.
            const int from_request = static_cast<int>(prompt.end() - request_first);
            if (from_request <= chunk / 2) {
                result.tail = std::max(tail, from_request);
            }
            return result;
        }
        const auto tool_first = result_it.base() - 1;
        const auto call_it = model != LLAMA_TOKEN_NULL
            ? std::find(std::make_reverse_iterator(tool_first),
                        std::make_reverse_iterator(request_first), model)
            : std::make_reverse_iterator(request_first);
        const auto call_first = call_it == std::make_reverse_iterator(request_first) ? tool_first : call_it.base() - 1;
        const auto tool_end = end != LLAMA_TOKEN_NULL
            ? std::find(tool_first, prompt.end(), end) : prompt.end();
        if (tool_end == prompt.end()) {
            return result;
        }
        const int from_call = static_cast<int>(prompt.end() - call_first);
        if (from_call <= chunk / 2) {
            result.tail = from_call;
        }
        const auto archive_end = prompt.end() - result.tail;
        const auto request_end = end != LLAMA_TOKEN_NULL
            ? std::find(request_first, tool_first, end) : tool_first;
        if (request_end != tool_first && request_end < archive_end && request_end + 1 - request_first <= limit / 2) {
            result.prefix.insert(result.prefix.end(), request_first, request_end + 1);
        }
        if (call_first < archive_end && tool_end < archive_end &&
                tool_end + 1 - call_first <= limit - static_cast<int>(result.prefix.size())) {
            result.prefix.insert(result.prefix.end(), call_first, tool_end + 1);
        }
        return result;
    }

    // Generalized turn-state preservation for ChatML, Llama-3, and Gemma templates.
    const auto piece = [&](llama_token tok) {
        char bytes[256];
        const int size = llama_token_to_piece(vocab, tok, bytes, sizeof(bytes), 0, false);
        return size > 0 ? std::string(bytes, size) : std::string{};
    };
    const auto trim_role = [](std::string_view text) {
        while (!text.empty() && (text.front() == ' ' || text.front() == '\t' || text.front() == '\r')) {
            text.remove_prefix(1);
        }
        while (!text.empty() && (text.back() == ' ' || text.back() == '\t' || text.back() == '\r')) {
            text.remove_suffix(1);
        }
        return text;
    };
    struct Turn {
        int start;
        int end;
        std::string role;
    };
    std::vector<Turn> turns;
    const auto collect_newline_turns = [&](std::string_view start_text, std::string_view end_text) {
        const auto start_tok = boundary(start_text);
        if (start_tok == LLAMA_TOKEN_NULL) return false;
        const auto end_tok = boundary(end_text);
        for (int i = 0; i < length; ++i) {
            if (prompt[i] != start_tok) continue;
            std::string header;
            std::string role;
            for (int j = i + 1; j < length && header.size() < 24; ++j) {
                if (llama_vocab_is_control(vocab, prompt[j])) break;
                header += piece(prompt[j]);
                const auto nl = header.find('\n');
                if (nl != std::string::npos) {
                    role = std::string(trim_role(std::string_view(header.data(), nl)));
                    break;
                }
            }
            if (role.empty()) continue;
            int stop = length;
            for (int k = i + 1; k < length; ++k) {
                if (end_tok != LLAMA_TOKEN_NULL && prompt[k] == end_tok) {
                    stop = k + 1;
                    break;
                }
                if (prompt[k] == start_tok) {
                    stop = k;
                    break;
                }
            }
            turns.push_back({i, stop, std::move(role)});
        }
        return !turns.empty();
    };
    const auto collect_llama3_turns = [&]() {
        const auto start_tok = boundary("<|start_header_id|>");
        const auto end_hdr = boundary("<|end_header_id|>");
        if (start_tok == LLAMA_TOKEN_NULL || end_hdr == LLAMA_TOKEN_NULL) return false;
        const auto eot = boundary("<|eot_id|>");
        for (int i = 0; i < length; ++i) {
            if (prompt[i] != start_tok) continue;
            std::string role;
            int header_end = -1;
            for (int j = i + 1; j < std::min(length, i + 16); ++j) {
                if (prompt[j] == end_hdr) {
                    header_end = j;
                    break;
                }
                if (llama_vocab_is_control(vocab, prompt[j])) break;
                role += piece(prompt[j]);
            }
            if (header_end < 0) continue;
            int stop = length;
            for (int k = header_end + 1; k < length; ++k) {
                if (eot != LLAMA_TOKEN_NULL && prompt[k] == eot) {
                    stop = k + 1;
                    break;
                }
                if (prompt[k] == start_tok) {
                    stop = k;
                    break;
                }
            }
            turns.push_back({i, stop, std::string(trim_role(role))});
        }
        return !turns.empty();
    };

    if (!collect_newline_turns("<|im_start|>", "<|im_end|>") &&
        !collect_llama3_turns() &&
        !collect_newline_turns("<start_of_turn>", "<end_of_turn>")) {
        return result;
    }
    int user_idx = -1;
    for (int i = static_cast<int>(turns.size()) - 1; i >= 0; --i) {
        if (turns[i].role == "user") {
            user_idx = i;
            break;
        }
    }
    if (user_idx < 0) {
        return result;
    }
    int tool_idx = -1;
    for (int i = static_cast<int>(turns.size()) - 1; i > user_idx; --i) {
        if (turns[i].role == "tool" || turns[i].role == "ipython") {
            tool_idx = i;
            break;
        }
    }
    if (tool_idx < 0) {
        const int from_request = length - turns[user_idx].start;
        if (from_request <= chunk / 2) {
            result.tail = std::max(tail, from_request);
        }
        return result;
    }
    int call_start = turns[tool_idx].start;
    for (int i = tool_idx - 1; i > user_idx; --i) {
        if (turns[i].role == "assistant" || turns[i].role == "model") {
            call_start = turns[i].start;
            break;
        }
    }
    const int tool_end = turns[tool_idx].end;
    const int from_call = length - call_start;
    if (from_call <= chunk / 2) {
        result.tail = from_call;
    }
    const int archive_end = length - result.tail;
    const auto & req = turns[user_idx];
    if (req.end <= turns[tool_idx].start && req.end <= archive_end && req.end - req.start <= limit / 2) {
        result.prefix.insert(result.prefix.end(), prompt.begin() + req.start, prompt.begin() + req.end);
    }
    if (call_start < archive_end && tool_end <= archive_end &&
        tool_end - call_start <= limit - static_cast<int>(result.prefix.size())) {
        result.prefix.insert(result.prefix.end(), prompt.begin() + call_start, prompt.begin() + tool_end);
    }
    return result;
}

static std::vector<double> softmax_top_p(const std::vector<float> & logits, float temperature, float top_p) {
    require(!logits.empty() && temperature > 0.0f && top_p > 0.0f && top_p <= 1.0f,
            "invalid stochastic sampling distribution parameters");
    const float peak = *std::max_element(logits.begin(), logits.end());
    require(std::isfinite(peak), "model returned a non-finite logit");
    const double inv_temp = 1.0 / static_cast<double>(temperature);
    std::vector<double> probs(logits.size(), 0.0);
    double sum = 0.0;
    for (size_t i = 0; i < logits.size(); ++i) {
        if (std::isfinite(logits[i])) {
            const double weight = std::exp((static_cast<double>(logits[i]) - peak) * inv_temp);
            probs[i] = weight;
            sum += weight;
        }
    }
    require(std::isfinite(sum) && sum > 0.0, "invalid softmax normalizer");
    const double inv_sum = 1.0 / sum;
    for (double & p : probs) {
        p *= inv_sum;
    }
    if (top_p < 1.0f) {
        std::vector<size_t> order(probs.size());
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
            return probs[a] > probs[b];
        });
        double kept_sum = 0.0;
        size_t cutoff = 0;
        for (; cutoff < order.size(); ++cutoff) {
            kept_sum += probs[order[cutoff]];
            if (kept_sum >= static_cast<double>(top_p)) {
                ++cutoff;
                break;
            }
        }
        for (size_t i = cutoff; i < order.size(); ++i) {
            probs[order[i]] = 0.0;
        }
        const double inv_kept = 1.0 / kept_sum;
        for (size_t i = 0; i < cutoff; ++i) {
            probs[order[i]] *= inv_kept;
        }
    }
    return probs;
}

static llama_token sample_categorical(const std::vector<double> & probs, std::mt19937_64 & rng) {
    const double u = std::uniform_real_distribution<double>(0.0, 1.0)(rng);
    double cumulative = 0.0;
    llama_token fallback = 0;
    for (size_t i = 0; i < probs.size(); ++i) {
        if (probs[i] > 0.0) {
            fallback = static_cast<llama_token>(i);
            cumulative += probs[i];
            if (u < cumulative) {
                return fallback;
            }
        }
    }
    return fallback;
}

static llama_token sample_residual(const std::vector<double> & target,
                                   const std::vector<double> & draft,
                                   std::mt19937_64 & rng) {
    std::vector<double> residual(target.size(), 0.0);
    double sum = 0.0;
    for (size_t i = 0; i < target.size(); ++i) {
        const double diff = target[i] - draft[i];
        if (diff > 0.0) {
            residual[i] = diff;
            sum += diff;
        }
    }
    if (!(sum > 0.0)) {
        return sample_categorical(target, rng);
    }
    const double inv_sum = 1.0 / sum;
    for (double & p : residual) {
        p *= inv_sum;
    }
    return sample_categorical(residual, rng);
}

static json hiergen(const LearnedHierarchy & hierarchy, Weights & weights, llama_model * model,
                    const std::vector<llama_token> & prompt, int budget, int threads,
                    llama_sampler * sampler, const TextBoundary & boundary,
                    const TokenObserver & observe, ResponseStarts starts,
                    const std::vector<llama_token> * teacher = nullptr, SamplingParams sampling = {},
                    int exact = 0, LineRanker * selector = nullptr, double selector_share = -1,
                    int search_steps = 0, RenderedUserSpan rendered = {}, bool header_first = false,
                    int inkling_header_begin = -1) {
    using Clock = std::chrono::steady_clock;
    const auto started = Clock::now();
    const int chunk = hierarchy.chunk;
    const int length = static_cast<int>(prompt.size());
    const auto * vocab = llama_model_get_vocab(model);
    const int ordinary_tail = hierarchy.prompt_tail > 0 ? (length < chunk ? length : hierarchy.prompt_tail)
                                                         : length % chunk;
    const auto tools = photon_tool_prefix(vocab, prompt, length - ordinary_tail, hierarchy.tool_context_tokens);
    const auto turn = photon_turn_state(vocab, prompt, ordinary_tail, chunk,
                                        tools.empty() ? 0 : hierarchy.active_turn_tokens);
    const int tail = turn.tail;
    const int archive = length - tail;
    const int partial = archive % chunk;
    const int complete = (archive + chunk - 1) / chunk;
    // A short prompt can enter compressed mode while the answer is being written.
    // Its first archived block then has the same alignment as a fresh prefill.
    const int transition_tail = complete == 0 && tail + budget >= chunk ? hierarchy.prompt_tail : 0;
    const int rolling_tail = tools.empty() ? hierarchy.prompt_tail : 0;
    // With a request budget, the newest request lines and the reply header stay
    // exact from the first answer token on. Without one, they return only
    // after the local window rolls over, as in earlier bundles.
    const int request = tools.empty() ? hierarchy.request_tokens : 0;
    PromptRecall recall(vocab, prompt, tools.empty() ? hierarchy.retrieval_tokens : 0, rendered);
    recall.selector_share = selector_share;
    const int instruction_budget = rolling_tail ? std::max(rolling_tail, chunk / 2) : 0;
    const int instruction_start = request ? recall.request_start(request)
                                  : instruction_budget ? recall.last_instruction_start(instruction_budget) : length;
    // With an exact budget, the local window keeps that many of the prompt's
    // own tokens (PromptRecall::extract), including the framing of each turn.
    // Generated text then stays exact until the window is full, rather than
    // for one chunk. The latents carry little of the archived content.
    const bool keep_lines = exact > 0 && tools.empty();
    // Records copied from an archived request are framed as that user turn.
    const auto header = request && !keep_lines ? recall.request_header(instruction_start) : std::vector<llama_token>{};
    const int legacy_bound = chunk + hierarchy.prefix + hierarchy.retrieval_tokens
                             + hierarchy.tool_context_tokens + hierarchy.active_turn_tokens;
    // The model's attention sink forms on the first position. An untrained
    // latent there disturbs every later exact token, so the request mode keeps
    // the prompt's first token ahead of the latents.
    const int sink = (request || keep_lines) && instruction_start > 0 ? 1 : 0;
    const int threshold_tail = chunk + rolling_tail;
    const int room = keep_lines ? std::max(threshold_tail, std::min(budget, exact / 4)) : 0;
    const bool read_all = hierarchy.reader == 1;
    const bool use_mtp = !read_all && hierarchy.has_mtp() && !teacher &&
                         (sampler == nullptr || sampling.temperature > 0.0f);
    // Searching again (search_steps): the exact window holds only part of a
    // long prompt, and a question in other words than the document misses
    // lines. A note at the end of the request lets the model write
    // "_search <words>" before its answer; the lines of the prompt closest in
    // meaning to those words (the line ranker) come back in a user's turn, and
    // the model searches again or answers. "_grep <text>" lists the lines that
    // contain the text exactly instead, as ARC reads an archive (Dang et al.
    // 2026): a meaning search ranks a near but wrong line high, where the
    // exact words of the right one find it. On 48 reworded lookups in a
    // 300-line log (exact 2048, word vectors, up to 4 searches), 47 were
    // answered on an RTX 4070 against 40 without searching, and 45 against 41
    // on a T4 (44 for the full context). The model rarely writes _grep, but
    // the note changes its search words: 44 on the RTX 4070 with the earlier
    // note, and 47 on the T4 with an earlier version, so two or three of 48
    // are within what changes between GPUs and runs.
    const bool searching = keep_lines && search_steps > 0 && selector && !use_mtp && !teacher;
    constexpr int search_lines = 10, search_grep_lines = 20, search_capacity = 512, search_least_lines = 64,
                  search_action_tokens = 64, search_framing = 96;
    // The window keeps room for two searches, each with a full action, at
    // most search_capacity tokens of lines and their framing. Shorter results
    // leave room for more, up to search_steps. The room enlarges every
    // request's context: reserving all 4 steps (4,128 tokens) on a 12 GB GPU
    // slowed the first token from about 2.5 s to 12 s.
    // Guessing: the first search is for a line written as the text would
    // record it, not in the question's words. Checking: the first answer is
    // held, and the lines that contain it come back before the answer is given.
    const bool guessing = searching && hierarchy.search_guess;
    const bool checking = searching && hierarchy.search_check;
    constexpr int check_lines = 8, check_capacity = 320, check_answer_tokens = 48, check_framing = 160;
    const int search_room = searching
        ? std::min(search_steps, 2) * (search_action_tokens + search_capacity + search_framing) +
              (checking ? check_answer_tokens + check_capacity + check_framing : 0)
        : 0;
    const int bound = std::max({legacy_bound, chunk + rolling_tail + sink + hierarchy.prefix +
                                          static_cast<int>(header.size()) + std::max(instruction_budget + 16, request) +
                                          4 * hierarchy.retrieval_tokens,
                                keep_lines ? sink + hierarchy.prefix + exact + room + search_room : 0});
    // The question terms that rank archived lines: the request's last lines.
    const int query_begin = keep_lines ? recall.request_start(64) : length;
    // MTP drafting reads the local span's hidden states and verifies several
    // tokens per batch, so it keeps a local context of its own. Otherwise the
    // coarse and local spans are two sequences of one context. Both request
    // only the last output row of a batch, including during batched prefill.
    // The latent reader keeps [prompt[0], latents...] in the coarse span and
    // copies that span into the local one before its window: room for both.
    const int coarse_limit = std::max(1, complete + (tail + budget + search_room + transition_tail) / chunk);
    const int coarse_cells = read_all ? 1 + coarse_limit + bound : std::max(coarse_limit, bound);
    Session coarse(model, use_mtp ? coarse_limit : coarse_cells, threads, true, 1, 0, false,
                   nullptr, nullptr, use_mtp ? 1 : 2);
    const auto local_span = use_mtp
        ? std::make_unique<Session>(model, bound, threads, true, static_cast<uint32_t>(hierarchy.mtp_steps + 1),
                                    hierarchy.mtp_steps)
        : std::make_unique<Session>(coarse, 1);
    Session & local = *local_span;
    const auto before_prefill = Clock::now();
    ResponsePrefix response(std::move(starts));
    // Upstream's path (alpha 1.4): no request budget, no exact window and no
    // latent reader. The user's header stays exact, optionally ahead of the
    // latents (header_first).
    const bool upstream_path = !request && !keep_lines && !read_all;
    const auto user_header = recall.user_header_range();
    const int user_hdr_begin = user_header.first;
    const int user_hdr_end = user_header.second;
    const bool use_latent_prefix = hierarchy.has_learned_converter() || teacher != nullptr;
    int archived = archive;
    int copied = 0;
    // Each batch reads every weight once, so exact tokens go in one batch.
    std::vector<llama_token> window;
    double select_seconds = 0;
    // Where the local window starts: after the copied coarse span for the latent reader.
    int origin = 0;
    const auto text_tokens = [vocab](const std::string & text) {
        const int count = -llama_tokenize(vocab, text.data(), static_cast<int32_t>(text.size()), nullptr, 0, false, false);
        std::vector<llama_token> ids(std::max(count, 0));
        require(count <= 0 || llama_tokenize(vocab, text.data(), static_cast<int32_t>(text.size()), ids.data(), count,
                                             false, false) == count, "could not tokenize a PHOTON note");
        return ids;
    };
    // The search note goes at the end of the request (before its end-of-turn
    // marker) while that is in the window, else after the kept lines.
    const std::string searches_in_all =
        std::to_string(search_steps) + (search_steps == 1 ? " search" : " searches") + " in all";
    const auto search_note = !searching ? std::vector<llama_token>{}
        : guessing
        ? text_tokens("\n\n[PHOTON] The text above is long, so only some of its lines are shown. "
                      "Before answering, write one line: _search <the line you expect to find>, written as "
                      "the text above would record it, in its own words and form, not in the question's "
                      "words. It shows the " + std::to_string(search_lines) + " lines closest in meaning. "
                      "You may search again with another guessed line, " + searches_in_all + ". Then answer.")
        : text_tokens("\n\n[PHOTON] The text above is long, so only some of its lines are shown. "
                      "If a line you need may be missing, first write one line: _search <words> shows the " +
                      std::to_string(search_lines) + " lines closest in meaning to <words>, and _grep <text> "
                      "shows the lines that contain <text> exactly (\"a|b\" for either), to check words the "
                      "line itself may use. You may search again with other words, " + searches_in_all +
                      ". Then answer.");
    const int note_end = searching ? recall.request_end() : -1;
    // The prompt lines a search ranks: those the exact window chooses from.
    int document_end = 0;
    int header_first_rebuilds = 0;
    std::vector<llama_token> header_first_ids;
    const auto apply_upstream = [&](const std::vector<llama_token> & recent) {
        local.reset();
        if (!tools.empty()) {
            local.append(tools.data(), tools.size());
        }
        const int hdr_stop = std::min(user_hdr_end, archived);
        const bool has_header = hdr_stop > user_hdr_begin;
        bool moved_header = false;
        if (use_latent_prefix) {
            const auto prefix_latents = hierarchy.condition(coarse.hidden());
            const bool non_zero_prefix = std::any_of(prefix_latents.begin(), prefix_latents.end(),
                [](const std::vector<float> & row) {
                    return std::any_of(row.begin(), row.end(), [](float v) { return v != 0.0f; });
                });
            if (non_zero_prefix) {
                if (header_first && tools.empty() && turn.prefix.empty()) {
                    if (has_header && hdr_stop == user_hdr_end && rendered.end > rendered.begin) {
                        local.append(prompt.data() + user_hdr_begin, hdr_stop - user_hdr_begin);
                        moved_header = true;
                        header_first_ids.assign(prompt.begin() + user_hdr_begin, prompt.begin() + hdr_stop);
                        ++header_first_rebuilds;
                    } else if (inkling_header_begin >= 0 &&
                               inkling_header_begin + 2 <= std::min(archived, instruction_start)) {
                        local.append(prompt.data() + inkling_header_begin, 2);
                        header_first_ids.assign(prompt.begin() + inkling_header_begin,
                                                prompt.begin() + inkling_header_begin + 2);
                        ++header_first_rebuilds;
                    }
                }
                local.prefill_latents(prefix_latents, false, use_mtp);
            }
        }
        origin = 0;
        window.assign(turn.prefix.begin(), turn.prefix.end());
        if (has_header && !moved_header) {
            window.insert(window.end(), prompt.begin() + user_hdr_begin, prompt.begin() + hdr_stop);
        }
        const int search_end = std::min(archived, instruction_start);
        const auto selecting = Clock::now();
        const auto recovered = recall.retrieve_records(search_end);
        select_seconds += std::chrono::duration<double>(Clock::now() - selecting).count();
        window.insert(window.end(), recovered.begin(), recovered.end());
        const int inst_copy_start = std::max(instruction_start, user_hdr_end);
        if (archived > inst_copy_start) {
            window.insert(window.end(), prompt.begin() + inst_copy_start, prompt.begin() + archived);
        }
        window.insert(window.end(), recent.begin(), recent.end());
        if (!window.empty()) {
            local.append(window.data(), static_cast<int>(window.size()));
        }
        copied = std::max(copied, static_cast<int>(recovered.size()));
    };
    const auto apply_parent = [&](bool rollover, const std::vector<llama_token> & recent) {
        if (upstream_path) {
            apply_upstream(recent);
            return;
        }
        if (read_all) {
            local.copy_from(coarse);
        } else {
            local.reset();
        }
        if (!tools.empty()) {
            local.append(tools.data(), tools.size());
        }
        if (!read_all) {
            if (sink) {
                local.append(prompt.data(), sink);
            }
            local.prefill_latents(hierarchy.condition(coarse.hidden()), false, use_mtp);
        }
        origin = read_all ? local.position : 0;
        const bool keep_request = rollover || request > 0;
        const int search_end = keep_request ? std::min(archived,instruction_start) : archived;
        const int requested = keep_request ? std::max(0, archived - instruction_start) : 0;
        if (!document_end) document_end = search_end;
        const auto selecting = Clock::now();
        const auto recovered = keep_lines
            ? recall.extract(sink, search_end, std::max(0, exact - static_cast<int>(turn.prefix.size()) - requested -
                                                              static_cast<int>(recent.size() + search_note.size())),
                             query_begin, selector)
            : recall.retrieve_records(search_end);
        select_seconds += std::chrono::duration<double>(Clock::now() - selecting).count();
        window.assign(turn.prefix.begin(), turn.prefix.end());
        window.insert(window.end(), header.begin(), header.end());
        window.insert(window.end(), recovered.begin(), recovered.end());
        // A question written before the document, again at the end of the
        // request while that is in the window, else after the kept lines.
        const auto & echo = recall.echo_tokens;
        const int echo_at = keep_lines && !echo.empty() ? recall.echo_at - archived : -1;
        const bool echo_last = echo_at >= 0 && echo_at <= static_cast<int>(recent.size());
        const int note_at = note_end >= 0 ? note_end - archived : -1;
        const bool note_last = searching && note_at >= 0 && note_at <= static_cast<int>(recent.size());
        if (keep_lines && !echo_last) {
            window.insert(window.end(), echo.begin(), echo.end());
        }
        if (searching && !note_last) {
            window.insert(window.end(), search_note.begin(), search_note.end());
        }
        if (keep_request && archived > instruction_start) {
            window.insert(window.end(), prompt.begin() + instruction_start, prompt.begin() + archived);
        }
        if (echo_last || note_last) {
            // Both mark the end of the request; the note follows the echo.
            const int at = echo_last ? echo_at : note_at;
            window.insert(window.end(), recent.begin(), recent.begin() + at);
            if (echo_last) window.insert(window.end(), echo.begin(), echo.end());
            if (note_last) window.insert(window.end(), search_note.begin(), search_note.end());
            window.insert(window.end(), recent.begin() + at, recent.end());
        } else {
            window.insert(window.end(), recent.begin(), recent.end());
        }
        if (!window.empty()) {
            local.append(window.data(), static_cast<int>(window.size()));
        }
        copied = std::max(copied, static_cast<int>(recovered.size()));
    };

    // The archived chunks, oldest first: {offset, count}. Only the first may be partial.
    std::vector<std::pair<int, int>> spans;
    for (int offset = 0; offset < archive;) {
        const int count = (spans.empty() && partial) ? partial : chunk;
        spans.push_back({offset, count});
        offset += count;
    }
    // Each chunk's summary depends on its own tokens only, so the chunks of a
    // batch are summarized on several threads: 22,000 tokens took 0.67 s on one.
    weights.prepare_embeddings();
    const size_t summary_threads = weights.concurrent_embeddings() ? preparation_threads() : 1;
    constexpr size_t prefill_batch = 128;
    double summarize_seconds = 0;
    if (read_all && !spans.empty()) {
        coarse.append(prompt.data(), 1);
    }
    for (size_t first = 0; first < spans.size(); first += prefill_batch) {
        const size_t last = std::min(spans.size(), first + prefill_batch);
        std::vector<std::vector<float>> latents(last - first);
        const auto summarizing = Clock::now();
        parallel_for(latents.size(), summary_threads, [&](size_t k) {
            const auto [offset, count] = spans[first + k];
            latents[k] = hierarchy.summarize(weights, prompt.data() + offset, count);
        });
        summarize_seconds += std::chrono::duration<double>(Clock::now() - summarizing).count();
        coarse.prefill_latents(latents, last == spans.size());
    }
    // The first chunk has no preceding context. It starts directly from the
    // original token embeddings. Later chunks receive only P(prefix) and
    // their own tokens, including during generation.
    std::vector<llama_token> current(prompt.begin() + archive, prompt.end());
    coarse.synchronize();
    const auto coarse_read = Clock::now();
    if (complete > 0) {
        apply_parent(false, current);
    } else if (!current.empty()) {
        local.append(current.data(), current.size());
    }
    local.synchronize();
    const auto prefilled = Clock::now();
    std::vector<llama_token> tokens;
    bool in_text = true;
    bool stopped = false;
    double teacher_nll = 0;
    // The window alone: the latent reader's copied coarse span is not part of it.
    int local_peak = local.position - origin;
    int mtp_drafted = 0;
    int mtp_accepted = 0;
    int mtp_verify_batches = 0;
    auto sampled_first = started, sampled_last = started;
    // After a token joins current: archive finished text once the window is
    // full. That is one chunk at the fixed threshold, or with an exact budget
    // whole chunks when the window reaches its bound, keeping the newest
    // rolling tail. The rebuilt window ends with the rest of current.
    const auto roll_over = [&]() {
        const bool first_transition = coarse.position == 0;
        const int threshold = chunk + (first_transition ? 0 : rolling_tail);
        const int pending = static_cast<int>(current.size());
        if (!(keep_lines ? local.position - origin + 1 > bound && pending >= threshold : pending == threshold)) {
            return false;
        }
        if (read_all && first_transition) {
            coarse.append(prompt.data(), 1);
        }
        const int consumed = first_transition ? chunk - transition_tail
                             : keep_lines ? (pending - rolling_tail) / chunk * chunk : chunk;
        for (int at = 0; at < consumed; at += chunk) {
            coarse.step(hierarchy.summarize(weights, current.data() + at, std::min(chunk, consumed - at)));
        }
        current.erase(current.begin(), current.begin() + consumed);
        archived = std::min(length, archived + consumed);
        apply_parent(true, current);
        return true;
    };
    // The reply so far may be a search action: tokens[answer_begin, end) is the
    // text written since the last search. Until it reads as an answer, it is
    // held back from the caller, and the reply the caller gets starts after
    // the last search.
    int answer_begin = 0;
    bool answering = !searching;
    int searches_done = 0;
    double search_seconds = 0;
    json searches = json::array();
    enum class Reply { answer, pending, search };
    std::string search_query;
    // _search ranks lines by meaning; _grep (ARC's exact search) lists the
    // lines that contain the words.
    bool search_exact = false;
    // ended: the last token ends the turn, and the action, if any, ends before it.
    // A reply held for search_action_tokens is no longer held: an action that
    // long searches for the words written so far.
    const auto read_reply = [&](bool ended) {
        std::string text = detokenize(vocab, {tokens.begin() + answer_begin, tokens.end() - (ended ? 1 : 0)});
        const bool cut = !ended && static_cast<int>(tokens.size()) - answer_begin >= search_action_tokens;
        const auto start = text.find_first_not_of(" \t\r\n");
        if (start == std::string::npos) return ended || cut ? Reply::answer : Reply::pending;
        // "_search" or "_grep", also written "_ search".
        if (text[start] != '_') return Reply::answer;
        const auto name = text.find_first_not_of(" \t", start + 1);
        if (name == std::string::npos) return ended || cut ? Reply::answer : Reply::pending;
        const auto rest = text.substr(name);
        std::string word;
        bool partial = false;
        for (const std::string action : {"search", "grep"}) {
            if (rest.size() < action.size()) {
                partial = partial || action.compare(0, rest.size(), rest) == 0;
            } else if (rest.compare(0, action.size(), action) == 0 &&
                       (rest.size() == action.size() ||
                        !std::isalnum(static_cast<unsigned char>(rest[action.size()])))) {
                word = action;
            }
        }
        if (word.empty()) return partial && !ended && !cut ? Reply::pending : Reply::answer;
        search_exact = word == "grep";
        auto line = rest.substr(word.size());
        const auto newline = line.find('\n');
        if (newline == std::string::npos && !ended && !cut) return Reply::pending;
        line = line.substr(0, newline);
        // Quotes, a colon and an archive name ("§1a2b") around the words.
        const auto trim = [](std::string s) {
            while (!s.empty()) {
                bool cut = false;
                for (const std::string mark : {" ", "\t", "\r", ":", "：", "\"", "'", "`", "「", "」", "『", "』", "“", "”"}) {
                    if (s.size() >= mark.size() && s.compare(0, mark.size(), mark) == 0) {
                        s.erase(0, mark.size());
                        cut = true;
                    } else if (s.size() >= mark.size() && s.compare(s.size() - mark.size(), mark.size(), mark) == 0) {
                        s.erase(s.size() - mark.size());
                        cut = true;
                    }
                }
                if (!cut) break;
            }
            return s;
        };
        line = trim(line);
        if (line.rfind("§", 0) == 0) {
            const auto space = line.find_first_of(" \t");
            line = space == std::string::npos ? std::string{} : trim(line.substr(space));
        }
        search_query = line;
        return Reply::search;
    };
    // The results come in a user's turn, as a tool's would, and a new reply
    // opens after it. Without a chat template they follow in the reply itself.
    const auto frame = searching ? recall.turn_frame() : PromptRecall::TurnFrame{};
    const bool framed = !frame.close.empty();
    // Reads the action's end, then the lines closest to its words, and starts
    // a new reply after them. The lines fill what the window has left before
    // the answer's room; the search after which another would not fit is the
    // last, and after it the reply is the answer whatever it reads. False only
    // when not even the framing fits.
    const auto run_search = [&](bool ended) {
        std::vector<llama_token> feed;
        if (!ended) feed.push_back(tokens.back());
        const auto add = [&](const std::vector<llama_token> & ids) { feed.insert(feed.end(), ids.begin(), ids.end()); };
        if (framed) {
            add(frame.close);
            add(frame.user);
        } else if (ended) {
            add(text_tokens("\n"));
        }
        const std::string again = "[PHOTON] Search again with other words, or write the answer.\n";
        const std::string done = "[PHOTON] That was the last search. Write the answer now.\n";
        // _grep's terms: "a|b" or "a b" for either, without quotes.
        std::vector<std::string> terms;
        std::string named;
        if (search_exact) {
            std::string term;
            const auto take = [&]() {
                for (const std::string mark : {"\"", "'", "`", "「", "」", "『", "』", "“", "”"}) {
                    for (size_t at; (at = term.find(mark)) != std::string::npos;) term.erase(at, mark.size());
                }
                if (!term.empty() && std::find(terms.begin(), terms.end(), term) == terms.end()) {
                    named += (terms.empty() ? "\"" : " or \"") + term + "\"";
                    terms.push_back(term);
                }
                term.clear();
            };
            for (size_t i = 0; i < search_query.size(); ++i) {
                if (search_query[i] == '|' || search_query[i] == ' ' || search_query[i] == '\t') {
                    take();
                } else if (search_query.compare(i, 3, "　") == 0) {
                    take();
                    i += 2;
                } else {
                    term += search_query[i];
                }
            }
            take();
        }
        const int count = search_exact ? search_grep_lines : search_lines;
        const auto head_for = [&](size_t lines, int matched) {
            if (search_exact) {
                return "[PHOTON] " + std::to_string(matched) + (matched == 1 ? " line contains " : " lines contain ") +
                       named + (static_cast<int>(lines) < matched
                                    ? "; " + std::to_string(lines) + " of them, those with more of the words first:\n"
                                    : ":\n");
            }
            return "[PHOTON] The " + std::to_string(lines) + " lines closest in meaning to \"" + search_query +
                   "\", closest first:\n";
        };
        // What the window can take before the answer's own room, and what
        // closes a search: its last note and the reply's opening.
        const int free = bound - room - (static_cast<int>(local.position) - origin) - 1;
        const int closing = static_cast<int>(std::max(text_tokens(again).size(), text_tokens(done).size())) +
                            (framed ? static_cast<int>(frame.reply.size()) : 0);
        const int heading = static_cast<int>(text_tokens(head_for(count, 1000)).size());
        // A line without a newline gets one after it.
        const int capacity = std::min(search_capacity, free - static_cast<int>(feed.size()) - heading - closing - count);
        std::vector<std::pair<int, int>> found;
        std::string head;
        bool full = false;
        int matched = 0;
        if (search_query.empty() || (search_exact && terms.empty())) {
            head = std::string("[PHOTON] ") + (search_exact ? "_grep" : "_search") + " needs words to search for.\n";
        } else if (capacity < search_least_lines) {
            head = "[PHOTON] There is no room for more searches.\n";
            full = true;
        } else {
            const auto searching_at = Clock::now();
            if (search_exact) {
                found = recall.matching_lines(sink, document_end, terms, count, capacity, matched);
            } else {
                found = recall.nearest_lines(sink, document_end, search_query, *selector, count, capacity);
            }
            search_seconds += std::chrono::duration<double>(Clock::now() - searching_at).count();
            if (!found.empty()) {
                head = head_for(found.size(), matched);
            } else if (search_exact) {
                head = "[PHOTON] No line contains " + named + ". The text may use other words: try other or " +
                       "shorter words, or _search.\n";
            } else {
                head = "[PHOTON] No lines were found for \"" + search_query + "\".\n";
            }
        }
        add(text_tokens(head));
        for (const auto & [a, b] : found) {
            feed.insert(feed.end(), prompt.begin() + a, prompt.begin() + b);
            if (detokenize(vocab, {prompt[b - 1]}).find('\n') == std::string::npos) add(text_tokens("\n"));
        }
        // After this search, another needs its action, its framing and some lines.
        const int left = free - static_cast<int>(feed.size()) - closing;
        const int next = search_action_tokens + static_cast<int>(frame.close.size() + frame.user.size()) + heading +
                         closing + search_grep_lines + search_least_lines;
        const bool last = full || searches_done + 1 >= search_steps || left < next;
        add(text_tokens(last ? done : again));
        if (framed) add(frame.reply);
        if (local.position - origin + static_cast<int>(feed.size()) + 1 > bound) return false;
        // The action's own tokens do not use the answer's budget: the held
        // ones added to it as they came, and this last one now.
        ++budget;
        if (ended) tokens.pop_back();
        local.append(feed.data(), static_cast<int>(feed.size()));
        current.insert(current.end(), feed.begin(), feed.end());
        tokens.insert(tokens.end(), feed.begin() + (ended ? 0 : 1), feed.end());
        answer_begin = static_cast<int>(tokens.size());
        local_peak = std::max(local_peak, static_cast<int>(local.position) - origin);
        searches.push_back({{"action", search_exact ? "grep" : "search"}, {"query", search_query},
                            {"lines", found.size()}, {"matched", search_exact ? matched : static_cast<int>(found.size())}});
        ++searches_done;
        answering = last;
        return true;
    };
    // Checking the first answer: a number in it is looked up as text ("97"
    // also shows lines 097 and 197), other answers by meaning. The lines come
    // back in a user's turn, and the reply after it is the answer, or one more
    // search when searches are left. Called on the answer's end-of-turn token;
    // false when the check does not fit, and the answer is then given as is.
    bool check_pending = checking;
    const auto run_check = [&]() {
        check_pending = false;
        std::string answer = detokenize(vocab, {tokens.begin() + answer_begin, tokens.end() - 1});
        const auto a = answer.find_first_not_of(" \t\r\n");
        answer = a == std::string::npos ? std::string{} : answer.substr(a, answer.find_last_not_of(" \t\r\n") + 1 - a);
        if (answer.empty() || !framed) return false;
        std::string number;
        for (const char c : answer) {
            if (c >= '0' && c <= '9') {
                number += c;
            } else if (!number.empty()) {
                break;
            }
        }
        // Leading zeros dropped: "097" is found in "097" and "97" alike.
        while (number.size() > 1 && number[0] == '0') number.erase(0, 1);
        std::vector<llama_token> feed;
        const auto add = [&](const std::vector<llama_token> & ids) { feed.insert(feed.end(), ids.begin(), ids.end()); };
        add(frame.close);
        add(frame.user);
        const int free = bound - room - (static_cast<int>(local.position) - origin) - 1;
        const bool more = searches_done < search_steps;
        const std::string ask = "[PHOTON] Does one of these lines answer the question? If so, write that answer " +
                                std::string(more ? "again. If not, write _search <the line you expect to find> to "
                                                   "look again, or the right answer.\n"
                                                 : "again. If not, write the right answer.\n");
        const int closing = static_cast<int>(text_tokens(ask).size() + frame.reply.size());
        const auto shown = answer.size() > 80 ? answer.substr(0, 80) + "..." : answer;
        const std::string what = number.empty() ? "closest in meaning to it" : "that contain \"" + number + "\"";
        const int heading = static_cast<int>(text_tokens("[PHOTON] Check your answer \"" + shown + "\" against the "
                                                         "text. The 8 lines " + what + ":\n").size());
        const int capacity = std::min(check_capacity, free - static_cast<int>(feed.size()) - heading - closing -
                                                         check_lines);
        if (capacity < search_least_lines) return false;
        const auto checking_at = Clock::now();
        int matched = 0;
        std::vector<std::pair<int, int>> found;
        if (number.empty()) {
            found = recall.nearest_lines(sink, document_end, answer, *selector, check_lines, capacity);
        } else {
            // Lines where the number stands whole ("097" for 97) first, then
            // those where it is part of a longer one, each in the text's order.
            const auto lines = recall.prompt_lines(sink, document_end);
            std::vector<size_t> whole, part;
            for (size_t k = 0; k < lines.size(); ++k) {
                const auto & text = lines[k].text;
                bool any = false, exact = false;
                for (size_t i = 0; i < text.size();) {
                    if (text[i] < '0' || text[i] > '9') {
                        ++i;
                        continue;
                    }
                    size_t j = i;
                    while (j < text.size() && text[j] >= '0' && text[j] <= '9') ++j;
                    auto run = text.substr(i, j - i);
                    if (run.find(number) != std::string::npos) any = true;
                    while (run.size() > 1 && run[0] == '0') run.erase(0, 1);
                    if (run == number) exact = true;
                    i = j;
                }
                if (exact) {
                    whole.push_back(k);
                } else if (any) {
                    part.push_back(k);
                }
            }
            matched = static_cast<int>(whole.size() + part.size());
            whole.insert(whole.end(), part.begin(), part.end());
            int used = 0;
            for (const size_t k : whole) {
                const int size = lines[k].end - lines[k].begin;
                if (static_cast<int>(found.size()) >= check_lines || used + size > capacity) break;
                found.push_back({lines[k].begin, lines[k].end});
                used += size;
            }
        }
        search_seconds += std::chrono::duration<double>(Clock::now() - checking_at).count();
        std::string head;
        if (found.empty()) {
            head = "[PHOTON] Check your answer \"" + shown + "\" against the text: no line " +
                   (number.empty() ? "is close to it" : "contains \"" + number + "\"") + ".\n";
        } else {
            head = "[PHOTON] Check your answer \"" + shown + "\" against the text. The " + std::to_string(found.size()) +
                   (found.size() == 1 ? " line " : " lines ") + what + ":\n";
        }
        add(text_tokens(head));
        for (const auto & [b, e] : found) {
            feed.insert(feed.end(), prompt.begin() + b, prompt.begin() + e);
            if (detokenize(vocab, {prompt[e - 1]}).find('\n') == std::string::npos) add(text_tokens("\n"));
        }
        add(text_tokens(ask));
        add(frame.reply);
        if (local.position - origin + static_cast<int>(feed.size()) + 1 > bound) return false;
        tokens.pop_back();
        local.append(feed.data(), static_cast<int>(feed.size()));
        current.insert(current.end(), feed.begin(), feed.end());
        tokens.insert(tokens.end(), feed.begin(), feed.end());
        answer_begin = static_cast<int>(tokens.size());
        local_peak = std::max(local_peak, static_cast<int>(local.position) - origin);
        searches.push_back({{"action", "check"}, {"query", answer}, {"lines", found.size()},
                            {"matched", number.empty() ? static_cast<int>(found.size()) : matched}});
        answering = !more;
        return true;
    };
    const auto reply = [&]() { return std::vector<llama_token>(tokens.begin() + answer_begin, tokens.end()); };
    // Guessing: the reply opens with the search action, so the first thing the
    // model writes is the line it expects.
    if (guessing && !response.active()) {
        const auto opening = text_tokens("_search");
        local.append(opening.data(), static_cast<int>(opening.size()));
        current.insert(current.end(), opening.begin(), opening.end());
        tokens.insert(tokens.end(), opening.begin(), opening.end());
        local_peak = std::max(local_peak, static_cast<int>(local.position) - origin);
    }
    if (!use_mtp) {
        for (int i = 0; i < budget; ++i) {
            const auto vocabulary = llama_vocab_n_tokens(vocab);
            llama_token token;
            if (teacher) {
                token = teacher->at(i);
                const auto logits = local.logits(vocabulary);
                require(token >= 0 && token < vocabulary, "invalid teacher token");
                const double peak = *std::max_element(logits.begin(), logits.end());
                const double mass = std::accumulate(logits.begin(), logits.end(), 0.0,
                    [peak](double sum, float logit) { return sum + std::exp(double(logit) - peak); });
                teacher_nll += peak + std::log(mass) - logits[token];
            } else {
                token = response.sample(local, sampler, vocabulary);
            }
            sampled_last = Clock::now();
            if (!i) {
                sampled_first = sampled_last;
            }
            tokens.push_back(token);
            bool hold = false;
            if (!answering) {
                const auto kind = read_reply(llama_vocab_is_eog(vocab, token));
                if (kind == Reply::search && run_search(llama_vocab_is_eog(vocab, token))) {
                    continue;
                }
                hold = kind == Reply::pending;
                answering = !hold;
                if (hold) ++budget;
            }
            // The first answer is held until it ends, then checked. One longer
            // than check_answer_tokens is given unchecked.
            if (answering && check_pending) {
                if (llama_vocab_is_eog(vocab, token)) {
                    if (run_check()) continue;
                } else if (static_cast<int>(tokens.size()) - answer_begin < check_answer_tokens) {
                    hold = true;
                    ++budget;
                } else {
                    check_pending = false;
                }
            }
            if (!teacher && (boundary.ends(vocab, token, in_text) || (observe && !hold && !observe(reply())))) {
                stopped = true;
                break;
            }
            if (i + 1 == budget) {
                break;
            }
            current.push_back(token);
            if (!roll_over()) {
                local.step(token);
            }
            local_peak = std::max(local_peak, static_cast<int>(local.position) - origin);
        }
    } else {
        const int vocabulary = llama_vocab_n_tokens(vocab);
        const bool stochastic = sampling.temperature > 0.0f;
        std::mt19937_64 rng(sampling.seed);
        bool has_rolled_over = false;
        const auto sample_next = [&]() -> llama_token {
            if (response.active()) {
                return response.sample(local, sampler, vocabulary);
            }
            if (stochastic) {
                const auto p = softmax_top_p(local.logits(vocabulary), sampling.temperature, sampling.top_p);
                return sample_categorical(p, rng);
            }
            return local.sample(nullptr, vocabulary, {});
        };
        const auto greedy_argmax = [](const std::vector<float> & row) -> llama_token {
            const auto best = std::max_element(row.begin(), row.end());
            require(std::isfinite(*best), "model returned a non-finite logit");
            return static_cast<llama_token>(best - row.begin());
        };

        llama_token token = sample_next();
        std::vector<float> pending_hidden = local.hidden();
        sampled_first = sampled_last = Clock::now();
        tokens.push_back(token);
        if (boundary.ends(vocab, token, in_text) || (observe && !observe(tokens))) {
            stopped = true;
        }
        while (!stopped && static_cast<int>(tokens.size()) < budget) {
            current.push_back(token);
            if (roll_over()) {
                has_rolled_over = true;
                local_peak = std::max(local_peak, static_cast<int>(local.position) - origin);
                token = sample_next();
                pending_hidden = local.hidden();
                sampled_last = Clock::now();
                tokens.push_back(token);
                if (boundary.ends(vocab, token, in_text) || (observe && !observe(tokens))) {
                    stopped = true;
                }
                continue;
            }
            // Drafts stop short of the next rollover and of the window's bound.
            const int threshold = chunk + (coarse.position == 0 ? 0 : rolling_tail);
            const int remaining_budget = budget - static_cast<int>(tokens.size());
            const int room_in_bound = bound - static_cast<int>(local.position) - 1;
            const int room_before_rollover = keep_lines ? room_in_bound
                                                        : threshold - 1 - static_cast<int>(current.size());
            const int k = response.active()
                ? 0
                : std::min({hierarchy.mtp_steps, remaining_budget - 1, room_before_rollover, room_in_bound});
            if (k <= 0) {
                local.step(token);
                local_peak = std::max(local_peak, static_cast<int>(local.position) - origin);
                token = sample_next();
                pending_hidden = local.hidden();
                sampled_last = Clock::now();
                tokens.push_back(token);
                if (boundary.ends(vocab, token, in_text) || (observe && !observe(tokens))) {
                    stopped = true;
                }
                continue;
            }

            const auto draft_hiddens = hierarchy.predict_mtp(
                pending_hidden, weights.normalized_embedding(token), k);
            const auto draft_logits = weights.project_logits(draft_hiddens, k, vocabulary, threads);
            std::vector<llama_token> verify_tokens;
            verify_tokens.reserve(static_cast<size_t>(k) + 1);
            verify_tokens.push_back(token);
            std::vector<std::vector<double>> draft_probs;
            if (stochastic) {
                draft_probs.reserve(k);
            }
            for (int j = 0; j < k; ++j) {
                if (stochastic) {
                    auto q = softmax_top_p(draft_logits[j], sampling.temperature, sampling.top_p);
                    verify_tokens.push_back(sample_categorical(q, rng));
                    draft_probs.push_back(std::move(q));
                } else {
                    verify_tokens.push_back(greedy_argmax(draft_logits[j]));
                }
            }

            const llama_pos pos_before = local.position;
            const auto target_logits = local.verify_batch(verify_tokens.data(), k + 1, vocabulary);
            local_peak = std::max(local_peak, static_cast<int>(local.position) - origin);
            ++mtp_verify_batches;
            mtp_drafted += k;

            int accepted = 0;
            bool rejected = false;
            llama_token next_token = LLAMA_TOKEN_NULL;
            int next_hidden_index = k;
            for (int j = 0; j < k; ++j) {
                const llama_token draft_tok = verify_tokens[j + 1];
                llama_token verified_tok = LLAMA_TOKEN_NULL;
                bool match = false;
                if (stochastic) {
                    const auto p = softmax_top_p(target_logits[j], sampling.temperature, sampling.top_p);
                    const auto & q = draft_probs[j];
                    const double u = std::uniform_real_distribution<double>(0.0, 1.0)(rng);
                    if (q[draft_tok] > 0.0 && u * q[draft_tok] <= p[draft_tok]) {
                        verified_tok = draft_tok;
                        match = true;
                    } else {
                        verified_tok = sample_residual(p, q, rng);
                        match = false;
                    }
                } else {
                    verified_tok = greedy_argmax(target_logits[j]);
                    match = (verified_tok == draft_tok);
                }
                sampled_last = Clock::now();
                tokens.push_back(verified_tok);
                if (match) {
                    ++accepted;
                    ++mtp_accepted;
                }
                if (boundary.ends(vocab, verified_tok, in_text) || (observe && !observe(tokens))) {
                    stopped = true;
                    break;
                }
                if (match) {
                    current.push_back(verified_tok);
                } else {
                    rejected = true;
                    next_token = verified_tok;
                    next_hidden_index = j;
                    break;
                }
            }
            if (stopped) {
                break;
            }
            if (rejected) {
                pending_hidden = local.hidden(next_hidden_index);
                const llama_pos keep_pos = pos_before + accepted + 1;
                if (!local.truncate(keep_pos)) {
                    if (coarse.position > 0) {
                        apply_parent(has_rolled_over, current);
                    } else {
                        local.reset();
                        if (!current.empty()) {
                            local.append(current.data(), static_cast<int>(current.size()));
                        }
                    }
                }
                token = next_token;
            } else {
                if (stochastic) {
                    const auto p = softmax_top_p(target_logits[k], sampling.temperature, sampling.top_p);
                    next_token = sample_categorical(p, rng);
                } else {
                    next_token = greedy_argmax(target_logits[k]);
                }
                sampled_last = Clock::now();
                tokens.push_back(next_token);
                if (boundary.ends(vocab, next_token, in_text) || (observe && !observe(tokens))) {
                    stopped = true;
                    break;
                }
                pending_hidden = local.hidden(k);
                token = next_token;
            }
        }
    }
    require(local_peak <= bound, "PHOTON local span exceeded its configured bound");
    const auto answer = reply();
    json result = {{"mode", "hiergen"}, {"tokens", answer}, {"text", detokenize(vocab, answer)},
            {"prompt_tokens", prompt.size()}, {"stopped", stopped}, {"prefill_chunks", complete},
            {"prefill_seconds", std::chrono::duration<double>(prefilled - before_prefill).count()},
            // Parts of prefill: chunk summaries (CPU) and the coarse span, then
            // choosing the exact lines (CPU) and reading the local window.
            {"summarize_seconds", summarize_seconds},
            {"coarse_seconds", std::chrono::duration<double>(coarse_read - before_prefill).count()},
            {"select_seconds", select_seconds},
            {"rank_seconds", recall.rank_seconds},
            {"kv_type", kv_type_name()},
            // The text that ranked the exact lines (for inspection), at most
            // 600 bytes, cut at a UTF-8 character boundary.
            {"ranked_question", [&] {
                size_t n = std::min<size_t>(recall.last_question.size(), 600);
                while (n > 0 && n < recall.last_question.size() &&
                       (static_cast<unsigned char>(recall.last_question[n]) & 0xC0) == 0x80) --n;
                return recall.last_question.substr(0, n);
            }()},
            {"window_seconds", std::chrono::duration<double>(prefilled - coarse_read).count()},
            {"first_seconds", std::chrono::duration<double>(sampled_first - started).count()},
            {"decode_seconds", std::chrono::duration<double>(sampled_last - sampled_first).count()},
            {"total_seconds", std::chrono::duration<double>(Clock::now() - started).count()},
            {"global_positions", coarse.position}, {"max_local_positions", local_peak},
            {"copied_archive_tokens", copied}, {"tool_context_tokens", tools.size()},
            {"active_turn_tokens", turn.prefix.size()},
            {"request_tokens", request ? length - instruction_start : 0},
            {"exact_tokens", keep_lines ? exact : 0},
            {"restored_ranges", recall.restored()}};
    if (use_mtp) {
        result["mtp_drafted"] = mtp_drafted;
        result["mtp_accepted"] = mtp_accepted;
        result["mtp_verify_batches"] = mtp_verify_batches;
    }
    if (rendered.end > rendered.begin)
        result["rendered_user_span_tokens"] = rendered.end - rendered.begin;
    if (header_first) {
        result["header_first_rebuilds"] = header_first_rebuilds;
        result["header_first_ids"] = header_first_ids;
    }
    if (teacher) result["teacher_nll"] = teacher_nll;
    if (searching) {
        // The searches and the lines they read, before the answer.
        result["searches"] = std::move(searches);
        result["search_seconds"] = search_seconds;
        result["search_text"] = detokenize(vocab, {tokens.begin(), tokens.begin() + answer_begin});
    }
    return result;
}
