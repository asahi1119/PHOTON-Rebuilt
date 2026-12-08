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
        const auto string_value = [&](const char * name) {
            const auto key = gguf_find_key(header.get(), name);
            require(key >= 0 && gguf_get_kv_type(header.get(), key) == GGUF_TYPE_STRING,
                    "invalid PHOTON string metadata");
            return std::string(gguf_get_val_str(header.get(), key));
        };
        chunk = uint_value("photon.chunk_size");
        prefix = uint_value("photon.prefix_tokens");
        rank = uint_value("photon.rank");
        prompt_tail = description.value("prompt_tail_tokens", 0);
        retrieval_tokens = description.value("retrieval_tokens", 0);
        tool_context_tokens = description.value("tool_context_tokens", 0);
        active_turn_tokens = description.value("active_turn_tokens", 0);
        request_tokens = description.value("request_tokens", 0);
        exact_tokens = description.value("exact_tokens", 0);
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

    int chunk = 0;
    int prefix = 0;
    int prompt_tail = 0;
    int retrieval_tokens = 0;
    int tool_context_tokens = 0;
    int active_turn_tokens = 0;
    int request_tokens = 0;
    // Prompts up to this many tokens are read in full. Longer ones keep this
    // many of their own tokens exact in the local window. 0 disables both.
    int exact_tokens = 0;

private:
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

    static constexpr int groups = 4;
    int width;
    int rank = 0;
    float scale = 0.0f;
    std::vector<float> chunk_weights, chunk_down, chunk_up, salience;
    std::vector<float> converter_down, converter_up, converter_gate, converter_bias;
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
    const auto user_it = std::find(prompt.rbegin(), prompt.rend(), user);
    if (user_it == prompt.rend()) {
        return result;
    }
    const auto request_first = user_it.base() - 1;
    const auto result_it = std::find(prompt.rbegin(), user_it, tool);
    if (result_it == user_it) {
        // Keep the whole latest request when it fits a short local tail.
        const int from_request = static_cast<int>(prompt.end() - request_first);
        if (from_request <= chunk / 2) {
            result.tail = std::max(tail, from_request);
        }
        return result;
    }
    const auto tool_first = result_it.base() - 1;
    const auto call_it = std::find(std::make_reverse_iterator(tool_first),
                                   std::make_reverse_iterator(request_first), model);
    const auto call_first = call_it == std::make_reverse_iterator(request_first) ? tool_first : call_it.base() - 1;
    const auto tool_end = std::find(tool_first, prompt.end(), end);
    if (tool_end == prompt.end()) {
        return result;
    }
    const int from_call = static_cast<int>(prompt.end() - call_first);
    if (from_call <= chunk / 2) {
        result.tail = from_call;
    }
    const auto archive_end = prompt.end() - result.tail;
    const auto request_end = std::find(request_first, tool_first, end);
    if (request_end != tool_first && request_end < archive_end && request_end + 1 - request_first <= limit / 2) {
        result.prefix.insert(result.prefix.end(), request_first, request_end + 1);
    }
    if (call_first < archive_end && tool_end < archive_end &&
            tool_end + 1 - call_first <= limit - static_cast<int>(result.prefix.size())) {
        result.prefix.insert(result.prefix.end(), call_first, tool_end + 1);
    }
    return result;
}

static json hiergen(const LearnedHierarchy & hierarchy, Weights & weights, llama_model * model,
                    const std::vector<llama_token> & prompt, int budget, int threads,
                    llama_sampler * sampler, const TextBoundary & boundary,
                    const TokenObserver & observe, ResponseStarts starts,
                    const std::vector<llama_token> * teacher = nullptr, int exact = 0,
                    LineRanker * selector = nullptr, double selector_share = -1) {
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
    const int coarse_limit = std::max(1, complete + (tail + budget + transition_tail) / chunk);
    PromptRecall recall(vocab, prompt, tools.empty() ? hierarchy.retrieval_tokens : 0);
    recall.selector_share = selector_share;
    const int instruction_start = request ? recall.request_start(request)
                                  : rolling_tail ? recall.last_instruction_start(rolling_tail) : length;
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
    const int bound = std::max({legacy_bound, chunk + rolling_tail + sink + hierarchy.prefix +
                                          static_cast<int>(header.size()) + std::max(rolling_tail, request) +
                                          4 * hierarchy.retrieval_tokens,
                                keep_lines ? sink + hierarchy.prefix + exact + room : 0});
    // The question terms that rank archived lines: the request's last lines.
    const int query_begin = keep_lines ? recall.request_start(64) : length;
    // The coarse and local spans are two sequences of one context.
    Session coarse(model, std::max(coarse_limit, bound), threads, true, 0, false, nullptr, nullptr, 2);
    Session local(coarse, 1);
    const auto before_prefill = Clock::now();
    ResponsePrefix response(std::move(starts));
    int archived = archive;
    int copied = 0;
    // Each batch reads every weight once, so exact tokens go in one batch.
    std::vector<llama_token> window;
    const auto apply_parent = [&](bool rollover, const std::vector<llama_token> & recent) {
        local.reset();
        if (!tools.empty()) {
            local.append(tools.data(), tools.size());
        }
        if (sink) {
            local.append(prompt.data(), sink);
        }
        local.prefill_latents(hierarchy.condition(coarse.hidden()), false, false);
        const bool keep_request = rollover || request > 0;
        const int search_end = keep_request ? std::min(archived,instruction_start) : archived;
        const int requested = keep_request ? std::max(0, archived - instruction_start) : 0;
        const auto recovered = keep_lines
            ? recall.extract(sink, search_end, std::max(0, exact - static_cast<int>(turn.prefix.size()) - requested -
                                                              static_cast<int>(recent.size())), query_begin, selector)
            : recall.retrieve_records(search_end);
        window.assign(turn.prefix.begin(), turn.prefix.end());
        window.insert(window.end(), header.begin(), header.end());
        window.insert(window.end(), recovered.begin(), recovered.end());
        // A question written before the document, again at the end of the
        // request while that is in the window, else after the kept lines.
        const auto & echo = recall.echo_tokens;
        const int echo_at = keep_lines && !echo.empty() ? recall.echo_at - archived : -1;
        const bool echo_last = echo_at >= 0 && echo_at <= static_cast<int>(recent.size());
        if (keep_lines && !echo_last) {
            window.insert(window.end(), echo.begin(), echo.end());
        }
        if (keep_request && archived > instruction_start) {
            window.insert(window.end(), prompt.begin() + instruction_start, prompt.begin() + archived);
        }
        if (echo_last) {
            window.insert(window.end(), recent.begin(), recent.begin() + echo_at);
            window.insert(window.end(), echo.begin(), echo.end());
            window.insert(window.end(), recent.begin() + echo_at, recent.end());
        } else {
            window.insert(window.end(), recent.begin(), recent.end());
        }
        if (!window.empty()) {
            local.append(window.data(), static_cast<int>(window.size()));
        }
        copied = std::max(copied, static_cast<int>(recovered.size()));
    };

    std::vector<std::vector<float>> latents;
    constexpr int prefill_batch = 128;
    for (int offset = 0, i = 0; offset < archive; ++i) {
        const int count = (i == 0 && partial) ? partial : chunk;
        latents.push_back(hierarchy.summarize(weights, prompt.data() + offset, count));
        offset += count;
        if (i + 1 == complete || latents.size() == prefill_batch) {
            coarse.prefill_latents(latents, i + 1 == complete);
            latents.clear();
        }
    }
    // The first chunk has no preceding context. It starts directly from the
    // original token embeddings. Later chunks receive only P(prefix) and
    // their own tokens, including during generation.
    std::vector<llama_token> current(prompt.begin() + archive, prompt.end());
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
    int local_peak = local.position;
    auto sampled_first = started, sampled_last = started;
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
        if (!teacher && (boundary.ends(vocab, token, in_text) || (observe && !observe(tokens)))) {
            stopped = true;
            break;
        }
        if (i + 1 == budget) {
            break;
        }
        current.push_back(token);
        const bool first_transition = coarse.position == 0;
        const int threshold = chunk + (first_transition ? 0 : rolling_tail);
        const int pending = static_cast<int>(current.size());
        // With an exact budget the window rolls over only when it is full,
        // and then archives whole chunks, keeping the newest rolling tail.
        if (keep_lines ? local.position + 1 > bound && pending >= threshold : pending == threshold) {
            const int consumed = first_transition ? chunk - transition_tail
                                 : keep_lines ? (pending - rolling_tail) / chunk * chunk : chunk;
            for (int at = 0; at < consumed; at += chunk) {
                coarse.step(hierarchy.summarize(weights, current.data() + at, std::min(chunk, consumed - at)));
            }
            current.erase(current.begin(), current.begin() + consumed);
            archived = std::min(length, archived + consumed);
            apply_parent(true, current);
        } else {
            local.step(token);
        }
        local_peak = std::max(local_peak, static_cast<int>(local.position));
    }
    require(local_peak <= bound, "PHOTON local span exceeded its configured bound");
    json result = {{"mode", "hiergen"}, {"tokens", tokens}, {"text", detokenize(vocab, tokens)},
            {"prompt_tokens", prompt.size()}, {"stopped", stopped}, {"prefill_chunks", complete},
            {"prefill_seconds", std::chrono::duration<double>(prefilled - before_prefill).count()},
            {"first_seconds", std::chrono::duration<double>(sampled_first - started).count()},
            {"decode_seconds", std::chrono::duration<double>(sampled_last - sampled_first).count()},
            {"total_seconds", std::chrono::duration<double>(Clock::now() - started).count()},
            {"global_positions", coarse.position}, {"max_local_positions", local_peak},
            {"copied_archive_tokens", copied}, {"tool_context_tokens", tools.size()},
            {"active_turn_tokens", turn.prefix.size()},
            {"request_tokens", request ? length - instruction_start : 0},
            {"exact_tokens", keep_lines ? exact : 0},
            {"restored_ranges", recall.restored()}};
    if (teacher) result["teacher_nll"] = teacher_nll;
    return result;
}
