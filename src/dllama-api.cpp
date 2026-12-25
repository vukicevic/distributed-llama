#include <cstring>
#include <cstdlib>
#include <cstdio>
#include <mutex>
#include <sstream>
#include <vector>
#include <string>
#include <thread>
#include <chrono>

#include "tokenizer.hpp"
#include "app.hpp"
#include "spec-drafter.hpp"
#include "http.hpp"
#include "json.hpp"
#include "dllama-api.hpp"
#include "nn/nn-network.hpp"
#include "metrics.hpp"
#include "dashboard.hpp"

typedef unsigned int pos_t;

using json = nlohmann::json;

void writeChatCompletionChunk(HttpRequest &request, const std::string &delta, const bool stop){
    ChunkChoice choice;
    if (stop) {
        choice.finish_reason = "stop";
    } else {
        choice.delta = ChatMessageDelta("assistant", delta);
    }
    ChatCompletionChunk chunk = ChatCompletionChunk(choice);

    std::ostringstream buffer;
    buffer << "data: " << ((json)chunk).dump() << "\r\n\r\n";
    request.writeStreamChunk(buffer.str());

    if (stop) {
        request.writeStreamChunk("data: [DONE]\r\n\r\n");
        request.writeStreamEndChunk();
    }
}

static bool tryParseJsonObject(const std::string &text, json &out) {
    json parsed = json::parse(text, nullptr, false);
    if (parsed.is_discarded() || !parsed.is_object())
        return false;
    out = std::move(parsed);
    return true;
}

static bool tryFindJsonFragmentAtEnd(const std::string &text, json &out) {
    if (tryParseJsonObject(text, out))
        return true;

    bool inString = false;
    int depth = 0;
    size_t end = std::string::npos;

    for (size_t i = text.size(); i-- > 0;) {
        char c = text[i];
        if (c == '"') {
            size_t backslashes = 0;
            for (size_t j = i; j > 0 && text[j - 1] == '\\'; j--)
                backslashes++;
            if ((backslashes % 2) == 0)
                inString = !inString;
            continue;
        }
        if (inString)
            continue;
        if (c == '}') {
            if (end == std::string::npos)
                end = i;
            depth++;
            continue;
        }
        if (c == '{') {
            if (depth == 0)
                continue;
            depth--;
            if (depth == 0 && end != std::string::npos) {
                std::string candidate = text.substr(i, end - i + 1);
                if (tryParseJsonObject(candidate, out))
                    return true;
                end = std::string::npos;
            }
        }
    }
    return false;
}

static std::string tryBuildToolsSystemPrompt(const std::vector<Tool> &tools, const ToolChoice &choice) {
    json toolJson = tools;
    std::string prompt = "You have access to the following tools:\n";
    prompt += toolJson.dump();
    prompt += "\n\nWhen you decide to call a tool, respond with a JSON object in this format:\n";
    prompt += "{\"tool_calls\":[{\"id\":\"call_1\",\"type\":\"function\",\"function\":{\"name\":\"tool_name\",\"arguments\":\"{...}\"}}]}";
    if (choice.kind == TOOL_CHOICE_NONE)
        prompt += "\nDo not call any tools.";
    else if (choice.kind == TOOL_CHOICE_REQUIRED)
        prompt += "\nYou must call a tool.";
    else if (choice.kind == TOOL_CHOICE_NAMED)
        prompt += "\nYou must call the tool named: " + choice.tool_name + ".";
    return prompt;
}

class NaiveCacheItem {
public:
    pos_t endPos;
    ChatMessage message;
    NaiveCacheItem(pos_t endPos, ChatMessage message) {
        this->endPos = endPos;
        this->message = message;
    }
};

class NaiveCache {
private:
    std::vector<NaiveCacheItem> cache;
public:
    void push(NaiveCacheItem item) {
        cache.push_back(item);
    }

    void clear() {
        cache.clear();
    }

    bool resolveDeltaPrompt(std::vector<ChatMessage>& messages, pos_t& startPos) {
        size_t cacheSize = cache.size();
        if (cacheSize == 0)
            return false;
        if (messages.size() > cacheSize) {
            size_t i = 0;
            while (i < cacheSize) {
                if (
                    cache[i].message.role != messages[i].role ||
                    cache[i].message.content != messages[i].content
                ) break;
                i++;
            }
            if (i == cacheSize) {
                startPos = cache[i - 1].endPos;
                messages.erase(messages.begin(), messages.begin() + i);
                printf("🐤 Found naive cache for %zu messages, pos=%d\n", i, startPos);
                return true;
            }
        }
        cache.clear();
        return false;
    }
};

class ApiServer {
private:
    RootLlmInference *inference;
    Tokenizer *tokenizer;
    Sampler *sampler;
    AppCliArgs *args;
    LlmHeader *header;
    EosDetector *eosDetector;
    ChatTemplateGenerator *templateGenerator;
    std::vector<int> kvTokens; // exact tokens committed in model KV/DSA/Engram caches [0 .. size-1]
    pos_t kvSnapPos;           // exact tokens committed in saved SWA+DSpark 2x ring snapshot
    std::mutex inferenceMutex;
    SpecDrafter *drafter;
    MetricsCollector *metrics;
    NnExecutor *executor;
    NnNetwork *network;
    pos_t statePos; // position the model state is at (after the last request)
    int lastReasoningEffort;

public:
    ApiServer(RootLlmInference *inference, Tokenizer *tokenizer, Sampler *sampler, AppCliArgs *args, LlmHeader *header, EosDetector *eosDetector, ChatTemplateGenerator *templateGenerator, SpecDrafter *drafter, MetricsCollector *metrics, NnExecutor *executor, NnNetwork *network) {
        this->drafter = drafter;
        this->metrics = metrics;
        this->executor = executor;
        this->network = network;
        this->kvSnapPos = 0;
        this->statePos = 0;
        this->lastReasoningEffort = -2;
        this->inference = inference;
        this->tokenizer = tokenizer;
        this->sampler = sampler;
        this->args = args;
        this->header = header;
        this->eosDetector = eosDetector;
        this->templateGenerator = templateGenerator;
    }

    void complete(HttpRequest& request) {
        std::lock_guard<std::mutex> lock(inferenceMutex);
        InferenceParams params = parseRequest(request);

        lastReasoningEffort = params.reasoning_effort;
        const auto tReqStart = std::chrono::steady_clock::now();

        size_t nInputItems = params.messages.size();
        std::unique_ptr<ChatItem[]> inputItemsPtr(new ChatItem[nInputItems]);
        ChatItem *inputItems = inputItemsPtr.get();
        for (size_t i = 0; i < nInputItems; i++) {
            inputItems[i].role = params.messages[i].role;
            inputItems[i].message = params.messages[i].content;
        }

        GeneratedChat inputPrompt = templateGenerator->generate(nInputItems, inputItems, true, true, params.reasoning_effort);
        int nPromptTokens = 0;
        std::unique_ptr<int[]> promptTokensPtr(new int[inputPrompt.length + 2]);
        int *promptTokens = promptTokensPtr.get();
        tokenizer->encode((char*)inputPrompt.content, promptTokens, &nPromptTokens, true, true);
        if (nPromptTokens <= 0) {
            promptTokens[0] = 0;
            nPromptTokens = 1;
        }

        pos_t promptEndPos = (pos_t)(nPromptTokens - 1);
        if (promptEndPos > header->seqLen)
            promptEndPos = header->seqLen;

        // Exact token-level longest common prefix match against committed KV/DSA/Engram state
        const LlmModel &model = resolveLlmModel(header->magic);
        const NnUint safeWin = model.kvRollbackWindow(header);
        const NnUint align = std::max(1u, model.kvPrefixAlign(header));
        const bool hasSnap = model.supportsKvSnapshot(header);
        const pos_t kvLen = (pos_t)kvTokens.size();

        pos_t lcp = 0;
        while (lcp < kvLen && lcp < promptEndPos && kvTokens[lcp] == promptTokens[lcp])
            lcp++;

        pos_t startPos = 0;
        bool needSnapRestore = false;
        if (lcp > 0) {
            const pos_t lLive = (lcp == kvLen) ? lcp : ((lcp / align) * align);
            if (lLive > 0 && (kvLen - lLive) <= safeWin) {
                startPos = lLive;
                needSnapRestore = false;
            } else if (hasSnap && kvSnapPos > 0) {
                pos_t lSnap = std::min(lcp, kvSnapPos);
                lSnap = (lSnap / align) * align;
                if (lSnap >= promptEndPos && promptEndPos > align)
                    lSnap = ((promptEndPos - align) / align) * align;
                if (lSnap > 0 && lSnap < promptEndPos && (kvSnapPos - lSnap) <= safeWin) {
                    startPos = lSnap;
                    needSnapRestore = true;
                }
            }
        }
        bool cacheHit = (startPos > 0);
        if (drafter->hasPendingTreeCommit())
            drafter->clearPendingTreeCommit();

        metrics->beginPrefill(startPos, cacheHit);
        if (cacheHit) {
            printf("⚡ KV prefix reuse: %u / %d tokens (%s, delta=%d)\n",
                startPos, nPromptTokens, needSnapRestore ? "snapshot" : "live", (int)(promptEndPos - startPos));
        } else {
            printf("🔹\033[34m%s", inputPrompt.content);
        }
        fflush(stdout);

        pos_t maxPredPos = params.max_tokens > 0 ? (promptEndPos + params.max_tokens) : header->seqLen;
        if (maxPredPos > header->seqLen)
            maxPredPos = header->seqLen;

        std::string buffer;

        if (params.stream)
            request.writeStreamStartChunk();
        if (inputPrompt.publicPrompt != nullptr) {
            if (params.stream)
                writeChatCompletionChunk(request, inputPrompt.publicPrompt, false);
            buffer += inputPrompt.publicPrompt;
        }

        printf("(%d new / %u cached tokens)\033[0m\n🔸", (int)(promptEndPos - startPos), startPos);
        fflush(stdout);

        if (drafter->enabled()) {
            drafter->hist.assign(promptTokens, promptTokens + nPromptTokens);
        }

        kvTokens.resize(startPos);
        if (kvSnapPos > startPos) kvSnapPos = 0;

        NnUint pos = startPos;
        int token = promptTokens[startPos];
        const auto tPrefill0 = std::chrono::steady_clock::now();
        for (NnUint i = startPos; ;) {
            long remainingTokens = (long)promptEndPos - (long)pos;
            if (remainingTokens <= 0)
                break;

            NnUint batchSize = (NnUint)remainingTokens < args->nBatches
                ? (NnUint)remainingTokens
                : args->nBatches;

            NnUint snapOp = 0u;
            if (needSnapRestore) { snapOp |= 2u; needSnapRestore = false; }
            if (hasSnap && pos + batchSize == promptEndPos) snapOp |= 1u;

            inference->setKvSnapOp(snapOp);
            inference->setBatchSize(batchSize);
            inference->setPosition(pos);
            for (NnUint j = 0; j < batchSize; j++) {
                inference->setToken(j, promptTokens[i + j]);
                kvTokens.push_back(promptTokens[i + j]);
            }

            inference->forward();
            if ((snapOp & 1u) != 0u) kvSnapPos = pos + batchSize;

            i += batchSize;
            pos += batchSize;
            token = promptTokens[i];
        }
        const auto tPrefill1 = std::chrono::steady_clock::now();
        const double prefillMs = std::chrono::duration<double, std::milli>(tPrefill1 - tPrefill0).count();
        const NnUint evalPromptTok = promptEndPos - startPos;
        const double reqPrefillTps = (evalPromptTok > 0u && prefillMs > 0.01) ? ((double)evalPromptTok / (prefillMs / 1000.0)) : 0.0;
        metrics->finishPrefill(evalPromptTok, prefillMs, pos);
        const auto tDecode0 = std::chrono::steady_clock::now();
        double ttftMs = prefillMs;
        bool gotFirstTok = false;
        NnUint reqOutTok = 0u, reqForwards = 0u, reqDrafted = 0u, reqAccepted = 0u;

        inference->setBatchSize(1);
        tokenizer->resetDecoder();
        eosDetector->reset();

        // returns true at the end of the reply
        const auto emit = [&](int nextToken) -> bool {
            char *piece = tokenizer->decode(nextToken);
            EosDetectorType eosType = eosDetector->append(nextToken, piece);

            if (piece != nullptr) {
                printf("%s", piece);
                fflush(stdout);
            }

            if (eosType == NOT_EOS || eosType == EOS) {
                char *delta = eosDetector->getDelta();
                if (delta != nullptr) {
                    std::string deltaStr(delta);
                    if (params.stream)
                        writeChatCompletionChunk(request, deltaStr, false);
                    buffer += deltaStr;
                }
                eosDetector->reset();
            }
            return eosType == EOS;
        };

        if (drafter->enabled()) {
            // several tokens per forward; the ones after the end of the reply are dropped
            std::vector<int> nextTokens;
            bool isEnd = false;
            while (pos < maxPredPos && !isEnd) {
                SpecStepStats st;
                const int stepInTok = token;
                drafter->step(pos, token, maxPredPos - pos, nextTokens, &st);
                if (!gotFirstTok) {
                    ttftMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tReqStart).count();
                    gotFirstTok = true;
                }
                kvTokens.push_back(stepInTok);
                NnUint emittedNow = 0u;
                for (size_t k = 0; k < nextTokens.size() && !isEnd; k++) {
                    token = nextTokens[k];
                    drafter->hist.push_back(token);
                    pos++;
                    emittedNow++;
                    reqOutTok++;
                    isEnd = emit(token);
                    if (k + 1u < nextTokens.size())
                        kvTokens.push_back(token);
                }
                st.emitted = emittedNow > 0u ? emittedNow : st.emitted;
                reqForwards++;
                reqDrafted += st.drafted;
                reqAccepted += st.accepted;
                metrics->recordStep(st, pos);
            }
            if (drafter->hasPendingTreeCommit()) {
                const NnUint cPos = drafter->getPendingTreeCommitPos();
                if (kvTokens.size() > (size_t)cPos) kvTokens.resize(cPos);
                drafter->clearPendingTreeCommit();
            }
            printf("\n🚀 %u tokens in %u forwards, %u of %u draft tokens accepted\n",
                drafter->nTokens, drafter->nForwards, drafter->nAccepted, drafter->nDrafted);
            drafter->nTokens = drafter->nForwards = drafter->nAccepted = drafter->nDrafted = 0u;
        } else {
            for (; pos < maxPredPos;) {
                if (network != nullptr) network->resetStats();
                const auto tf0 = std::chrono::steady_clock::now();
                inference->setPosition(pos);
                inference->setToken(0, token);
                kvTokens.push_back(token);
                inference->forward();
                const auto tf1 = std::chrono::steady_clock::now();

                token = sampler->sample(inference->outputPipe);
                pos++;
                reqOutTok++;
                reqForwards++;
                if (!gotFirstTok) {
                    ttftMs = std::chrono::duration<double, std::milli>(tf1 - tReqStart).count();
                    gotFirstTok = true;
                }
                SpecStepStats st{1u, 0u, 0u, 1u, 0u, 0.0,
                    std::chrono::duration<double, std::milli>(tf1 - tf0).count(),
                    executor != nullptr ? (double)executor->getTotalTime(STEP_EXECUTE_OP) / 1000.0 : 0.0,
                    executor != nullptr ? (double)executor->getTotalTime(STEP_SYNC_NODES) / 1000.0 : 0.0,
                    0, 0};
                if (network != nullptr) network->getStats(&st.sentBytes, &st.recvBytes);
                metrics->recordStep(st, pos);
                if (emit(token)) break;
            }
        }
        const double decodeSec = std::chrono::duration<double>(std::chrono::steady_clock::now() - tDecode0).count();
        const double reqDecodeTps = (reqOutTok > 0u && decodeSec > 0.001) ? ((double)reqOutTok / decodeSec) : 0.0;
        metrics->finishRequest(evalPromptTok, startPos, reqOutTok, ttftMs, reqPrefillTps, reqDecodeTps,
            reqForwards, reqDrafted, reqAccepted, pos);
        statePos = pos;

        ChatMessage reply("assistant", buffer);
        if (pos >= header->seqLen) {
            kvTokens.clear();
            kvSnapPos = 0;
        }

        if (params.stream) {
            writeChatCompletionChunk(request, "", true);
        } else {
            Choice choice(reply);

            if (!params.tools.empty()) {
                std::vector<ToolCall> parsedToolCalls;
                json tempJson;
                if (tryFindJsonFragmentAtEnd(buffer, tempJson) &&
                    tryParseToolCallsFromJson(tempJson, parsedToolCalls)) {
                    choice.message.tool_calls = parsedToolCalls;
                    choice.finish_reason = "tool_calls";
                }
            }

            int nCompletionTokens = pos - promptEndPos;
            ChatUsage usage(nPromptTokens, nCompletionTokens, nPromptTokens + nCompletionTokens);
            ChatCompletion completion(choice, usage);
            std::string chatJson = ((json)completion).dump();
            request.writeJson(chatJson);
        }
        printf("🔶\n");
        fflush(stdout);
    }

private:
    InferenceParams parseRequest(HttpRequest& request) {
        InferenceParams params;
        try {
            params = parseInferenceParams(
                request.parsedJson,
                args->temperature,
                args->topp,
                args->seed);
        } catch (const nlohmann::json::exception &e) {
            throw HttpRequestException(e.what());
        }
        sampler->setTemp(params.temperature);
        sampler->setTopp(params.top_p);
        if (params.has_seed)
            sampler->setSeed(params.seed);
        if (!params.tools.empty()) {
            std::string prompt = tryBuildToolsSystemPrompt(params.tools, params.tool_choice);
            ChatMessage toolMessage("system", prompt);
            params.messages.insert(params.messages.begin(), toolMessage);
        }
        return params;
    }
};

void handleCompletionsRequest(HttpRequest& request, ApiServer *api) {
    api->complete(request);
}

void handleModelsRequest(HttpRequest& request, const char* modelPath) {
    Model model(getFileName(modelPath));
    ModelList list(model);
    std::string response = ((json)list).dump();
    request.writeJson(response);
}

static void server(AppInferenceContext *context) {
    TokenizerChatStops stops(context->tokenizer);
    ChatTemplateGenerator templateGenerator(context->args->chatTemplateType, context->tokenizer->chatTemplate, stops.stops[0]);
    EosDetector eosDetector(stops.nStops, context->tokenizer->eosTokenIds.data(), stops.stops, stops.maxStopLength, stops.maxStopLength);
    SpecDrafter drafter(context->inference, context->network, context->header, context->args, context->sampler, context->executor);
    MetricsCollector metrics(context->args, context->header, context->network, &drafter);
    ApiServer api(context->inference, context->tokenizer, context->sampler, context->args, context->header, &eosDetector, &templateGenerator, &drafter, &metrics, context->executor, context->network);

    if (strcmp(context->args->host, "0.0.0.0") == 0 ||
        strcmp(context->args->host, "127.0.0.1") == 0) {
        printf("Server URL: http://localhost:%d/v1/\n", context->args->port);
        printf("Dashboard:  http://localhost:%d/dashboard\n", context->args->port);
    }

    std::vector<Route> routes = {
        {
            "/",
            HttpMethod::METHOD_GET,
            [](HttpRequest &req) { req.writeHtml(DASHBOARD_HTML); }
        },
        {
            "/dashboard",
            HttpMethod::METHOD_GET,
            [](HttpRequest &req) { req.writeHtml(DASHBOARD_HTML); }
        },
        {
            "/api/metrics",
            HttpMethod::METHOD_GET,
            [&metrics](HttpRequest &req) { req.writeJson(metrics.toJson()); }
        },
        {
            "/metrics",
            HttpMethod::METHOD_GET,
            [&metrics](HttpRequest &req) { req.writeText(metrics.toPrometheus(), "text/plain; version=0.0.4; charset=utf-8"); }
        },
        {
            "/health",
            HttpMethod::METHOD_GET,
            [&metrics](HttpRequest &req) {
                nlohmann::json h = {{"status", "ok"}, {"state", metrics.getState()}};
                req.writeJson(h.dump());
            }
        },
        {
            "/v1/chat/completions",
            HttpMethod::METHOD_POST,
            std::bind(&handleCompletionsRequest, std::placeholders::_1, &api)
        },
        {
            "/v1/models",
            HttpMethod::METHOD_GET,
            std::bind(&handleModelsRequest, std::placeholders::_1, context->args->modelPath)
        }
    };

    HttpServer server(context->args->host, context->args->port, routes);
    server.run();
}

#ifdef _WIN32
    #define EXECUTABLE_NAME "dllama-api.exe"
#else
    #define EXECUTABLE_NAME "dllama-api"
#endif

void usage() {
    fprintf(stderr, "Usage: %s {--model <path>} {--tokenizer <path>} [--host <addr>] [--port <p>]\n", EXECUTABLE_NAME);
    fprintf(stderr, "        [--buffer-float-type {f32|f16|q40|q80}]\n");
    fprintf(stderr, "        [--weights-float-type {f32|f16|q40|q80}]\n");
    fprintf(stderr, "        [--max-seq-len <max>]\n");
    fprintf(stderr, "        [--nthreads <n>]\n");
    fprintf(stderr, "        [--workers <ip:port> ...]\n");
    fprintf(stderr, "        [--temperature <temp>]\n");
    fprintf(stderr, "        [--topp <t>]\n");
    fprintf(stderr, "        [--seed <s>]\n");
    fprintf(stderr, "Example:\n");
    fprintf(stderr, "  sudo nice -n -20 ./dllama-api --port 9990 --nthreads 4 \\\n");
    fprintf(stderr, "    --model dllama_model_llama3_2_3b_instruct_q40.m \\\n");
    fprintf(stderr, "    --tokenizer dllama_tokenizer_llama3_2_3b_instruct_q40.t \\\n");
    fprintf(stderr, "    --buffer-float-type q80 --max-seq-len 8192 \\\n");
    fprintf(stderr, "    --workers 10.0.0.2:9998 10.0.0.3:9998 10.0.0.4:9998\n");
    fflush(stderr);
}

int main(int argc, char *argv[]) {
    AppCliArgs args = AppCliArgs::parse(argc, argv, false);
    args.benchmark = true;
    if (args.help) {
        usage();
        return EXIT_SUCCESS;
    }

    initQuants();
    initSockets();

    while (true) {
        try {
            runInferenceApp(&args, server);
        } catch (const NnConnectionSocketException &e) {
            printf("🚨 Connection error: %s\n", e.what());
        } catch (const NnExecutorException &e) {
            printf("🚨 Inference error: %s\n", e.what());
        }

        printf("🔄 Retrying in 3 seconds...\n");
        std::this_thread::sleep_for(std::chrono::seconds(3));
        args.info = false;
    }

    cleanupSockets();
    return EXIT_SUCCESS;
}
