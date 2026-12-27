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
    struct KvSlotMeta {
        std::vector<int> tokens; // exact tokens committed in this slot [0 .. size-1]
        pos_t snapPos = 0;       // prefill-end 2x ring snapshot position (0 = none)
        pos_t yocoSwaMinPos = 0; // lowest pos with valid consumer-layer (20..39) SWA KV
        uint64_t lastUsed = 0;   // monotonic LRU clock
    };
    std::vector<KvSlotMeta> kvSlots;
    int activeKvSlot;
    uint64_t kvLruClock;
    std::mutex inferenceMutex;
    SpecDrafter *drafter;
    MetricsCollector *metrics;
    NnExecutor *executor;
    NnNetwork *network;
    VocabTrie vocabTrie;
    pos_t statePos; // position the model state is at (after the last request)
    int lastReasoningEffort;

public:
    ApiServer(RootLlmInference *inference, Tokenizer *tokenizer, Sampler *sampler, AppCliArgs *args, LlmHeader *header, EosDetector *eosDetector, ChatTemplateGenerator *templateGenerator, SpecDrafter *drafter, MetricsCollector *metrics, NnExecutor *executor, NnNetwork *network) {
        this->drafter = drafter;
        this->metrics = metrics;
        this->executor = executor;
        this->network = network;
        const LlmModel &initModel = resolveLlmModel(header->magic);
        NnUint nSlots = 1u;
        if (initModel.supportsKvSnapshot(header)) {
            const char *se = std::getenv("DLLAMA_KV_CACHE_SLOTS");
            int reqSlots = se != nullptr ? std::atoi(se) : 8;
            nSlots = (NnUint)std::max(1, std::min(32, reqSlots));
        }
        this->kvSlots.resize(nSlots);
        this->activeKvSlot = 0;
        this->kvLruClock = 0;
        this->statePos = 0;
        this->lastReasoningEffort = -2;
        const auto tTrie0 = std::chrono::steady_clock::now();
        this->vocabTrie.build(tokenizer);
        const double trieMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tTrie0).count();
        printf("🔤 Built structured-output VocabTrie (%u vocab, %zu nodes) in %.1f ms\n",
            tokenizer->vocabSize, this->vocabTrie.getNodes().size(), trieMs);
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

        // Compile structured output grammar upfront before mutating KV state or starting stream
        std::unique_ptr<StructuredOutputMatcher> soMatcher;
        if (params.structured_output.enabled()) {
            Grammar soGrammar;
            std::string soErr;
            if (!compileStructuredOutput(params.structured_output, soGrammar, soErr)) {
                json errBody = {{"error", {{"message", "Invalid structured output schema: " + soErr}, {"type", "invalid_request_error"}}}};
                request.writeJson(errBody.dump(), 400);
                return;
            }
            std::vector<int> triggerIds;
            if (params.structured_output.hasExplicitTriggers) {
                triggerIds = params.structured_output.triggerTokenIds;
            } else if (inputPrompt.publicPrompt != nullptr && std::strstr(inputPrompt.publicPrompt, "<think>") != nullptr) {
                // Auto-trigger structured output after </think> when thinking mode is active
                int closeThinkId = -1;
                for (unsigned int tid = 0u; tid < tokenizer->vocabSize; tid++) {
                    if (tokenizer->getVocabLength((int)tid) == 8u && std::memcmp(tokenizer->vocab[tid], "</think>", 8u) == 0) {
                        closeThinkId = (int)tid;
                        break;
                    }
                }
                if (closeThinkId >= 0) {
                    triggerIds.push_back(closeThinkId);
                } else {
                    int tmpToks[16];
                    int nTmp = 0;
                    char closeStr[] = "</think>";
                    tokenizer->encode(closeStr, tmpToks, &nTmp, false, true);
                    for (int k = 0; k < nTmp; k++) triggerIds.push_back(tmpToks[k]);
                }
            }
            soMatcher.reset(new StructuredOutputMatcher(
                soGrammar, &vocabTrie, triggerIds, params.structured_output.boundTokenId));
            printf("🧩 Structured output enabled (type=%d, rules=%zu, triggers=%zu)\n",
                (int)params.structured_output.type, soGrammar.rules.size(), triggerIds.size());
        }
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

        // Multi-slot LRU token-level longest common prefix match across all KV cache slots
        const LlmModel &model = resolveLlmModel(header->magic);
        const NnUint safeWin = model.kvRollbackWindow(header);
        const NnUint align = std::max(1u, model.kvPrefixAlign(header));
        const bool hasSnap = model.supportsKvSnapshot(header);

        int bestSlot = -1;
        pos_t startPos = 0;
        bool needSnapRestore = false;
        for (int s = 0; s < (int)kvSlots.size(); s++) {
            const KvSlotMeta &sm = kvSlots[s];
            const pos_t sLen = (pos_t)sm.tokens.size();
            if (sLen == 0) continue;
            pos_t lcp = 0;
            while (lcp < sLen && lcp < promptEndPos && sm.tokens[lcp] == promptTokens[lcp])
                lcp++;
            if (lcp == 0) continue;
            pos_t candPos = 0;
            bool candSnap = false;
            const pos_t lLive = (lcp == sLen) ? lcp : ((lcp / align) * align);
            if (lLive > 0 && (sLen - lLive) <= safeWin && lLive >= sm.yocoSwaMinPos) {
                candPos = lLive;
                candSnap = false;
            } else if (hasSnap && sm.snapPos > 0) {
                pos_t lSnap = std::min(lcp, sm.snapPos);
                lSnap = (lSnap / align) * align;
                if (lSnap > 0 && (sm.snapPos - lSnap) <= safeWin && lSnap >= sm.yocoSwaMinPos) {
                    candPos = lSnap;
                    candSnap = true;
                }
            }
            if (candPos > startPos || (candPos == startPos && candPos > 0 && s == activeKvSlot)) {
                startPos = candPos;
                needSnapRestore = candSnap;
                bestSlot = s;
            }
        }

        // On cold miss (or trivial <= 4 token template header match while empty/LRU slot exists), pick empty or LRU victim
        const bool meaningfulHit = (bestSlot >= 0 && startPos > 4u);
        if (!meaningfulHit) {
            if (kvSlots.size() > 1u) {
                int victim = 0;
                uint64_t bestAge = UINT64_MAX;
                for (int s = 0; s < (int)kvSlots.size(); s++) {
                    if (kvSlots[s].tokens.empty()) { victim = s; break; }
                    if (kvSlots[s].lastUsed < bestAge) { bestAge = kvSlots[s].lastUsed; victim = s; }
                }
                bestSlot = victim;
                startPos = 0;
                needSnapRestore = false;
            } else {
                bestSlot = 0;
            }
        }

        const int prevActiveSlot = activeKvSlot;
        const bool switchedSlot = (bestSlot != prevActiveSlot);
        if (drafter->hasPendingTreeCommit())
            drafter->clearPendingTreeCommit();

        // Synchronize KV slot state across root + all workers (save old active slot, load bestSlot / restore ring snapshot)
        if (hasSnap) {
            if (switchedSlot) {
                const NnUint saveId = (prevActiveSlot >= 0 && !kvSlots[prevActiveSlot].tokens.empty())
                    ? (NnUint)prevActiveSlot : UINT_MAX;
                const NnUint saveLen = (saveId != UINT_MAX) ? (NnUint)kvSlots[prevActiveSlot].tokens.size() : 0u;
                const NnUint loadId = (startPos > 0) ? (NnUint)bestSlot : UINT_MAX;
                const NnUint flags = needSnapRestore ? DSV4_KV_SLOT_FLAG_LOAD_SNAP : 0u;
                inference->syncKvSlot(saveId, saveLen, loadId, flags, (NnUint)bestSlot);
                activeKvSlot = bestSlot;
            } else if (needSnapRestore) {
                inference->syncKvSlot(UINT_MAX, 0u, UINT_MAX, DSV4_KV_SLOT_FLAG_LOAD_SNAP, (NnUint)bestSlot);
            }
        } else {
            activeKvSlot = bestSlot;
        }

        KvSlotMeta &curSlot = kvSlots[activeKvSlot];
        std::vector<int> &kvTokens = curSlot.tokens;
        curSlot.lastUsed = ++kvLruClock;

        bool cacheHit = (startPos > 0);
        metrics->beginPrefill(startPos, cacheHit);
        if (cacheHit) {
            printf("⚡ KV slot #%d reuse: %u / %d tokens (%s%s, delta=%d)\n",
                activeKvSlot, startPos, nPromptTokens, needSnapRestore ? "snapshot" : "live",
                switchedSlot ? ", switched" : "", (int)(promptEndPos - startPos));
        } else {
            printf("🔹[slot #%d]\033[34m%s", activeKvSlot, inputPrompt.content);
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

        struct SoGuard {
            SpecDrafter *d;
            explicit SoGuard(SpecDrafter *dr, StructuredOutputMatcher *m) : d(dr) { if (d != nullptr) d->setStructuredOutput(m); }
            ~SoGuard() { if (d != nullptr) d->setStructuredOutput(nullptr); }
        } soGuard(drafter, soMatcher.get());

        if (drafter->enabled()) {
            drafter->hist.assign(promptTokens, promptTokens + nPromptTokens);
        }

        kvTokens.resize(startPos);
        if (curSlot.snapPos > startPos) curSlot.snapPos = 0;
        if (startPos == 0) curSlot.yocoSwaMinPos = 0;

        static const bool profPhases = []() {
            const char *v = std::getenv("DLLAMA_PROFILE_PHASES");
            return v != nullptr && v[0] != 0 && v[0] != '0';
        }();
        NnUint pos = startPos;
        int token = promptTokens[startPos];
        NnUint prefillForwards = 0u;
        if (profPhases) {
            if (executor != nullptr) executor->resetStepTimes();
            nnResetSyncProfile();
            dsv4ResetMoeStats();
        }
        const auto tPrefill0 = std::chrono::steady_clock::now();
        static const NnUint moePfMinTok = []() -> NnUint {
            const char *v = std::getenv("DLLAMA_MOE_PF_MIN_TOK");
            return (v != nullptr && v[0] != 0) ? (NnUint)std::strtoul(v, nullptr, 10) : 512u;
        }();
        const NnUint evalPromptTokPreview = (promptEndPos > startPos) ? (promptEndPos - startPos) : 0u;
        NnUint yocoKeep = 0u;
        {
            const char *yp = std::getenv("DLLAMA_YOCO_KEEP_FILE");
            if (yp == nullptr || yp[0] == 0) yp = "/tmp/yoco_keep.txt";
            FILE *yf = std::fopen(yp, "r");
            if (yf != nullptr) {
                unsigned int k = 0u;
                if (std::fscanf(yf, "%u", &k) == 1) yocoKeep = k;
                std::fclose(yf);
            } else {
                const char *ye = std::getenv("DLLAMA_YOCO_KEEP_TOKENS");
                if (ye != nullptr && ye[0] != 0) yocoKeep = (NnUint)std::strtoul(ye, nullptr, 10);
            }
        }
        const bool useYoco = (yocoKeep > 0u && inference->hasYocoPrefill() && evalPromptTokPreview > yocoKeep);
        const NnUint yocoSplitPos = useYoco ? (promptEndPos - yocoKeep) : startPos;
        const NnUint inheritedYocoMin = (startPos > 0) ? (NnUint)curSlot.yocoSwaMinPos : 0u;
        const NnUint effectiveYocoMin = useYoco ? yocoSplitPos : inheritedYocoMin;
        NnUint yocoEncFwds = 0u, yocoFullFwds = 0u;

        inference->setMoePrefill(evalPromptTokPreview >= moePfMinTok);
        inference->setYocoSwaMinPos(inheritedYocoMin);
        for (NnUint i = startPos; ;) {
            long remainingTokens = (long)promptEndPos - (long)pos;
            if (remainingTokens <= 0)
                break;

            const bool inYocoEnc = (useYoco && pos < yocoSplitPos);
            const NnUint phaseEnd = inYocoEnc ? yocoSplitPos : promptEndPos;
            const long phaseRem = (long)phaseEnd - (long)pos;
            NnUint batchSize = (NnUint)phaseRem < args->nBatches
                ? (NnUint)phaseRem
                : args->nBatches;

            inference->setProgram(inYocoEnc ? LLM_PROGRAM_YOCO_PREFILL : 0u);
            inference->setYocoSwaMinPos(inYocoEnc ? 0u : effectiveYocoMin);
            inference->setBatchSize(batchSize);
            inference->setPosition(pos);
            for (NnUint j = 0; j < batchSize; j++) {
                inference->setToken(j, promptTokens[i + j]);
                kvTokens.push_back(promptTokens[i + j]);
            }

            inference->forward();
            prefillForwards++;
            if (inYocoEnc) yocoEncFwds++; else yocoFullFwds++;

            i += batchSize;
            pos += batchSize;
            token = promptTokens[i];
        }
        inference->setProgram(0u);
        inference->setYocoSwaMinPos(effectiveYocoMin);
        curSlot.yocoSwaMinPos = (pos_t)effectiveYocoMin;
        inference->setMoePrefill(false);
        if (hasSnap && promptEndPos > 0) {
            inference->syncKvSlot(UINT_MAX, 0u, UINT_MAX, DSV4_KV_SLOT_FLAG_SAVE_SNAP, (NnUint)activeKvSlot);
            curSlot.snapPos = promptEndPos;
        }
        const auto tPrefill1 = std::chrono::steady_clock::now();
        const double prefillMs = std::chrono::duration<double, std::milli>(tPrefill1 - tPrefill0).count();
        const NnUint evalPromptTok = promptEndPos - startPos;
        const double reqPrefillTps = (evalPromptTok > 0u && prefillMs > 0.01) ? ((double)evalPromptTok / (prefillMs / 1000.0)) : 0.0;
        if (profPhases && prefillForwards > 0u) {
            printf("\n📊 [PROFILE PREFILL] evalTok=%u cachedTok=%u fwds=%u (yoco=%u/%u keep=%u) wallMs=%.2f (%.2f tok/s, %.2f ms/fwd) | moeAvgK=%.2f [%s]\n",
                evalPromptTok, startPos, prefillForwards, yocoEncFwds, yocoFullFwds, useYoco ? yocoKeep : 0u, prefillMs, reqPrefillTps, prefillMs / prefillForwards, dsv4GetMoeAvgK(), gDsv4MoeModeDesc);
            if (gDsv4MoeTopP < 0.9999f) dsv4PrintMoeLayerStats("PREFILL");
            if (executor != nullptr) executor->printStepTimes(prefillForwards);
            nnDumpSyncProfile("PREFILL", prefillForwards);
            fflush(stdout);
        }
        metrics->finishPrefill(evalPromptTok, prefillMs, pos);
        const auto tDecode0 = std::chrono::steady_clock::now();
        double profDraftMs = 0.0, profVerifyMs = 0.0, profVerifyCompMs = 0.0, profVerifySyncMs = 0.0;
        NnUint profRowsHist[32] = {0};
        NnUint profDraftSteps = 0u;
        if (profPhases) {
            if (executor != nullptr) executor->resetStepTimes();
            nnResetSyncProfile();
            dsv4ResetMoeStats();
        }
        double ttftMs = prefillMs;
        bool gotFirstTok = false;
        NnUint reqOutTok = 0u, reqForwards = 0u, reqDrafted = 0u, reqAccepted = 0u;

        inference->setBatchSize(1);
        tokenizer->resetDecoder();
        eosDetector->reset();

        bool thinkPenaltyReset = false;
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
            if (sampler->hasPenalties()) {
                sampler->recordGeneratedToken(nextToken);
                if (!thinkPenaltyReset && buffer.find("</think>") != std::string::npos) {
                    sampler->resetPenaltyHistory();
                    thinkPenaltyReset = true;
                }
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
                if (profPhases) {
                    profDraftMs += st.draftMs;
                    profVerifyMs += st.verifyMs;
                    profVerifyCompMs += st.computeMs;
                    profVerifySyncMs += st.syncMs;
                    profDraftSteps += st.draftSteps;
                    if (st.batchRows < 32u) profRowsHist[st.batchRows]++;
                }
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

                if (soMatcher != nullptr && soMatcher->isConstrained() && !soMatcher->isFinished()) {
                    const unsigned int nNodes = (network != nullptr) ? (unsigned int)(network->nSockets + 1) : 1u;
                    const bool cLogits = logitsArgmaxEnabled() && network != nullptr;
                    const unsigned int tkLogits = (!cLogits && network != nullptr) ? logitsTopKCount() : 0u;
                    token = soMatcher->sampleToken(
                        inference->outputPipe, nNodes, tkLogits, cLogits, sampler, sampler->getTemp() <= 0.0f);
                } else {
                    token = sampler->sample(inference->outputPipe);
                }
                if (soMatcher != nullptr) soMatcher->acceptToken(token);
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
        if (profPhases && reqForwards > 0u) {
            const double decMs = decodeSec * 1000.0;
            const double otherMs = std::max(0.0, decMs - profDraftMs - profVerifyMs);
            printf("\n📊 [PROFILE DECODE] outTok=%u fwds=%u endPos=%u wallMs=%.2f (%.2f tok/s, %.2f tok/fwd) | "
                   "draftMs=%.2f (steps=%u) verifyMs=%.2f (comp=%.2f sync=%.2f) otherMs=%.2f | rowsHist:",
                reqOutTok, reqForwards, pos, decMs, reqDecodeTps, (double)reqOutTok / reqForwards,
                profDraftMs, profDraftSteps, profVerifyMs, profVerifyCompMs, profVerifySyncMs, otherMs);
            for (NnUint r = 0u; r < 32u; r++) if (profRowsHist[r] > 0u) printf(" r%u=%u", r, profRowsHist[r]);
            printf(" | moeAvgK=%.2f [%s]\n", dsv4GetMoeAvgK(), (gDsv4MoeTopP >= 0.9999f && gDsv4MoeModeDesc[0] == 'p' && gDsv4MoeModeDesc[1] == 'f') ? "off(pf-only)" : gDsv4MoeModeDesc);
            if (gDsv4MoeTopP < 0.9999f) dsv4PrintMoeLayerStats("DECODE");
            if (executor != nullptr) executor->printStepTimes(reqForwards);
            nnDumpSyncProfile("DECODE", reqForwards);
            fflush(stdout);
        }
        metrics->finishRequest(evalPromptTok, startPos, reqOutTok, ttftMs, reqPrefillTps, reqDecodeTps,
            reqForwards, reqDrafted, reqAccepted, pos);
        statePos = pos;

        ChatMessage reply("assistant", buffer);
        curSlot.lastUsed = ++kvLruClock;
        if (pos >= header->seqLen) {
            kvTokens.clear();
            curSlot.snapPos = 0;
            curSlot.yocoSwaMinPos = 0;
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
                args->seed,
                args->minp,
                args->presencePenalty,
                args->frequencyPenalty);
        } catch (const nlohmann::json::exception &e) {
            throw HttpRequestException(e.what());
        }
        sampler->setTemp(params.temperature);
        sampler->setTopp(params.top_p);
        sampler->setMinp(params.min_p);
        sampler->setPenalties(params.presence_penalty, params.frequency_penalty);
        sampler->resetPenaltyHistory();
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

void handleModelsRequest(HttpRequest& request, const char* modelPath, NnUint seqLen, NnUint origSeqLen) {
    nlohmann::json item = {
        {"id", getFileName(modelPath)},
        {"object", "model"},
        {"created", 0},
        {"owned_by", "user"},
        {"max_model_len", seqLen},
        {"context_length", seqLen},
        {"meta", {
            {"n_ctx", seqLen},
            {"n_ctx_train", origSeqLen > 0u ? origSeqLen : seqLen}
        }}
    };
    nlohmann::json resp = {
        {"object", "list"},
        {"data", nlohmann::json::array({item})}
    };
    request.writeJson(resp.dump());
}

static void server(AppInferenceContext *context) {
    TokenizerChatStops stops(context->tokenizer);
    ChatTemplateGenerator templateGenerator(context->args->chatTemplateType, context->tokenizer->chatTemplate, stops.stops[0]);
    EosDetector eosDetector(stops.nStops, context->tokenizer->eosTokenIds.data(), stops.stops, stops.maxStopLength, stops.maxStopLength);
    SpecDrafter drafter(context->inference, context->network, context->header, context->args, context->sampler, context->executor);
    MetricsCollector metrics(context->args, context->header, context->network, &drafter);
    ApiServer api(context->inference, context->tokenizer, context->sampler, context->args, context->header, &eosDetector, &templateGenerator, &drafter, &metrics, context->executor, context->network);

    const char *webDashEnv = std::getenv("DLLAMA_WEB_DASHBOARD");
    const bool enableWebDash = (webDashEnv != nullptr && webDashEnv[0] == '1');
    if (strcmp(context->args->host, "0.0.0.0") == 0 ||
        strcmp(context->args->host, "127.0.0.1") == 0) {
        printf("Server URL: http://localhost:%d/v1/\n", context->args->port);
        if (enableWebDash)
            printf("Dashboard:  http://localhost:%d/dashboard\n", context->args->port);
    }

    std::vector<Route> routes = {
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
            "/api/metrics",
            HttpMethod::METHOD_GET,
            [&metrics](HttpRequest &req) { req.writeJson(metrics.toJson()); }
        },
        {
            "/props",
            HttpMethod::METHOD_GET,
            [context](HttpRequest &req) {
                nlohmann::json props = {
                    {"default_generation_settings", {{"n_ctx", context->header->seqLen}}}
                };
                req.writeJson(props.dump());
            }
        },
        {
            "/v1/models",
            HttpMethod::METHOD_GET,
            std::bind(&handleModelsRequest, std::placeholders::_1, context->args->modelPath,
                context->header->seqLen, context->header->origSeqLen)
        }
    };

    if (enableWebDash) {
        routes.push_back({"/", HttpMethod::METHOD_GET, [](HttpRequest &req) { req.writeHtml(DASHBOARD_HTML); }});
        routes.push_back({"/dashboard", HttpMethod::METHOD_GET, [](HttpRequest &req) { req.writeHtml(DASHBOARD_HTML); }});
    }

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
    fprintf(stderr, "        [--minp <p>]\n");
    fprintf(stderr, "        [--presence-penalty <p>]\n");
    fprintf(stderr, "        [--frequency-penalty <p>]\n");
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
