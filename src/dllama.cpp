#include <cstdlib>
#include "nn/nn-core.hpp"
#include "nn/nn-config-builder.hpp"
#include "nn/nn-cpu.hpp"
#include "nn/nn-cpu-ops.hpp"
#include "nn/nn-network.hpp"
#include "nn/nn-executor.hpp"
#include "graphs/graph.hpp"
#include "tokenizer.hpp"
#include "app.hpp"
#include <stdexcept>
#include <cmath>
#include <string>
#include <vector>
#include <algorithm>
#include <chrono>
#if defined(__AVX2__)
#include <immintrin.h>
#endif

static void inference(AppInferenceContext *context) {
    if (context->args->prompt == nullptr)
        throw std::runtime_error("Prompt is required");
    if (context->args->steps == 0)
        throw std::runtime_error("Number of steps is required");

    std::vector<int> inputTokensVec(std::strlen(context->args->prompt) + 3);
    int *inputTokens = inputTokensVec.data();

    NnUint pos = 0;
    int nInputTokens;
    context->tokenizer->encode(context->args->prompt, inputTokens, &nInputTokens, true, true);

    if (nInputTokens > context->header->seqLen)
        throw std::runtime_error("The number of prompt tokens is greater than the sequence length");
    if (nInputTokens > context->args->steps)
        throw std::runtime_error("The number of prompt tokens is greater than the number of steps");

    NnSize sentBytes = 0;
    NnSize recvBytes = 0;
    NnUint evalTotalTime = 0;
    NnUint predTotalTime = 0;

    int token = inputTokens[pos];
    printf("%s\n", context->args->prompt);
    for (;;) {
        long remainingTokens = nInputTokens - 1 - (long)pos;
        if (remainingTokens <= 0)
            break;
        NnUint batchSize = remainingTokens < context->args->nBatches
            ? remainingTokens
            : context->args->nBatches;

        context->inference->setBatchSize(batchSize);
        context->inference->setPosition(pos);
        for (NnUint i = 0; i < batchSize; i++)
            context->inference->setToken(i, inputTokens[pos + i]);

        context->inference->forward();

        pos += batchSize;
        token = inputTokens[pos];

        if (context->network != nullptr)
            context->network->getStats(&sentBytes, &recvBytes);

        NnUint evalTime = context->executor->getTotalTime(STEP_EXECUTE_OP);
        NnUint syncTime = context->executor->getTotalTime(STEP_SYNC_NODES);
        printf("🔷️ Eval%5u ms Sync%5u ms | Sent%6zu kB Recv%6zu kB | (%d tokens)\n",
            evalTime / 1000,
            syncTime / 1000,
            sentBytes / 1024,
            recvBytes / 1024,
            batchSize);
        evalTotalTime += evalTime + syncTime;
    }

    fflush(stdout);

    context->inference->setBatchSize(1);
    context->tokenizer->resetDecoder();

    const NnUint maxPos = std::min(context->header->seqLen, context->args->steps);
    const bool quietPred = std::getenv("DLLAMA_QUIET") != nullptr && std::getenv("DLLAMA_QUIET")[0] == '1';
    const char *textOutPath = std::getenv("DLLAMA_TEXT_OUT");
    FILE *textOut = textOutPath != nullptr && textOutPath[0] != 0 ? fopen(textOutPath, "wb") : nullptr;
    const auto predWallStart = std::chrono::steady_clock::now();
    if (logitsArgmaxEnabled() && context->args->temperature != 0.0f)
        throw std::runtime_error("DLLAMA_ARGMAX_LOGITS=1 requires --temperature 0");
    if (logitsArgmaxEnabled() && context->args->specDraft == 0u)
        context->args->specDraft = 0u; // plain greedy path below also uses the compact argmax
    const LlmModel &model = resolveLlmModel(context->header->magic);
    const NnUint modelMaxDraft = model.maxSpecDraft();
    if (context->args->specDraft > 0u && modelMaxDraft == 0u) {
        printf("⚠️ Speculative drafting is off: the recurrent state of this model cannot be rolled back\n");
        context->args->specDraft = 0u;
    } else if (context->args->specDraft > modelMaxDraft) {
        context->args->specDraft = modelMaxDraft;
        printf("⚠️ Speculative drafting limited to %u tokens for this model\n", context->args->specDraft);
    }
    if (context->args->specDraft > 0u || (logitsArgmaxEnabled() && context->args->temperature == 0.0f) ||
        (logitsTopKCount() > 0u && context->args->temperature == 0.0f)) {
        // Speculative decoding (greedy or sampled): propose tokens (lookup / MTP), verify in one batch.
        // occurrence of the last n tokens, verify them in one batch, keep the prefix the model agrees with.
        const NnUint vocab = context->header->vocabSize;
        std::vector<int> hist(inputTokens, inputTokens + nInputTokens); // hist[i] = token at position i
        NnUint nForwards = 0u, nDrafted = 0u, nAccepted = 0u;
        // the model's own draft block (Qwen4 MTP), used when the prompt lookup finds nothing
        NnUint mtpDraft = 0u, nMtpDrafted = 0u, nMtpAccepted = 0u;
        bool isDspark = false;
        NnUint dsparkBlockSize = 0u, dsparkNoiseToken = 0u;
        if (model.hasDraftBlock(context->header)) {
            const char *env = std::getenv("DLLAMA_MTP_DRAFT");
            mtpDraft = env != nullptr ? (NnUint)std::atoi(env) : context->args->specDraft;
            mtpDraft = std::min(mtpDraft, context->args->specDraft);
            isDspark = model.isDspark(context->header);
            if (isDspark) {
                dsparkBlockSize = model.dsparkBlockSize(context->header);
                dsparkNoiseToken = model.dsparkNoiseTokenId(context->header);
            }
        }
        const float dsparkMinConf = std::getenv("DLLAMA_DSPARK_CONF") ? (float)std::atof(std::getenv("DLLAMA_DSPARK_CONF")) : 0.0f;
        std::vector<int> draft;
        const bool compactLogits = (logitsArgmaxEnabled() || logitsTopKCount() > 0u) && context->network != nullptr;
        const NnUint topKLogits = (!logitsArgmaxEnabled() && context->network != nullptr) ? logitsTopKCount() : 0u;
        const bool isGreedy = context->args->temperature == 0.0f;
        const NnUint nNodes = context->network != nullptr ? context->network->nSockets + 1u : 1u;
        float argmaxMargin = 0.0f; // best logit minus second best of the last argmax() call
        auto argmax = [&](NnUint row) {
            const float *l = context->inference->outputPipe + (NnSize)row * vocab;
            // workers sent (best value, global index, second best value) at the start of their slices
            const NnUint scanLen = compactLogits ? vocab / nNodes : vocab;
            NnUint best = 0u;
            float bestValue = l[0];
            float second = -1e30f;
            NnUint i = 0u;
#if defined(__AVX2__)
            if (scanLen >= 16u) {
                __m256 vmax = _mm256_loadu_ps(l);
                __m256i vidx = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
                const __m256i vstep = _mm256_set1_epi32(8);
                __m256i vcur = vidx;
                for (i = 8u; i + 8u <= scanLen; i += 8u) {
                    vcur = _mm256_add_epi32(vcur, vstep);
                    const __m256 v = _mm256_loadu_ps(l + i);
                    const __m256 cmp = _mm256_cmp_ps(v, vmax, _CMP_GT_OQ);
                    vmax = _mm256_blendv_ps(vmax, v, cmp);
                    vidx = _mm256_blendv_epi8(vidx, vcur, _mm256_castps_si256(cmp));
                }
                float vals[8]; int idxs[8];
                _mm256_storeu_ps(vals, vmax);
                _mm256_storeu_si256((__m256i *)idxs, vidx);
                bestValue = vals[0]; best = (NnUint)idxs[0];
                for (int t = 1; t < 8; t++) {
                    if (vals[t] > bestValue) { second = bestValue; bestValue = vals[t]; best = (NnUint)idxs[t]; }
                    else if (vals[t] > second) { second = vals[t]; }
                }
            }
#endif
            for (; i < scanLen; i++) {
                if (l[i] > bestValue) { second = bestValue; bestValue = l[i]; best = i; }
                else if (l[i] > second && i != best) { second = l[i]; }
            }
            if (compactLogits) {
                for (NnUint w = 1u; w < nNodes; w++) {
                    const float v = l[w * scanLen], idx = l[w * scanLen + 1u], s2 = l[w * scanLen + 2u];
                    if (v > bestValue) {
                        second = std::max(bestValue, std::max(second, s2));
                        bestValue = v;
                        best = (NnUint)idx;
                    } else {
                        second = std::max(second, v);
                    }
                }
            }
            argmaxMargin = bestValue - second;
            return (int)best;
        };
        auto pick = [&](NnUint row) -> int {
            if (isGreedy)
                return argmax(row);
            float *rowLogits = context->inference->outputPipe + (NnSize)row * vocab;
            if (topKLogits > 0u)
                return context->sampler->sampleDistributedTopK(rowLogits, nNodes, topKLogits);
            return context->sampler->sample(rowLogits);
        };
        // a draft token is kept only when the draft block is this sure of it (logit gap to the runner-up)
        const float mtpMinMargin = std::getenv("DLLAMA_MTP_MARGIN") ? (float)std::atof(std::getenv("DLLAMA_MTP_MARGIN")) : 1.5f;
        std::vector<float> draftMargins;
        // time per forward by number of rows, and per draft step
        unsigned long long batchTime[9] = {0}, draftStepTime = 0u;
        NnUint batchCount[9] = {0}, nDraftSteps = 0u;
        while (pos < maxPos) {
            draft.clear();
            const NnUint maxDraft = std::min(std::min(context->args->specDraft, context->args->nBatches - 1u),
                maxPos - pos - 1u);
            static const int minMatch = std::getenv("DLLAMA_SPEC_MIN_MATCH") ? std::atoi(std::getenv("DLLAMA_SPEC_MIN_MATCH")) : 2;
            static const int maxMatch = std::getenv("DLLAMA_SPEC_MAX_MATCH") ? std::atoi(std::getenv("DLLAMA_SPEC_MAX_MATCH")) : 4;
            for (int n = maxMatch; n >= minMatch && draft.empty() && maxDraft > 0u; n--) {
                const long len = (long)hist.size();
                if (len < n + 1) continue;
                for (long i = len - n - 1; i >= 0; i--) {
                    bool match = true;
                    for (int j = 0; j < n && match; j++)
                        match = hist[i + j] == hist[len - n + j];
                    if (!match) continue;
                    for (long j = i + n; j < len && draft.size() < maxDraft; j++)
                        draft.push_back(hist[j]);
                    break;
                }
            }
            NnUint draftExecTime = 0u, draftSyncTime = 0u;
            bool fromMtp = false;
            draftMargins.clear();
            if (isDspark && mtpDraft > 0u && maxDraft > 0u) {
                const std::vector<int> lookup(draft);
                draft.clear();
                const NnUint avail = (pos < context->header->seqLen) ? (context->header->seqLen - pos) : 0u;
                const NnUint blockRun = std::min(dsparkBlockSize, std::min(context->args->nBatches, avail));
                const NnUint nSteps = std::min(std::min(mtpDraft, maxDraft), blockRun);
                if (blockRun > 0u && nSteps > 0u) {
                    context->inference->setProgram(1u);
                    context->inference->setBatchSize(blockRun);
                    context->inference->setPosition(pos);
                    context->inference->setToken(0u, token);
                    for (NnUint b = 1u; b < blockRun; b++)
                        context->inference->setToken(b, dsparkNoiseToken);
                    context->inference->forward();
                    draftExecTime += context->executor->getTotalTime(STEP_EXECUTE_OP);
                    draftSyncTime += context->executor->getTotalTime(STEP_SYNC_NODES);
                    nDraftSteps++;
                    context->inference->setProgram(2u);
                    context->inference->setBatchSize(1u);
                    int prevTok = token;
                    for (NnUint i = 0u; i < nSteps; i++) {
                        context->inference->setPosition(i);
                        context->inference->setToken(0u, prevTok);
                        context->inference->forward();
                        draftExecTime += context->executor->getTotalTime(STEP_EXECUTE_OP);
                        draftSyncTime += context->executor->getTotalTime(STEP_SYNC_NODES);
                        const float conf = (context->inference->dsparkConfPipe != nullptr) ? context->inference->dsparkConfPipe[0] : 1.0f;
                        prevTok = argmax(0u);
                        if (i == 0u && !lookup.empty() && lookup[0] == prevTok && lookup.size() >= nSteps) {
                            draft = lookup;
                            break;
                        }
                        if (dsparkMinConf > 0.0f && conf < dsparkMinConf)
                            break;
                        draft.push_back(prevTok);
                        draftMargins.push_back(conf);
                    }
                    context->inference->setProgram(0u);
                    fromMtp = draft.size() == draftMargins.size();
                    if (fromMtp) nMtpDrafted += draft.size();
                }
            } else if (mtpDraft > 0u && maxDraft > 0u) {
                // Step i runs at position pos + i: it reads the residual of the position before and token i.
                // A lookup draft is kept only if the draft block predicts the same first token.
                const std::vector<int> lookup(draft);
                draft.clear();
                int draftInput = token;
                context->inference->setProgram(1u);
                context->inference->setBatchSize(1u);
                for (NnUint i = 0; i < std::min(mtpDraft, maxDraft); i++) {
                    context->inference->setPosition(pos + i);
                    context->inference->setToken(0, draftInput);
                    context->inference->forward();
                    draftExecTime += context->executor->getTotalTime(STEP_EXECUTE_OP);
                    draftSyncTime += context->executor->getTotalTime(STEP_SYNC_NODES);
                    nDraftSteps++;
                    draftInput = argmax(0u);
                    if (i == 0u && !lookup.empty() && lookup[0] == draftInput) {
                        draft = lookup;
                        break;
                    }
                    if (argmaxMargin < mtpMinMargin)
                        break;
                    draft.push_back(draftInput);
                    draftMargins.push_back(argmaxMargin);
                }
                context->inference->setProgram(0u);
                fromMtp = draft.size() == draftMargins.size();
                if (fromMtp) nMtpDrafted += draft.size();
            }
            const NnUint batch = 1u + (NnUint)draft.size();
            context->inference->setBatchSize(batch);
            context->inference->setPosition(pos);
            context->inference->setToken(0, token);
            for (NnUint i = 0; i < draft.size(); i++)
                context->inference->setToken(i + 1u, draft[i]);
            context->inference->forward();
            nForwards++;
            nDrafted += draft.size();

            if (std::getenv("DLLAMA_SPEC_DEBUG")) {
                printf("[spec] pos %u batch %u in:", pos, batch);
                printf(" %d", token);
                for (int d : draft) printf(" %d", d);
                printf(" | argmax:");
                for (NnUint r = 0; r < batch; r++) printf(" %d", argmax(r));
                printf("\n");
            }
            if (std::getenv("DLLAMA_SPEC_CHECK") && batch > 1u) {
                const int batchRow0 = argmax(0u);
                std::vector<int> rows(batch);
                for (NnUint r = 0; r < batch; r++) rows[r] = argmax(r);
                context->inference->setBatchSize(1u);
                context->inference->setPosition(pos);
                context->inference->setToken(0, token);
                context->inference->forward();
                const int single = argmax(0u);
                printf("[check] pos %u batch %u: batch row0 %d, single %d %s\n", pos, batch, batchRow0, single, batchRow0 == single ? "ok" : "MISMATCH");
                // restore the batch result so verification below uses it
                context->inference->setBatchSize(batch);
                context->inference->setPosition(pos);
                context->inference->setToken(0, token);
                for (NnUint i = 0; i < draft.size(); i++)
                    context->inference->setToken(i + 1u, draft[i]);
                context->inference->forward();
            }
            std::string text;
            NnUint a = 0u;
            int next = pick(0u);
            for (;;) {
                char *piece = context->tokenizer->decode(next);
                text += piece == nullptr ? "~" : piece;
                if (a < draft.size() && draft[a] == next) {
                    a++;
                    next = pick(a);
                    continue;
                }
                break;
            }
            nAccepted += a;
            if (fromMtp) nMtpAccepted += a;
            if (fromMtp && std::getenv("DLLAMA_SPEC_DEBUG"))
                for (NnUint i = 0; i < draft.size() && i <= a; i++)
                    printf("[mtp] step %u margin %.2f %s\n", i, draftMargins[i], i < a ? "ok" : "miss");
            for (NnUint i = 0; i < a; i++)
                hist.push_back(draft[i]);
            hist.push_back(next);
            pos += a + 1u;
            token = next;

            if (context->network != nullptr)
                context->network->getStats(&sentBytes, &recvBytes);
            NnUint predTime = context->executor->getTotalTime(STEP_EXECUTE_OP);
            NnUint syncTime = context->executor->getTotalTime(STEP_SYNC_NODES);
            batchTime[std::min(batch, 8u)] += predTime + syncTime;
            batchCount[std::min(batch, 8u)]++;
            draftStepTime += draftExecTime + draftSyncTime;
            predTime += draftExecTime;
            syncTime += draftSyncTime;
            if (textOut != nullptr) { fwrite(text.data(), 1, text.size(), textOut); fputc('\n', textOut); }
            if (!quietPred) {
                printf("🔶 Pred%5u ms Sync%5u ms | Sent%6zu kB Recv%6zu kB | %s\n",
                    predTime / 1000, syncTime / 1000, sentBytes / 1024, recvBytes / 1024, text.c_str());
                fflush(stdout);
            }
            predTotalTime += predTime + syncTime;
        }
        if (pos > maxPos) pos = maxPos;
        printf("\nSpeculative: %u forwards, %u drafted, %u accepted (%.1f%%), %.2f tokens per forward\n",
            nForwards, nDrafted, nAccepted, nDrafted ? 100.0 * nAccepted / nDrafted : 0.0,
            nForwards ? (double)(pos - (nInputTokens - 1)) / nForwards : 0.0);
        if (mtpDraft > 0u)
            printf("Draft block: %u drafted, %u accepted (%.1f%%), %u steps of %.1f ms\n",
                nMtpDrafted, nMtpAccepted, nMtpDrafted ? 100.0 * nMtpAccepted / nMtpDrafted : 0.0,
                nDraftSteps, nDraftSteps ? draftStepTime / 1000.0 / nDraftSteps : 0.0);
        printf("Forwards by rows:");
        for (NnUint b = 1u; b < 9u; b++)
            if (batchCount[b] > 0u)
                printf(" %u: %u x %.1f ms,", b, batchCount[b], batchTime[b] / 1000.0 / batchCount[b]);
        printf("\n");
    }
    for (; pos < maxPos; pos++) {
        context->inference->setPosition(pos);
        context->inference->setToken(0, token);
        context->inference->forward();

        if (context->network != nullptr && logitsTopKCount() > 0u)
            token = context->sampler->sampleDistributedTopK(context->inference->outputPipe, context->network->nSockets + 1u, logitsTopKCount());
        else
            token = context->sampler->sample(context->inference->outputPipe);

        char *piece = context->tokenizer->decode(token);

        if (context->network != nullptr)
            context->network->getStats(&sentBytes, &recvBytes);

        NnUint predTime = context->executor->getTotalTime(STEP_EXECUTE_OP);
        NnUint syncTime = context->executor->getTotalTime(STEP_SYNC_NODES);
        if (textOut != nullptr) { const char *pp = piece == nullptr ? "~" : piece; fwrite(pp, 1, std::strlen(pp), textOut); fputc('\n', textOut); }
        if (!quietPred) {
            printf("🔶 Pred%5u ms Sync%5u ms | Sent%6zu kB Recv%6zu kB | %s\n",
                predTime / 1000,
                syncTime / 1000,
                sentBytes / 1024,
                recvBytes / 1024,
                piece == nullptr ? "~" : piece);
            fflush(stdout);
        }
        predTotalTime += predTime + syncTime;
    }

    NnUint nEvalTokens = nInputTokens - 1;
    NnUint nPredTokens = pos - nEvalTokens;
    float evalTotalTimeMs = evalTotalTime / 1000.0;
    if (std::getenv("DLLAMA_ROOT_STATS") && nPredTokens > 0)
        context->executor->printStepTimes(nPredTokens + nEvalTokens); // us per forward, prompt included
    float predTotalTimeMs = predTotalTime / 1000.0;
    printf("\n");
    printf("Evaluation\n");
    printf("   nBatches: %d\n", context->args->nBatches);
    printf("    nTokens: %d\n", nEvalTokens);
    printf("   tokens/s: %3.2f (%3.2f ms/tok)\n",
        (nEvalTokens * 1000) / evalTotalTimeMs,
        evalTotalTimeMs / ((float) nEvalTokens));
    const double predWallMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - predWallStart).count();
    if (textOut != nullptr) fclose(textOut);
    printf("Prediction\n");
    printf("    nTokens: %d\n", nPredTokens);
    if (predTotalTimeMs > 0.0f) {
        printf("   tokens/s: %3.2f (%3.2f ms/tok)\n",
            (nPredTokens * 1000) / predTotalTimeMs,
            predTotalTimeMs / ((float) nPredTokens));
    }
    printf("  wall t/s: %3.2f (%3.2f ms/tok)\n",
        (nPredTokens * 1000.0) / predWallMs,
        predWallMs / ((double) nPredTokens));
}

static NnUint readStdin(const char *guide, char *buffer, NnUint size) {
    std::fflush(stdin);
    std::printf("%s", guide);
    if (std::fgets(buffer, size, stdin) != NULL) {
        NnUint length = std::strlen(buffer);
        if (length > 0 && buffer[length - 1] == '\n') {
            buffer[length - 1] = '\0';
            length--;
        }
        return length;
    }
    return 0;
}

static void perplexity(AppInferenceContext *context) {
    if (context->args->prompt == nullptr)
        throw std::runtime_error("Prompt is required");

    std::vector<int> inputTokensVec(std::strlen(context->args->prompt) + 3);
    int *inputTokens = inputTokensVec.data();

    int nInputTokens;
    context->tokenizer->encode(context->args->prompt, inputTokens, &nInputTokens, true, true);

    printf("Evaluating %d tokens...\n", nInputTokens);
    if (std::getenv("DLLAMA_PRINT_TOKENS") != nullptr) {
        printf("Tokens:");
        for (int i = 0; i < nInputTokens; i++)
            printf(" %d", inputTokens[i]);
        printf("\n");
    }

    float totalLogProb = 0.0f;
    NnUint pos = 0;

    context->inference->setBatchSize(1);

    for (pos = 0; pos < nInputTokens - 1; pos++) {
        context->inference->setPosition(pos);
        context->inference->setToken(0, inputTokens[pos]);
        context->inference->forward();

        float *logits = context->inference->outputPipe;
        softmax_F32(logits, context->header->vocabSize);

        int targetToken = inputTokens[pos + 1];
        float prob = logits[targetToken];

        totalLogProb += std::log(std::max(prob, 1e-30f));
        printf("%5d / %d, prob=%f\n", pos + 1, nInputTokens - 1, prob);
    }

    float avgLogProb = totalLogProb / (float)(nInputTokens - 1);
    float perplexity = expf(-avgLogProb);

    printf("\n");
    printf("Results\n");
    printf("   perplexity: %f (lower = better)\n", perplexity);
    printf("   avgLogProb: %f\n", avgLogProb);
    printf("   bitPerToken: %f\n", -avgLogProb / std::log(2.0));
}

static void chat(AppInferenceContext *context) {
    const NnUint seqLen = context->header->seqLen;
    char prompt[2048];

    TokenizerChatStops stops(context->tokenizer);
    ChatTemplateGenerator templateGenerator(context->args->chatTemplateType, context->tokenizer->chatTemplate, stops.stops[0]);
    EosDetector eosDetector(stops.nStops, context->tokenizer->eosTokenIds.data(), stops.stops, stops.maxStopLength, stops.maxStopLength);

    const NnUint sysPromptLength = readStdin("💻 System prompt (optional): ", prompt, sizeof(prompt));
    std::vector<ChatItem> deltaItems;
    if (sysPromptLength > 0)
        deltaItems.push_back(ChatItem{"system", prompt});

    NnUint pos = 0;
    NnUint userPromptLength;
    int token;
    int nInputTokens;
    do {
        do {
            userPromptLength = readStdin("\n👱 User\n> ", prompt, sizeof(prompt));
        } while (userPromptLength == 0);

        deltaItems.push_back(ChatItem{"user", prompt});

        GeneratedChat inputPrompt = templateGenerator.generate(deltaItems.size(), deltaItems.data(), true);
        std::unique_ptr<int[]> inputTokensPtr(new int[inputPrompt.length + 2]);
        int *inputTokens = inputTokensPtr.get();

        bool isStart = pos == 0;
        context->tokenizer->encode((char*)inputPrompt.content, inputTokens, &nInputTokens, isStart, true);

        NnUint userPromptEndPos = (NnUint)std::min<unsigned int>(seqLen, pos + nInputTokens - 1);
        for (NnUint i = 0; ;) {
            int remainingTokens = userPromptEndPos - pos;
            if (remainingTokens <= 0)
                break;
            NnUint batchSize = remainingTokens < context->args->nBatches
                ? remainingTokens
                : context->args->nBatches;

            context->inference->setBatchSize(batchSize);
            context->inference->setPosition(pos);
            for (NnUint j = 0; j < batchSize; j++)
                context->inference->setToken(j, inputTokens[i + j]);

            context->inference->forward();

            i += batchSize;
            pos += batchSize;
            token = inputTokens[i];
        }

        context->inference->setBatchSize(1);
        context->tokenizer->resetDecoder();

        printf("\n🤖 Assistant\n");
        if (inputPrompt.publicPrompt != nullptr)
            printf("%s", inputPrompt.publicPrompt);

        while (pos < seqLen) {
            context->inference->setPosition(pos);
            context->inference->setToken(0, token);
            context->inference->forward();

            if (context->network != nullptr && logitsTopKCount() > 0u)
            token = context->sampler->sampleDistributedTopK(context->inference->outputPipe, context->network->nSockets + 1u, logitsTopKCount());
        else
            token = context->sampler->sample(context->inference->outputPipe);

            char *piece = context->tokenizer->decode(token);
            EosDetectorType eosType = eosDetector.append(token, piece);
            if (eosType == NOT_EOS || eosType == EOS) {
                char *delta = eosDetector.getDelta();
                if (delta != nullptr) {
                    printf("%s", delta);
                    fflush(stdout);
                }
                eosDetector.reset();
            }
            pos++;
            if (eosType == EOS) break;
        }

        deltaItems.clear();
    } while (pos < seqLen);

    printf("(end of context)\n");
}

int main(int argc, char **argv) {
    initQuants();
    initSockets();

    int returnCode = EXIT_SUCCESS;
    try {
        AppCliArgs args = AppCliArgs::parse(argc, argv, true);
        if (std::strcmp(args.mode, "inference") == 0) {
            args.benchmark = true;
            runInferenceApp(&args, &inference);
        } else if (std::strcmp(args.mode, "perplexity") == 0)
            runInferenceApp(&args, &perplexity);
        else if (std::strcmp(args.mode, "chat") == 0)
            runInferenceApp(&args, &chat);
        else if (std::strcmp(args.mode, "worker") == 0)
            runWorkerApp(&args);
        else
            throw std::runtime_error("Unsupported mode");
    } catch (const std::exception &e) {
        printf("🚨 Critical error: %s\n", e.what());
        returnCode = EXIT_FAILURE;
    }

    cleanupSockets();
    return returnCode;
}
