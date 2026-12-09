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
    if (logitsArgmaxEnabled() && context->args->temperature != 0.0f)
        throw std::runtime_error("DLLAMA_ARGMAX_LOGITS=1 requires --temperature 0");
    if (logitsArgmaxEnabled() && context->args->specDraft == 0u)
        context->args->specDraft = 0u; // plain greedy path below also uses the compact argmax
    if (context->args->specDraft > 0u &&
        (context->header->magic == LLM_MAGIC_QWEN35 || context->header->magic == LLM_MAGIC_QWEN4)) {
        // a rejected draft would leave the linear attention state (and conv histories) advanced
        printf("⚠️ Speculative drafting is off: the recurrent state of this model cannot be rolled back\n");
        context->args->specDraft = 0u;
    }
    if ((context->args->specDraft > 0u || logitsArgmaxEnabled()) && context->args->temperature == 0.0f) {
        // Prompt-lookup speculative decoding (greedy): propose the tokens that followed the latest earlier
        // occurrence of the last n tokens, verify them in one batch, keep the prefix the model agrees with.
        const NnUint vocab = context->header->vocabSize;
        std::vector<int> hist(inputTokens, inputTokens + nInputTokens); // hist[i] = token at position i
        NnUint nForwards = 0u, nDrafted = 0u, nAccepted = 0u;
        std::vector<int> draft;
        const bool compactLogits = logitsArgmaxEnabled() && context->network != nullptr;
        const NnUint nNodes = context->network != nullptr ? context->network->nSockets + 1u : 1u;
        auto argmax = [&](NnUint row) {
            const float *l = context->inference->outputPipe + (NnSize)row * vocab;
            if (compactLogits) {
                // workers sent (best value, global index) at the start of their slices
                const NnUint sliceLen = vocab / nNodes;
                NnUint best = 0u;
                for (NnUint i = 1u; i < sliceLen; i++)
                    if (l[i] > l[best]) best = i;
                float bestValue = l[best];
                for (NnUint w = 1u; w < nNodes; w++) {
                    const float v = l[w * sliceLen], idx = l[w * sliceLen + 1u];
                    if (v > bestValue) { bestValue = v; best = (NnUint)idx; }
                }
                return (int)best;
            }
            NnUint best = 0u;
            for (NnUint i = 1u; i < vocab; i++)
                if (l[i] > l[best]) best = i;
            return (int)best;
        };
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
            int next = argmax(0u);
            for (;;) {
                char *piece = context->tokenizer->decode(next);
                text += piece == nullptr ? "~" : piece;
                if (a < draft.size() && draft[a] == next) {
                    a++;
                    next = argmax(a);
                    continue;
                }
                break;
            }
            nAccepted += a;
            for (NnUint i = 0; i < a; i++)
                hist.push_back(draft[i]);
            hist.push_back(next);
            pos += a + 1u;
            token = next;

            if (context->network != nullptr)
                context->network->getStats(&sentBytes, &recvBytes);
            NnUint predTime = context->executor->getTotalTime(STEP_EXECUTE_OP);
            NnUint syncTime = context->executor->getTotalTime(STEP_SYNC_NODES);
            printf("🔶 Pred%5u ms Sync%5u ms | Sent%6zu kB Recv%6zu kB | %s\n",
                predTime / 1000, syncTime / 1000, sentBytes / 1024, recvBytes / 1024, text.c_str());
            fflush(stdout);
            predTotalTime += predTime + syncTime;
        }
        if (pos > maxPos) pos = maxPos;
        printf("\nSpeculative: %u forwards, %u drafted, %u accepted (%.1f%%), %.2f tokens per forward\n",
            nForwards, nDrafted, nAccepted, nDrafted ? 100.0 * nAccepted / nDrafted : 0.0,
            nForwards ? (double)(pos - (nInputTokens - 1)) / nForwards : 0.0);
    }
    for (; pos < maxPos; pos++) {
        context->inference->setPosition(pos);
        context->inference->setToken(0, token);
        context->inference->forward();

        token = context->sampler->sample(context->inference->outputPipe);

        char *piece = context->tokenizer->decode(token);

        if (context->network != nullptr)
            context->network->getStats(&sentBytes, &recvBytes);

        NnUint predTime = context->executor->getTotalTime(STEP_EXECUTE_OP);
        NnUint syncTime = context->executor->getTotalTime(STEP_SYNC_NODES);
        printf("🔶 Pred%5u ms Sync%5u ms | Sent%6zu kB Recv%6zu kB | %s\n",
            predTime / 1000,
            syncTime / 1000,
            sentBytes / 1024,
            recvBytes / 1024,
            piece == nullptr ? "~" : piece);
        fflush(stdout);
        predTotalTime += predTime + syncTime;
    }

    NnUint nEvalTokens = nInputTokens - 1;
    NnUint nPredTokens = pos - nEvalTokens;
    float evalTotalTimeMs = evalTotalTime / 1000.0;
    float predTotalTimeMs = predTotalTime / 1000.0;
    printf("\n");
    printf("Evaluation\n");
    printf("   nBatches: %d\n", context->args->nBatches);
    printf("    nTokens: %d\n", nEvalTokens);
    printf("   tokens/s: %3.2f (%3.2f ms/tok)\n",
        (nEvalTokens * 1000) / evalTotalTimeMs,
        evalTotalTimeMs / ((float) nEvalTokens));
    printf("Prediction\n");
    printf("    nTokens: %d\n", nPredTokens);
    printf("   tokens/s: %3.2f (%3.2f ms/tok)\n",
        (nPredTokens * 1000) / predTotalTimeMs,
        predTotalTimeMs / ((float) nPredTokens));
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
