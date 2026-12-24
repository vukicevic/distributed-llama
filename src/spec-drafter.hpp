#ifndef SPEC_DRAFTER_HPP
#define SPEC_DRAFTER_HPP

#include <algorithm>
#include <cstdlib>
#include <vector>
#include <chrono>
#include "app.hpp"

struct SpecStepStats {
    NnUint batchRows;
    NnUint drafted;
    NnUint accepted;
    NnUint emitted;
    NnUint draftSteps;
    double draftMs;
    double verifyMs;
    double computeMs;
    double syncMs;
    NnSize sentBytes;
    NnSize recvBytes;
};
#include "nn/nn-network.hpp"

// Speculative decoding for a server loop: drafts tokens (prompt lookup, and the model's own draft block when the
// graph has one), verifies them in one batched forward and returns the tokens the model itself would have produced.
// Greedy decoding compares the draft with the argmax; with sampling, every row is sampled and a draft token is
// accepted when the sample equals it, so the output distribution is unchanged.
class SpecDrafter {
public:
    std::vector<int> hist; // tokens of the context so far, for the prompt lookup
    NnUint nForwards, nDrafted, nAccepted, nTokens;

    SpecDrafter(RootLlmInference *inference, NnNetwork *network, LlmHeader *header, AppCliArgs *args, Sampler *sampler, NnExecutor *executor = nullptr) {
        this->network = network;
        this->executor = executor;
        this->inference = inference;
        this->header = header;
        this->sampler = sampler;
        this->greedy = args->temperature == 0.0f;
        this->nBatches = args->nBatches;
        this->nNodes = network != nullptr ? network->nSockets + 1u : 1u;
        this->compactLogits = logitsArgmaxEnabled() && network != nullptr;
        this->topKLogits = (!this->compactLogits && network != nullptr) ? logitsTopKCount() : 0u;
        if (logitsArgmaxEnabled() && !greedy)
            throw std::runtime_error("DLLAMA_ARGMAX_LOGITS=1 requires --temperature 0");
        const LlmModel &model = resolveLlmModel(header->magic);
        maxDraft = std::min(args->specDraft, model.maxSpecDraft());
        mtpDraft = 0u;
        isDspark = false;
        dsparkBlockSize = 0u;
        dsparkNoiseToken = 0u;
        if (maxDraft > 0u && model.hasDraftBlock(header)) {
            const char *env = std::getenv("DLLAMA_MTP_DRAFT");
            mtpDraft = std::min(env != nullptr ? (NnUint)std::atoi(env) : maxDraft, maxDraft);
            isDspark = model.isDspark(header);
            if (isDspark) {
                dsparkBlockSize = model.dsparkBlockSize(header);
                dsparkNoiseToken = model.dsparkNoiseTokenId(header);
            }
        }
        const char *margin = std::getenv("DLLAMA_MTP_MARGIN");
        mtpMinMargin = margin != nullptr ? (float)std::atof(margin) : 1.5f;
        const char *dconf = std::getenv("DLLAMA_DSPARK_CONF");
        dsparkMinConf = dconf != nullptr ? (float)std::atof(dconf) : 0.0f;
        dsparkConfFile = std::getenv("DLLAMA_DSPARK_CONF_FILE");
        nForwards = nDrafted = nAccepted = nTokens = 0u;
    }

    // also used without drafts when the workers send compact logits, which only argmax() can read
    bool enabled() const { return maxDraft > 0u || compactLogits || topKLogits > 0u; }
    NnUint getMaxDraft() const { return maxDraft; }
    NnUint getMtpDraft() const { return mtpDraft; }
    float getMtpMinMargin() const { return mtpMinMargin; }

    // Feeds `token` at `pos` and writes the next tokens (at least one, at most maxNew) to out.
    // The caller adds the tokens it keeps to hist.
    void step(NnUint pos, int token, NnUint maxNew, std::vector<int> &out, SpecStepStats *stats = nullptr) {
        if (network != nullptr && stats != nullptr) network->resetStats();
        const auto tDraft0 = std::chrono::steady_clock::now();
        NnUint stepDraftCalls = 0u;
        draft.clear();
        const NnUint limit = std::min(std::min(maxDraft, nBatches - 1u), maxNew > 0u ? maxNew - 1u : 0u);
        lookup(limit);
        if (isDspark && mtpDraft > 0u && limit > 0u) {
            const std::vector<int> found(draft);
            draft.clear();
            const NnUint avail = (pos < header->seqLen) ? (header->seqLen - pos) : 0u;
            const NnUint blockRun = std::min(dsparkBlockSize, std::min(nBatches, avail));
            const NnUint nSteps = std::min(std::min(mtpDraft, limit), blockRun);
            if (blockRun > 0u && nSteps > 0u) {
                inference->setProgram(1u);
                inference->setBatchSize(blockRun);
                inference->setPosition(pos);
                inference->setToken(0u, token);
                for (NnUint b = 1u; b < blockRun; b++)
                    inference->setToken(b, dsparkNoiseToken);
                inference->forward();
                stepDraftCalls++;
                inference->setProgram(2u);
                inference->setBatchSize(1u);
                float minConf = dsparkMinConf;
                if (dsparkConfFile != nullptr && dsparkConfFile[0] != 0) {
                    if (FILE *cf = fopen(dsparkConfFile, "r")) {
                        float v = 0.0f;
                        if (fscanf(cf, "%f", &v) == 1) minConf = v;
                        fclose(cf);
                    }
                }
                int prevTok = token;
                for (NnUint i = 0u; i < nSteps; i++) {
                    inference->setPosition(i);
                    inference->setToken(0u, prevTok);
                    inference->forward();
                    const float conf = (inference->dsparkConfPipe != nullptr) ? inference->dsparkConfPipe[0] : 1.0f;
                    prevTok = argmax(0u);
                    if (i == 0u && !found.empty() && found[0] == prevTok && found.size() >= nSteps) {
                        draft = found;
                        break;
                    }
                    if (minConf > 0.0f && conf < minConf)
                        break;
                    draft.push_back(prevTok);
                }
                inference->setProgram(0u);
            }
        } else if (mtpDraft > 0u && limit > 0u) {
            // Step i runs at position pos + i: it reads the residual of the position before and token i.
            // A lookup draft is kept only if the draft block predicts the same first token.
            const std::vector<int> found(draft);
            draft.clear();
            int input = token;
            inference->setProgram(1u);
            inference->setBatchSize(1u);
            for (NnUint i = 0; i < std::min(mtpDraft, limit); i++) {
                inference->setPosition(pos + i);
                inference->setToken(0, input);
                inference->forward();
                stepDraftCalls++;
                input = argmax(0u);
                if (i == 0u && !found.empty() && found[0] == input) {
                    draft = found;
                    break;
                }
                if (margin < mtpMinMargin)
                    break;
                draft.push_back(input);
            }
            inference->setProgram(0u);
        }
        const auto tVerify0 = std::chrono::steady_clock::now();
        const NnUint batch = 1u + (NnUint)draft.size();
        inference->setBatchSize(batch);
        inference->setPosition(pos);
        inference->setToken(0, token);
        for (NnUint i = 0; i < draft.size(); i++)
            inference->setToken(i + 1u, draft[i]);
        inference->forward();
        const auto tVerify1 = std::chrono::steady_clock::now();
        inference->setBatchSize(1u);

        out.clear();
        NnUint a = 0u;
        for (;;) {
            const int next = pick(a);
            out.push_back(next);
            if (a < draft.size() && draft[a] == next)
                a++;
            else
                break;
        }
        nForwards++;
        nDrafted += draft.size();
        nAccepted += a;
        nTokens += out.size();

        if (stats != nullptr) {
            stats->batchRows = batch;
            stats->drafted = (NnUint)draft.size();
            stats->accepted = a;
            stats->emitted = (NnUint)out.size();
            stats->draftSteps = stepDraftCalls;
            stats->draftMs = std::chrono::duration<double, std::milli>(tVerify0 - tDraft0).count();
            stats->verifyMs = std::chrono::duration<double, std::milli>(tVerify1 - tVerify0).count();
            if (executor != nullptr) {
                stats->computeMs = (double)executor->getTotalTime(STEP_EXECUTE_OP) / 1000.0;
                stats->syncMs = (double)executor->getTotalTime(STEP_SYNC_NODES) / 1000.0;
            } else {
                stats->computeMs = stats->verifyMs;
                stats->syncMs = 0.0;
            }
            stats->sentBytes = 0;
            stats->recvBytes = 0;
            if (network != nullptr)
                network->getStats(&stats->sentBytes, &stats->recvBytes);
        }
    }

private:
    RootLlmInference *inference;
    NnNetwork *network;
    NnExecutor *executor;
    LlmHeader *header;
    Sampler *sampler;
    bool greedy;
    bool compactLogits;
    NnUint topKLogits;
    NnUint nBatches;
    NnUint nNodes;
    NnUint maxDraft;
    NnUint mtpDraft;
    bool isDspark;
    NnUint dsparkBlockSize;
    NnUint dsparkNoiseToken;
    float mtpMinMargin;
    float dsparkMinConf;
    const char *dsparkConfFile;
    float margin; // best logit minus the runner-up, set by argmax()
    std::vector<int> draft;

    // the tokens that followed the latest earlier occurrence of the last n tokens
    void lookup(NnUint limit) {
        static const int minMatch = std::getenv("DLLAMA_SPEC_MIN_MATCH") ? std::atoi(std::getenv("DLLAMA_SPEC_MIN_MATCH")) : 2;
        static const int maxMatch = std::getenv("DLLAMA_SPEC_MAX_MATCH") ? std::atoi(std::getenv("DLLAMA_SPEC_MAX_MATCH")) : 4;
        const long len = (long)hist.size();
        for (int n = maxMatch; n >= minMatch && draft.empty() && limit > 0u; n--) {
            if (len < n + 1) continue;
            for (long i = len - n - 1; i >= 0; i--) {
                bool match = true;
                for (int j = 0; j < n && match; j++)
                    match = hist[i + j] == hist[len - n + j];
                if (!match) continue;
                for (long j = i + n; j < len && draft.size() < limit; j++)
                    draft.push_back(hist[j]);
                break;
            }
        }
    }

    int argmax(NnUint row) {
        const NnUint vocab = header->vocabSize;
        const float *l = inference->outputPipe + (NnSize)row * vocab;
        // with compact argmax or top-K logits, workers sent (bestVal, globalIdx, secondVal, ...) in their slices
        const bool sliced = compactLogits || topKLogits > 0u;
        const NnUint scanLen = sliced ? vocab / nNodes : vocab;
        NnUint best = 0u;
        float second = -1e30f;
        for (NnUint i = 1u; i < scanLen; i++) {
            if (l[i] > l[best]) {
                second = l[best];
                best = i;
            } else if (l[i] > second) {
                second = l[i];
            }
        }
        float bestValue = l[best];
        if (sliced) {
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
        margin = bestValue - second;
        return (int)best;
    }

    int pick(NnUint row) {
        if (greedy || (sampler != nullptr && sampler->getTemp() <= 0.0f))
            return argmax(row);
        float *rowLogits = inference->outputPipe + (NnSize)row * header->vocabSize;
        if (topKLogits > 0u)
            return sampler->sampleDistributedTopK(rowLogits, nNodes, topKLogits);
        return sampler->sample(rowLogits);
    }
};

#endif
