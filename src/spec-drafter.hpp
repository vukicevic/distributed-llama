#ifndef SPEC_DRAFTER_HPP
#define SPEC_DRAFTER_HPP

#include <algorithm>
#include <cstdlib>
#include <cstring>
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
// Greedy decoding compares the draft with the argmax; with sampling (temp > 0), DSpark drafts are sampled from the
// draft distribution Q and verified with exact Leviathan/Chen/DSpark rejection sampling (accept w.p. min(1, P/Q),
// residual norm(max(0, P - Q))), preserving the exact target distribution P while greatly increasing acceptance.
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
        if (dconf != nullptr && std::strcmp(dconf, "auto") == 0) {
            dsparkAutoConf = true;
            dsparkMinConf = 0.0f;
        } else {
            dsparkAutoConf = false;
            dsparkMinConf = dconf != nullptr ? (float)std::atof(dconf) : 0.0f;
        }
        dsparkConfFile = std::getenv("DLLAMA_DSPARK_CONF_FILE");
        // Seed live EMA latency profile from measured cluster row latencies (adapts automatically online)
        const double initRows[9] = { 0.0, 60.0, 75.0, 92.0, 105.0, 117.0, 135.0, 152.0, 170.0 };
        for (int i = 0; i < 9; i++) emaRowMs[i] = initRows[i];
        emaDraftBaseMs = 6.5;
        emaDraftStepMs = 1.0;
        emaConfPred = 0.75;
        emaConfAct = 0.75;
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
        NnUint p2StepsRun = 0u;
        draft.clear();
        draftDists.clear();
        draftConfs.clear();
        const bool useSampledDraft = (!greedy && sampler != nullptr && sampler->getTemp() > 0.0f && topKLogits > 0u);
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
                bool autoMode = dsparkAutoConf;
                if (dsparkConfFile != nullptr && dsparkConfFile[0] != 0) {
                    if (FILE *cf = fopen(dsparkConfFile, "r")) {
                        char tokBuf[32] = {0};
                        if (fscanf(cf, "%31s", tokBuf) == 1) {
                            if (std::strcmp(tokBuf, "auto") == 0) {
                                autoMode = true;
                                minConf = 0.0f;
                            } else {
                                autoMode = false;
                                minConf = (float)std::atof(tokBuf);
                            }
                        }
                        fclose(cf);
                    }
                }
                const double calib = std::max(0.60, std::min(1.35, emaConfAct / std::max(0.05, emaConfPred)));
                double expTokCur = 1.0;
                double survCur = 1.0;
                int prevTok = token;
                for (NnUint i = 0u; i < nSteps; i++) {
                    inference->setPosition(i);
                    inference->setToken(0u, prevTok);
                    inference->forward();
                    p2StepsRun++;
                    const float conf = (inference->dsparkConfPipe != nullptr) ? inference->dsparkConfPipe[0] : 1.0f;
                    DraftDist dd;
                    dd.n = 0u;
                    if (useSampledDraft) {
                        dd.n = sampler->getTopKProbs(inference->outputPipe, nNodes, topKLogits, dd.tokens, dd.probs);
                        prevTok = sampleFromDist(dd);
                    } else {
                        prevTok = argmax(0u);
                    }
                    if (i == 0u && !found.empty() && found[0] == prevTok && found.size() >= nSteps) {
                        draft = found;
                        if (dd.n > 0u)
                            draftDists.push_back(dd); // slot 0 gets exact Q0; slots 1.. use exact-match point-mass
                        break;
                    }
                    if (autoMode) {
                        const double pStep = std::max(0.0, std::min(0.99, (double)conf * calib));
                        const NnUint rCur = std::min<NnUint>(i + 1u, 8u);
                        const NnUint rNext = std::min<NnUint>(i + 2u, 8u);
                        const double tRowCur = emaRowMs[rCur];
                        const double tRowNext = std::max(tRowCur + 2.0, emaRowMs[rNext]);
                        const double tCur = emaDraftBaseMs + (double)i * emaDraftStepMs + tRowCur;
                        const double tNext = emaDraftBaseMs + (double)(i + 1u) * emaDraftStepMs + tRowNext;
                        const double expTokNext = expTokCur + survCur * pStep;
                        if ((expTokNext / tNext) <= (expTokCur / tCur))
                            break;
                        survCur *= pStep;
                        expTokCur = expTokNext;
                    } else if (minConf > 0.0f && conf < minConf) {
                        break;
                    }
                    draft.push_back(prevTok);
                    draftConfs.push_back(conf);
                    if (dd.n > 0u)
                        draftDists.push_back(dd);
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
            if (a < draft.size() && useSampledDraft && a < draftDists.size() && draftDists[a].n > 0u) {
                const float *rowLogits = inference->outputPipe + (NnSize)a * header->vocabSize;
                int pToks[256];
                float pProbs[256];
                const unsigned int pN = sampler->getTopKProbs(rowLogits, nNodes, topKLogits, pToks, pProbs);
                const DraftDist &q = draftDists[a];
                const int dTok = draft[a];
                float pVal = 0.0f;
                for (unsigned int j = 0u; j < pN; j++) {
                    if (pToks[j] == dTok) { pVal = pProbs[j]; break; }
                }
                float qVal = 0.0f;
                for (unsigned int j = 0u; j < q.n; j++) {
                    if (q.tokens[j] == dTok) { qVal = q.probs[j]; break; }
                }
                const float u = sampler->sampleFloat();
                if (qVal > 0.0f && u * qVal < pVal) {
                    out.push_back(dTok);
                    a++;
                    continue;
                }
                // Rejected: sample from exact residual norm(max(0, P - Q))
                float resProbs[256];
                float resSum = 0.0f;
                for (unsigned int j = 0u; j < pN; j++) {
                    float qj = 0.0f;
                    const int tj = pToks[j];
                    for (unsigned int k = 0u; k < q.n; k++) {
                        if (q.tokens[k] == tj) { qj = q.probs[k]; break; }
                    }
                    const float diff = pProbs[j] - qj;
                    resProbs[j] = diff > 0.0f ? diff : 0.0f;
                    resSum += resProbs[j];
                }
                int nextTok = pToks[pN - 1u];
                if (resSum > 1e-9f) {
                    const float r = sampler->sampleFloat() * resSum;
                    float cdf = 0.0f;
                    for (unsigned int j = 0u; j < pN; j++) {
                        cdf += resProbs[j];
                        if (r < cdf) { nextTok = pToks[j]; break; }
                    }
                } else {
                    const float r = sampler->sampleFloat();
                    float cdf = 0.0f;
                    for (unsigned int j = 0u; j < pN; j++) {
                        cdf += pProbs[j];
                        if (r < cdf) { nextTok = pToks[j]; break; }
                    }
                }
                out.push_back(nextTok);
                break;
            }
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

        const double draftMs = std::chrono::duration<double, std::milli>(tVerify0 - tDraft0).count();
        const double verifyMs = std::chrono::duration<double, std::milli>(tVerify1 - tVerify0).count();
        if (batch >= 1u && batch <= 8u && verifyMs >= 10.0 && verifyMs <= 500.0)
            emaRowMs[batch] = 0.90 * emaRowMs[batch] + 0.10 * verifyMs;
        if (isDspark && p2StepsRun > 0u && draftMs >= 1.0 && draftMs <= 100.0) {
            const double estBase = std::max(1.0, draftMs - (double)(p2StepsRun - 1u) * emaDraftStepMs);
            emaDraftBaseMs = 0.90 * emaDraftBaseMs + 0.10 * estBase;
        }
        if (!draftConfs.empty()) {
            const NnUint nCheck = std::min<NnUint>(a + 1u, (NnUint)draftConfs.size());
            for (NnUint j = 0u; j < nCheck; j++) {
                const double obs = (j < a) ? 1.0 : 0.0;
                emaConfPred = 0.98 * emaConfPred + 0.02 * (double)draftConfs[j];
                emaConfAct = 0.98 * emaConfAct + 0.02 * obs;
            }
        }

        if (stats != nullptr) {
            stats->batchRows = batch;
            stats->drafted = (NnUint)draft.size();
            stats->accepted = a;
            stats->emitted = (NnUint)out.size();
            stats->draftSteps = stepDraftCalls;
            stats->draftMs = draftMs;
            stats->verifyMs = verifyMs;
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
    struct DraftDist {
        unsigned int n;
        int tokens[256];
        float probs[256];
    };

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
    bool dsparkAutoConf;
    const char *dsparkConfFile;
    float margin; // best logit minus the runner-up, set by argmax()
    double emaRowMs[9];
    double emaDraftBaseMs;
    double emaDraftStepMs;
    double emaConfPred;
    double emaConfAct;
    std::vector<int> draft;
    std::vector<DraftDist> draftDists;
    std::vector<float> draftConfs;

    int sampleFromDist(const DraftDist &d) {
        if (d.n <= 1u)
            return d.tokens[0];
        const float u = sampler->sampleFloat();
        float cdf = 0.0f;
        for (unsigned int i = 0u; i < d.n; i++) {
            cdf += d.probs[i];
            if (u < cdf) return d.tokens[i];
        }
        return d.tokens[d.n - 1u];
    }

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
