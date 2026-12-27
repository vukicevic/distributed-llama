#ifndef SPEC_DRAFTER_HPP
#define SPEC_DRAFTER_HPP

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <vector>
#include <chrono>
#include "app.hpp"
#include "structured-output.hpp"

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

// Fast fixed-memory O(1) 3-gram hash table storing the 4 most recent positions for each trigram.
struct SuffixHashIndex {
    static const NnUint BUCKETS = 65536u; // power of 2, ~1 MB total
    static const NnUint SLOTS = 4u;
    struct Bucket {
        uint64_t key[SLOTS];
        uint32_t pos[SLOTS];
        uint8_t next;
    };
    std::vector<Bucket> table;
    size_t indexedLen;
    int firstTok;

    SuffixHashIndex() : indexedLen(0u), firstTok(-1) {}

    static inline uint64_t hash3(int a, int b, int c) {
        uint64_t k = ((uint64_t)(uint32_t)a * 0x9E3779B97F4A7C15ULL)
                   ^ ((uint64_t)(uint32_t)b * 0xBF58476D1CE4E5B9ULL)
                   ^ ((uint64_t)(uint32_t)c * 0x94D049BB133111EBULL);
        k ^= (k >> 30);
        k *= 0xBF58476D1CE4E5B9ULL;
        k ^= (k >> 27);
        return k ? k : 1ULL;
    }

    void reset() {
        if (table.empty()) table.resize(BUCKETS);
        std::memset(table.data(), 0, table.size() * sizeof(Bucket));
        indexedLen = 0u;
        firstTok = -1;
    }

    void insert(uint64_t key, uint32_t endPos) {
        Bucket &b = table[(NnUint)(key & (BUCKETS - 1u))];
        const uint8_t s = b.next & (SLOTS - 1u);
        b.key[s] = key;
        b.pos[s] = endPos;
        b.next = (uint8_t)((s + 1u) & (SLOTS - 1u));
    }

    void sync(const std::vector<int> &toks) {
        if (toks.size() < 3u) {
            if (indexedLen > 0u) reset();
            return;
        }
        if (table.empty() || toks.size() < indexedLen || (indexedLen > 0u && toks[0] != firstTok)) {
            reset();
            firstTok = toks[0];
        }
        const size_t target = toks.size() - 1u;
        size_t start = indexedLen < 2u ? 2u : indexedLen;
        for (size_t i = start; i < target; i++) {
            insert(hash3(toks[i - 2u], toks[i - 1u], toks[i]), (uint32_t)i);
        }
        indexedLen = target;
    }

    NnUint findLongest(const std::vector<int> &toks, NnUint maxMatch, size_t &bestEndPos) const {
        if (table.empty() || toks.size() < 4u) return 0u;
        const size_t qLen = toks.size();
        const uint64_t k = hash3(toks[qLen - 3u], toks[qLen - 2u], toks[qLen - 1u]);
        const Bucket &b = table[(NnUint)(k & (BUCKETS - 1u))];
        NnUint bestLen = 0u;
        bestEndPos = 0u;
        for (NnUint s = 0u; s < SLOTS; s++) {
            if (b.key[s] != k) continue;
            const size_t p = (size_t)b.pos[s];
            if (p < 2u || p + 1u >= qLen) continue;
            if (toks[p] != toks[qLen - 1u] || toks[p - 1u] != toks[qLen - 2u] || toks[p - 2u] != toks[qLen - 3u])
                continue;
            NnUint m = 3u;
            while (m < maxMatch && m <= p && m < qLen && toks[p - m] == toks[qLen - 1u - m])
                m++;
            if (m > bestLen || (m == bestLen && p > bestEndPos)) {
                bestLen = m;
                bestEndPos = p;
            }
        }
        return bestLen;
    }
};

// Speculative decoding for a server loop: extended O(1) suffix lookup (up to k=12 on verbatim prompt matches),
// DSpark/MTP drafting with exact Leviathan/Chen rejection sampling, E[tok/ms] auto scheduling,
// and optional 2/3-branch mini-tree verification on uncertain steps.
class SpecDrafter {
public:
    std::vector<int> hist; // tokens of the context so far, for suffix lookup
    NnUint nForwards, nDrafted, nAccepted, nTokens;

    SpecDrafter(RootLlmInference *inference, NnNetwork *network, LlmHeader *header, AppCliArgs *args, Sampler *sampler, NnExecutor *executor = nullptr) {
        this->network = network;
        this->executor = executor;
        this->inference = inference;
        this->header = header;
        this->sampler = sampler;
        this->soMatcher = nullptr;
        this->greedy = args->temperature == 0.0f;
        this->nBatches = args->nBatches;
        this->nNodes = network != nullptr ? network->nSockets + 1u : 1u;
        this->compactLogits = logitsArgmaxEnabled() && network != nullptr;
        this->topKLogits = (!this->compactLogits && network != nullptr) ? logitsTopKCount() : 0u;
        if (logitsArgmaxEnabled() && !greedy)
            throw std::runtime_error("DLLAMA_ARGMAX_LOGITS=1 requires --temperature 0");
        const LlmModel &model = resolveLlmModel(header->magic);
        maxDraft = std::min(args->specDraft, model.maxSpecDraft());
        const char *sufEnv = std::getenv("DLLAMA_SUFFIX_MAX_DRAFT");
        const NnUint sufReq = sufEnv != nullptr ? (NnUint)std::atoi(sufEnv) : 10u;
        suffixMaxDraft = (maxDraft > 0u) ? std::min(std::min(sufReq, model.maxSpecDraft()), std::min(nBatches - 1u, 15u)) : 0u;
        suffixMaxFile = std::getenv("DLLAMA_SUFFIX_MAX_FILE");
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
        emaT0 = 44.0;
        emaSlope = 13.0;
        emaDraftBaseMs = 6.5;
        emaDraftStepMs = 0.8;
        emaConfPred = 0.75;
        emaConfAct = 0.75;
        for (NnUint s = 0u; s < 8u; s++) {
            emaConfPredStep[s] = 0.75;
            emaConfActStep[s] = 0.75;
            stepConfCnt[s] = 0u;
        }
        emaT1 = 48.0;
        emaT2 = 64.0;
        emaBatchSlope = 8.5;
        pendingTreeCommitBranch = 0u;
        pendingTreeCommitPos = 0u;
        pendingTreeCommitToken = 0u;
        nForwards = nDrafted = nAccepted = nTokens = 0u;
    }

    bool enabled() const { return maxDraft > 0u || compactLogits || topKLogits > 0u; }
    void setStructuredOutput(StructuredOutputMatcher *m) { soMatcher = m; }
    bool hasPendingTreeCommit() const { return pendingTreeCommitBranch > 0u; }
    NnUint getPendingTreeCommitPos() const { return pendingTreeCommitPos; }
    void clearPendingTreeCommit() { pendingTreeCommitBranch = 0u; }
    NnUint getMaxDraft() const { return std::max(maxDraft, suffixMaxDraft); }
    NnUint getMtpDraft() const { return mtpDraft; }
    float getMtpMinMargin() const { return mtpMinMargin; }

    void step(NnUint pos, int token, NnUint maxNew, std::vector<int> &out, SpecStepStats *stats = nullptr) {
        if (network != nullptr && stats != nullptr) network->resetStats();
        const auto tDraft0 = std::chrono::steady_clock::now();
        NnUint stepDraftCalls = 0u;
        NnUint p2StepsRun = 0u;
        draft.clear();
        draftDists.clear();
        draftConfs.clear();
        NnUint treeBranches = 0u; // 0 = linear, 2 or 3 = flat mini-tree [token, t0, t1(, t2)]

        // Clear stale tree commit if a new request or rollback changed pos
        if (pendingTreeCommitBranch > 0u && pos != pendingTreeCommitPos + 1u)
            pendingTreeCommitBranch = 0u;
        inference->setTreeCommit(pendingTreeCommitBranch, pendingTreeCommitPos, pendingTreeCommitToken);
        pendingTreeCommitBranch = 0u;

        const bool useSampledDraft = (!greedy && sampler != nullptr && sampler->getTemp() > 0.0f && topKLogits > 0u);
        const NnUint maxCap = std::min(std::min(nBatches - 1u, 15u), maxNew > 0u ? maxNew - 1u : 0u);
        const NnUint limit = std::min(maxDraft, maxCap);

        // Runtime-adjustable extended suffix max draft (/tmp/suffix_max.txt)
        NnUint curSuffixMax = suffixMaxDraft;
        const char *sfPath = (suffixMaxFile != nullptr && suffixMaxFile[0] != 0) ? suffixMaxFile : "/tmp/suffix_max.txt";
        if (FILE *sf = fopen(sfPath, "r")) {
            int sv = 0;
            if (fscanf(sf, "%d", &sv) == 1)
                curSuffixMax = (sv <= 0) ? 0u : std::min<NnUint>((NnUint)sv, std::min(nBatches - 1u, 15u));
            fclose(sf);
        }
        // Runtime-adjustable mini-tree mode (/tmp/tree_mode.txt: 0 | auto | force | force2 | force3)
        int treeMode = 0; // 0=off, 1=auto (2 or 3 branches), 2=force2, 3=force3
        if (FILE *tf = fopen("/tmp/tree_mode.txt", "r")) {
            char tb[32] = {0};
            if (fscanf(tf, "%31s", tb) == 1) {
                if (std::strcmp(tb, "auto") == 0 || std::strcmp(tb, "1") == 0) treeMode = 1;
                else if (std::strcmp(tb, "force2") == 0) treeMode = 2;
                else if (std::strcmp(tb, "force") == 0 || std::strcmp(tb, "force3") == 0) treeMode = 3;
            }
            fclose(tf);
        }

        const NnUint lookupLimit = std::min(std::max(limit, curSuffixMax), maxCap);
        NnUint lookupMatchLen = 0u;
        if (lookupLimit > 0u)
            lookupMatchLen = lookupExtended(lookupLimit, limit);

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
                bool autoCurve = true; // per-row median latency curve + global argmax E[tok]/ms (DeepInfer mtp_varlen style)
                if (dsparkConfFile != nullptr && dsparkConfFile[0] != 0) {
                    if (FILE *cf = fopen(dsparkConfFile, "r")) {
                        char tokBuf[32] = {0};
                        if (fscanf(cf, "%31s", tokBuf) == 1) {
                            if (std::strcmp(tokBuf, "auto") == 0) {
                                autoMode = true;
                                autoCurve = true;
                                minConf = 0.0f;
                            } else if (std::strcmp(tokBuf, "auto_lin") == 0) {
                                autoMode = true;
                                autoCurve = false;
                                minConf = 0.0f;
                            } else {
                                autoMode = false;
                                minConf = (float)std::atof(tokBuf);
                            }
                        }
                        fclose(cf);
                    }
                }
                const double calibGlobal = std::max(0.78, std::min(1.15, emaConfAct / std::max(0.10, emaConfPred)));
                double expTokCur = 1.0;
                double survCur = 1.0;
                NnUint bestK = 0u;
                double bestTps = 1.0 / (emaDraftBaseMs + estRowMs(1u, autoCurve));
                bool suffixOverride = false;
                const size_t draftCkpt = (soMatcher != nullptr) ? soMatcher->checkpoint() : 0u;
                int prevTok = token;
                DraftDist step0Dist;
                step0Dist.n = 0u;
                float step0Conf = 1.0f;
                for (NnUint i = 0u; i < nSteps; i++) {
                    if (soMatcher != nullptr && soMatcher->isFinished()) break;
                    inference->setPosition(i);
                    inference->setToken(0u, prevTok);
                    inference->forward();
                    p2StepsRun++;
                    const float conf = (inference->dsparkConfPipe != nullptr) ? inference->dsparkConfPipe[0] : 1.0f;
                    DraftDist dd;
                    dd.n = 0u;
                    const bool soActive = (soMatcher != nullptr && soMatcher->isConstrained() && !soMatcher->isFinished());
                    if (useSampledDraft) {
                        if (soActive) {
                            dd.n = soMatcher->getConstrainedProbs(
                                inference->outputPipe, nNodes, topKLogits, compactLogits,
                                sampler, false, dd.tokens, dd.probs, 256u);
                        } else {
                            dd.n = sampler->getTopKProbs(inference->outputPipe, nNodes, topKLogits, dd.tokens, dd.probs);
                        }
                        prevTok = sampleFromDist(dd);
                    } else {
                        if (soActive) {
                            prevTok = soMatcher->sampleToken(
                                inference->outputPipe, nNodes, topKLogits, compactLogits, sampler, true);
                        } else {
                            prevTok = argmax(0u);
                        }
                    }
                    if (i == 0u) {
                        step0Dist = dd;
                        step0Conf = conf;
                    }
                    // Extended suffix match confirmed by DSpark step 0 (only when unconstrained)
                    if (!soActive && i == 0u && !found.empty() && found[0] == prevTok &&
                        (found.size() >= nSteps || (lookupMatchLen >= 5u && found.size() >= 3u))) {
                        draft = found;
                        if (dd.n > 0u)
                            draftDists.push_back(dd);
                        suffixOverride = true;
                        break;
                    }
                    if (soMatcher != nullptr) {
                        soMatcher->acceptToken(prevTok);
                    }
                    if (sampler->hasPenalties()) {
                        sampler->pushTempToken(prevTok);
                    }
                    if (autoMode && autoCurve) {
                        const double calibStep = (i < 8u && stepConfCnt[i] >= 12u)
                            ? std::max(0.72, std::min(1.18, emaConfActStep[i] / std::max(0.10, emaConfPredStep[i])))
                            : calibGlobal;
                        const double pStep = std::max(0.0, std::min(0.99, (double)conf * calibStep));
                        const NnUint rNext = std::min<NnUint>(i + 2u, 16u);
                        const double tNext = emaDraftBaseMs + (double)(i + 1u) * emaDraftStepMs + estRowMs(rNext, true);
                        const double expTokNext = expTokCur + survCur * pStep;
                        const double tpsNext = expTokNext / tNext;
                        draft.push_back(prevTok);
                        draftConfs.push_back(conf);
                        if (dd.n > 0u)
                            draftDists.push_back(dd);
                        survCur *= pStep;
                        expTokCur = expTokNext;
                        if (tpsNext > bestTps) {
                            bestTps = tpsNext;
                            bestK = i + 1u;
                        }
                        // Early stop once cumulative survival cannot possibly beat bestTps even with remaining p=1
                        const double maxRemTok = survCur * (double)(nSteps - 1u - i);
                        if (survCur < 0.08 || ((expTokCur + maxRemTok) / tNext) <= bestTps)
                            break;
                    } else if (autoMode) {
                        const double pStep = std::max(0.0, std::min(0.99, (double)conf * calibGlobal));
                        const NnUint rCur = std::min<NnUint>(i + 1u, 16u);
                        const NnUint rNext = std::min<NnUint>(i + 2u, 16u);
                        const double tCur = emaDraftBaseMs + (double)i * emaDraftStepMs + estRowMs(rCur, false);
                        const double tNext = emaDraftBaseMs + (double)(i + 1u) * emaDraftStepMs + estRowMs(rNext, false);
                        const double expTokNext = expTokCur + survCur * pStep;
                        if ((expTokNext / tNext) <= (expTokCur / tCur))
                            break;
                        survCur *= pStep;
                        expTokCur = expTokNext;
                        draft.push_back(prevTok);
                        draftConfs.push_back(conf);
                        if (dd.n > 0u)
                            draftDists.push_back(dd);
                    } else {
                        if (minConf > 0.0f && conf < minConf)
                            break;
                        draft.push_back(prevTok);
                        draftConfs.push_back(conf);
                        if (dd.n > 0u)
                            draftDists.push_back(dd);
                    }
                }
                if (soMatcher != nullptr) {
                    soMatcher->rollback(draftCkpt);
                }
                if (sampler->hasPenalties()) {
                    sampler->clearTempTokens();
                }
                if (autoMode && autoCurve && !suffixOverride && draft.size() > bestK) {
                    draft.resize(bestK);
                    if (draftConfs.size() > bestK) draftConfs.resize(bestK);
                    if (draftDists.size() > bestK) draftDists.resize(bestK);
                }
                inference->setProgram(0u);

                // Phase B: Tiny 2/3-branch mini-tree when linear drafting stopped at <= 1 token and step 0 was split!
                if (treeMode > 0 && draft.size() <= 1u && step0Dist.n >= 2u && maxCap >= 3u && pos + 1u < header->seqLen) {
                    const double q0 = (double)step0Dist.probs[0];
                    const double q1 = (double)step0Dist.probs[1];
                    const double q2 = (step0Dist.n >= 3u) ? (double)step0Dist.probs[2] : 0.0;
                    const double tBase = emaDraftBaseMs + (double)p2StepsRun * emaDraftStepMs;
                    // Conservative agreement factor (DSpark top-k probability slightly overestimates target P(t))
                    const double agree = std::max(0.55, std::min(1.0, (double)step0Conf / std::max(0.15, q0)));
                    const double e1 = 1.0 / (tBase + estRowMs(1u));
                    const double e2 = (1.0 + std::min(0.98, q0 * agree)) / (tBase + estRowMs(2u));
                    const double eT2 = (1.0 + std::min(0.98, (q0 + q1) * agree)) / (tBase + estRowMs(3u));
                    const double eT3 = (step0Dist.n >= 3u)
                        ? ((1.0 + std::min(0.98, (q0 + q1 + q2) * agree)) / (tBase + estRowMs(4u)))
                        : 0.0;
                    NnUint wantB = 0u;
                    if (treeMode == 1) {
                        if (q0 < 0.60 && std::max(eT2, eT3) > std::max(e1, e2))
                            wantB = (eT3 > eT2 && step0Dist.n >= 3u) ? 3u : 2u;
                    } else if (treeMode == 2) {
                        if (q0 < 0.65 && (q0 + q1) >= 0.45) wantB = 2u;
                    } else if (treeMode == 3) {
                        if (q0 < 0.65 && step0Dist.n >= 3u && (q0 + q1 + q2) >= 0.50) wantB = 3u;
                    }
                    if (wantB >= 2u) {
                        treeBranches = wantB;
                        draft.clear();
                        draftDists.clear();
                        draftConfs.clear();
                        for (NnUint b = 0u; b < wantB; b++)
                            draft.push_back(step0Dist.tokens[b]);
                    }
                }
            }
        } else if (mtpDraft > 0u && limit > 0u) {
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

        if (soMatcher != nullptr && soMatcher->isConstrained() && dsparkBlockSize == 0u && !draft.empty()) {
            const size_t ck = soMatcher->checkpoint();
            size_t keep = 0u;
            while (keep < draft.size() && soMatcher->acceptToken(draft[keep])) {
                keep++;
                if (soMatcher->isFinished()) break;
            }
            soMatcher->rollback(ck);
            draft.resize(keep);
            if (draftDists.size() > keep) draftDists.resize(keep);
        }

        const auto tVerify0 = std::chrono::steady_clock::now();
        const NnUint batch = 1u + (NnUint)draft.size();
        inference->setTreeMode(treeBranches > 0u ? 1u : 0u);
        inference->setBatchSize(batch);
        inference->setPosition(pos);
        inference->setToken(0, token);
        for (NnUint i = 0; i < draft.size(); i++)
            inference->setToken(i + 1u, draft[i]);
        inference->forward();
        const auto tVerify1 = std::chrono::steady_clock::now();
        inference->setTreeMode(0u);
        inference->setBatchSize(1u);

        out.clear();
        NnUint a = 0u;
        if (treeBranches > 0u) {
            // 100% lossless mini-tree verification: sample exact next0 ~ P_0, accept matching branch b in [1..treeBranches]!
            const int next0 = pickConstrained(0u);
            if (soMatcher != nullptr) soMatcher->acceptToken(next0);
            if (sampler->hasPenalties()) sampler->pushTempToken(next0);
            out.push_back(next0);
            if (!(soMatcher != nullptr && soMatcher->isFinished())) {
                for (NnUint b = 1u; b <= treeBranches; b++) {
                    if (draft[b - 1u] == next0) {
                        const int next1 = pickConstrained(b);
                        if (soMatcher != nullptr) soMatcher->acceptToken(next1);
                        out.push_back(next1);
                        pendingTreeCommitBranch = b;
                        pendingTreeCommitPos = pos + 1u;
                        pendingTreeCommitToken = (NnUint)next0;
                        a = 1u;
                        break;
                    }
                }
            }
        } else {
            for (;;) {
                const bool soActive = (soMatcher != nullptr && soMatcher->isConstrained() && !soMatcher->isFinished());
                if (a < draft.size() && useSampledDraft && a < draftDists.size() && draftDists[a].n > 0u) {
                    const float *rowLogits = inference->outputPipe + (NnSize)a * header->vocabSize;
                    int pToks[256];
                    float pProbs[256];
                    const unsigned int pN = soActive
                        ? soMatcher->getConstrainedProbs(rowLogits, nNodes, topKLogits, compactLogits, sampler, false, pToks, pProbs, 256u)
                        : sampler->getTopKProbs(rowLogits, nNodes, topKLogits, pToks, pProbs);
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
                        if (soMatcher != nullptr) soMatcher->acceptToken(dTok);
                        if (sampler->hasPenalties()) sampler->pushTempToken(dTok);
                        out.push_back(dTok);
                        a++;
                        if (soMatcher != nullptr && soMatcher->isFinished()) break;
                        continue;
                    }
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
                    if (soMatcher != nullptr) soMatcher->acceptToken(nextTok);
                    out.push_back(nextTok);
                    break;
                }
                const int next = pickConstrained(a);
                if (soMatcher != nullptr) soMatcher->acceptToken(next);
                if (sampler->hasPenalties()) sampler->pushTempToken(next);
                out.push_back(next);
                if (soMatcher != nullptr && soMatcher->isFinished()) break;
                if (a < draft.size() && draft[a] == next)
                    a++;
                else
                    break;
            }
        }
        if (sampler->hasPenalties()) sampler->clearTempTokens();

        nForwards++;
        nDrafted += (treeBranches > 0u) ? 1u : (NnUint)draft.size();
        nAccepted += a;
        nTokens += out.size();

        const double draftMs = std::chrono::duration<double, std::milli>(tVerify0 - tDraft0).count();
        const double verifyMs = std::chrono::duration<double, std::milli>(tVerify1 - tVerify0).count();
        if (batch >= 1u && batch <= 16u && verifyMs >= 10.0 && verifyMs <= 600.0) {
            // 3-parameter concave latency model: tracks r=1 fast path separately from r>=2 batched slope
            if (batch == 1u) {
                emaT1 = std::max(15.0, std::min(200.0, 0.85 * emaT1 + 0.15 * verifyMs));
            } else {
                const double x2 = (double)(batch - 2u);
                const double pred2 = emaT2 + emaBatchSlope * x2;
                const double err2 = std::max(-30.0, std::min(30.0, verifyMs - pred2));
                const double denom2 = 1.0 + 0.15 * x2 * x2;
                emaT2 = std::max(emaT1 + 2.0, std::min(250.0, emaT2 + (0.06 / denom2) * err2));
                if (batch > 2u)
                    emaBatchSlope = std::max(3.0, std::min(35.0, emaBatchSlope + (0.04 * x2 / denom2) * err2));
            }
            // Keep legacy 2-param linear model updated for auto_lin comparison
            const double x = (double)(batch - 1u);
            const double pred = emaT0 + emaSlope * x;
            const double err = std::max(-30.0, std::min(30.0, verifyMs - pred));
            const double denom = 1.0 + 0.15 * x * x;
            emaT0 = std::max(15.0, std::min(200.0, emaT0 + (0.04 / denom) * err));
            if (batch > 1u)
                emaSlope = std::max(4.0, std::min(40.0, emaSlope + (0.03 * x / denom) * err));
        }
        if (isDspark && p2StepsRun > 0u && draftMs >= 1.0 && draftMs <= 100.0) {
            const double estBase = std::max(1.0, draftMs - (double)(p2StepsRun - 1u) * emaDraftStepMs);
            emaDraftBaseMs = 0.90 * emaDraftBaseMs + 0.10 * estBase;
        }
        if (!draftConfs.empty()) {
            const NnUint nCheck = std::min<NnUint>(a + 1u, (NnUint)draftConfs.size());
            for (NnUint j = 0u; j < nCheck; j++) {
                const double obs = (j < a) ? 1.0 : 0.0;
                emaConfPred = 0.95 * emaConfPred + 0.05 * (double)draftConfs[j];
                emaConfAct = 0.95 * emaConfAct + 0.05 * obs;
                if (j < 8u) {
                    emaConfPredStep[j] = 0.94 * emaConfPredStep[j] + 0.06 * (double)draftConfs[j];
                    emaConfActStep[j] = 0.94 * emaConfActStep[j] + 0.06 * obs;
                    stepConfCnt[j]++;
                }
            }
        }

        if (stats != nullptr) {
            stats->batchRows = batch;
            stats->drafted = (treeBranches > 0u) ? 1u : (NnUint)draft.size();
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
    StructuredOutputMatcher *soMatcher;
    bool greedy;
    bool compactLogits;
    NnUint topKLogits;
    NnUint nBatches;
    NnUint nNodes;
    NnUint maxDraft;
    NnUint suffixMaxDraft;
    const char *suffixMaxFile;
    NnUint mtpDraft;
    bool isDspark;
    NnUint dsparkBlockSize;
    NnUint dsparkNoiseToken;
    float mtpMinMargin;
    float dsparkMinConf;
    bool dsparkAutoConf;
    const char *dsparkConfFile;
    float margin;
    double emaT0;
    double emaSlope;
    inline double estRowMs(NnUint r, bool useCurve = true) const {
        if (!useCurve || r == 0u) return emaT0 + emaSlope * (double)(r > 0u ? (r - 1u) : 0u);
        if (r == 1u) return emaT1;
        return emaT2 + emaBatchSlope * (double)(r - 2u);
    }
    double emaT1;
    double emaT2;
    double emaBatchSlope;
    double emaConfPredStep[8];
    double emaConfActStep[8];
    NnUint stepConfCnt[8];
    double emaDraftBaseMs;
    double emaDraftStepMs;
    double emaConfPred;
    double emaConfAct;
    NnUint pendingTreeCommitBranch;
    NnUint pendingTreeCommitPos;
    NnUint pendingTreeCommitToken;
    std::vector<int> draft;
    std::vector<DraftDist> draftDists;
    std::vector<float> draftConfs;
    SuffixHashIndex histIdx;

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

    // Extended O(1) hash-indexed suffix lookup strictly within current conversation hist (zero stale cross-request drift!).
    // m=2 -> up to 3; m=3..4 -> up to baseLimit (5); m=5 -> up to min(lookupLimit, 8); m>=6 -> up to lookupLimit (10..12).
    NnUint lookupExtended(NnUint lookupLimit, NnUint baseLimit) {
        if (lookupLimit == 0u || hist.size() < 3u) return 0u;
        const NnUint maxMatch = 16u;
        histIdx.sync(hist);
        size_t bestPos = 0u;
        const NnUint bestLen = histIdx.findLongest(hist, maxMatch, bestPos);
        if (bestLen >= 3u) {
            NnUint want = lookupLimit;
            if (bestLen <= 4u) want = std::min(lookupLimit, baseLimit);
            else if (bestLen == 5u) want = std::min(lookupLimit, 8u);
            const size_t sLen = hist.size();
            for (size_t j = bestPos + 1u; j < sLen && draft.size() < want; j++)
                draft.push_back(hist[j]);
            return bestLen;
        }
        const long len = (long)hist.size();
        const long minI = std::max<long>(0, len - 512);
        const NnUint want2 = std::min(baseLimit, 3u);
        for (long i = len - 3; i >= minI; i--) {
            if (hist[i] == hist[len - 2] && hist[i + 1] == hist[len - 1]) {
                for (long j = i + 2; j < len && draft.size() < want2; j++)
                    draft.push_back(hist[j]);
                return 2u;
            }
        }
        return 0u;
    }

    int argmax(NnUint row) {
        const NnUint vocab = header->vocabSize;
        const float *l = inference->outputPipe + (NnSize)row * vocab;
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

    int pickConstrained(NnUint row) {
        if (soMatcher != nullptr && soMatcher->isConstrained() && !soMatcher->isFinished()) {
            const float *rowLogits = inference->outputPipe + (NnSize)row * header->vocabSize;
            const bool isGr = greedy || (sampler != nullptr && sampler->getTemp() <= 0.0f);
            return soMatcher->sampleToken(rowLogits, nNodes, topKLogits, compactLogits, sampler, isGr);
        }
        return pick(row);
    }
};

#endif
