#ifndef APP_HPP
#define APP_HPP

#include "nn/nn-core.hpp"
#include "nn/nn-cpu.hpp"
#include "tokenizer.hpp"
#include "graphs/graph.hpp"

const char *getFileName(const char *path);

class AppCliArgs {
public:
    char *mode;
    NnUint nThreads;
    NnUint nBatches;
    bool info;
    bool help;

    // inference
    char *modelPath;
    char *tokenizerPath;
    char *extraConfigPath;
    char *prompt;
    NnFloatType syncType;
    NnUint nWorkers;
    char **workerHosts;
    NnUint *workerPorts;
    float temperature;
    float topp;
    float minp;
    float presencePenalty;
    float frequencyPenalty;
    NnUint steps;
    NnUint specDraft; // >0: prompt-lookup speculative decoding with up to N draft tokens (greedy only)
    bool benchmark;
    unsigned long long seed;
    ChatTemplateType chatTemplateType;
    NnUint maxSeqLen;
    bool netTurbo;
    int gpuIndex;
    int gpuSegmentFrom;
    int gpuSegmentTo;

    // binding
    const char *host;
    NnUint port;

    static AppCliArgs parse(
        int argc, char **argv, bool requireMode, const char *extraConfigName = nullptr);
    ~AppCliArgs();
};

#define LLM_CONTROL_MAX_TOKENS 64u

typedef struct {
    NnUint position;
    NnUint batchSize; // 0 = stop signal
    NnUint program;   // 0 = the model, 1 = draft block, 2 = DSpark Markov step
    NnUint tokens[LLM_CONTROL_MAX_TOKENS]; // exact batch tokens synced to all workers (Engram RAM + DSpark)
    NnUint treeMode;         // 0 = linear (pos+i), 1 = flat mini-tree (row0=pos, rows 1..batch-1 = pos+1)
    NnUint treeCommitBranch; // 0 = none, 1..3 = commit winning branch w from previous tree at treeCommitPos
    NnUint treeCommitPos;
    NnUint treeCommitToken;
    NnUint kvSaveSlot;       // UINT_MAX = none
    NnUint kvSaveLen;        // committed token count to save
    NnUint kvLoadSlot;       // UINT_MAX = none
    NnUint kvSlotFlags;      // DSV4_KV_SLOT_FLAG_*
    NnUint kvSnapSlot;       // UINT_MAX = none
    float moeTopP;           // 1.0 = disabled (full K), <1.0 = dynamic Top-P pruning
    NnUint moeMinK;          // minimum active experts when moeTopP < 1.0
    NnUint moeEdgeProtect;   // keep first/last N layers at full K
    NnUint yocoSwaMinPos;    // min SWA position for YOCO consumer layers (0 = normal)
    NnUint moeSpecBudget;    // MoE-Spec per-layer unique expert cap during decode verify (0 = off)
    NnUint dsaRefreshInterval; // HKV DSA indexer working-set refresh interval (1 = exact every step)
    NnUint syncQ4Mode;       // 0 = Q8_0 AllReduce, 1 = FWHT-32 Q4_0, 2 = Echo + FWHT-32 Q4_0
} LlmControlPacket;

class RootLlmInference {
public:
    float *outputPipe;
    float *dsparkConfPipe;
private:
    float *tokenPipe;
    float *positionPipe;
    LlmHeader *header;
    NnNetExecution *execution;
    NnExecutor *executor;
    NnNetwork *network;
    LlmControlPacket controlPacket;
    bool moeInPrefill = false;
public:
    RootLlmInference(LlmGraph *graph, NnNetExecution *execution, NnExecutor *executor, NnNetwork *network);
    void setMoePrefill(bool inPrefill) { moeInPrefill = inPrefill; }
    void setYocoSwaMinPos(NnUint minPos) { controlPacket.yocoSwaMinPos = minPos; }
    bool hasYocoPrefill() const { return executor != nullptr && executor->hasYocoPrefill(); }
    void setBatchSize(NnUint batchSize);
    void setPosition(NnUint position);
    void setToken(NnUint batchIndex, NnUint token);
    void setProgram(NnUint program);
    void setTreeMode(NnUint mode);
    void setTreeCommit(NnUint branch, NnUint commitPos, NnUint commitTok);
    void syncKvSlot(NnUint saveSlot, NnUint saveLen, NnUint loadSlot, NnUint flags, NnUint snapSlot);
    void forward();
    void finish();
};

class WorkerLlmInference {
public:
    bool isFinished;
    NnUint program;
private:
    float *positionPipe;
    float *tokenPipe;
    NnNetExecution *execution;
    NnNetwork *network;
    LlmControlPacket controlPacket;
public:
    WorkerLlmInference(NnNetExecution *execution, NnNetwork *network);
    bool tryReadControlPacket();
};

typedef struct {
    AppCliArgs *args;
    LlmHeader *header;
    RootLlmInference *inference;
    Tokenizer *tokenizer;
    Sampler *sampler;
    NnNetwork *network;
    NnExecutor *executor;
} AppInferenceContext;

void runInferenceApp(AppCliArgs *args, void (*handler)(AppInferenceContext *context));
void runWorkerApp(AppCliArgs *args);

#endif
