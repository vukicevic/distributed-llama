#include <sys/stat.h>
#include <cstdlib>
#include "app.hpp"
#include <cassert>
#include <cstring>
#if !defined(_WIN32)
#include <sys/stat.h>
#endif
#include <string>
#include <stdexcept>
#include <chrono>
#if defined(DLLAMA_VULKAN)
    #include "nn/nn-vulkan.hpp"
#endif

const char *getFileName(const char *path) {
    const char *separator = std::strrchr(path, '/');
    const char *backslash = std::strrchr(path, '\\');
    if (backslash != nullptr && (separator == nullptr || backslash > separator))
        separator = backslash;
    return separator == nullptr ? path : separator + 1;
}

static NnFloatType parseFloatType(char *val) {
    if (std::strcmp(val, "f32") == 0) return F_32;
    if (std::strcmp(val, "f16") == 0) return F_16;
    if (std::strcmp(val, "q40") == 0) return F_Q40;
    if (std::strcmp(val, "q80") == 0) return F_Q80;
    throw std::runtime_error("Invalid float type: " + std::string(val));
}

static ChatTemplateType parseChatTemplateType(char *val) {
    if (std::strcmp(val, "llama2") == 0) return TEMPLATE_LLAMA2;
    if (std::strcmp(val, "llama3") == 0) return TEMPLATE_LLAMA3;
    if (std::strcmp(val, "deepSeek3") == 0) return TEMPLATE_DEEP_SEEK3;
    if (std::strcmp(val, "chatml") == 0) return TEMPLATE_CHATML;
    if (std::strcmp(val, "chatml_thinking") == 0) return TEMPLATE_CHATML_THINKING;
    throw std::runtime_error("Invalid chat template type: " + std::string(val));
}

AppCliArgs AppCliArgs::parse(
    int argc, char* *argv, bool requireMode, const char *extraConfigName
) {
    AppCliArgs args;
    args.info = true;
    args.help = false;
    args.mode = nullptr;
    args.nBatches = 32;
    args.nThreads = 1;
    args.modelPath = nullptr;
    args.tokenizerPath = nullptr;
    args.extraConfigPath = nullptr;
    args.prompt = nullptr;
    args.syncType = F_32;
    args.nWorkers = 0;
    args.workerHosts = nullptr;
    args.workerPorts = nullptr;
    args.host = "0.0.0.0";
    args.port = 9990;
    args.temperature = 0.8f;
    args.topp = 0.9f;
    args.minp = 0.0f;
    args.presencePenalty = 0.0f;
    args.frequencyPenalty = 0.0f;
    args.steps = 0;
    args.specDraft = 0;
    args.seed = (unsigned long long)time(nullptr);
    args.chatTemplateType = TEMPLATE_UNKNOWN;
    args.maxSeqLen = 0;
    args.netTurbo = true;
    args.gpuIndex = -1;
    args.gpuSegmentFrom = -1;
    args.gpuSegmentTo = -1;
    args.benchmark = false;

    int i = 1;
    if (requireMode && argc > 1) {
        args.mode = argv[1];
        i++;
    }
    // First see if any of the args are asking for help/usage and fail fast
    for (int x = 0; x < argc; x++) {
        if ((std::strcmp(argv[x], "--usage") == 0) ||
            (std::strcmp(argv[x], "--help") == 0) ||
            (std::strcmp(argv[x], "-h") == 0)) {
            args.help = true;
            return args;
        }
    }
    for (; i + 1 < argc; i += 2) {
        char *name = argv[i];
        char *value = argv[i + 1];
        if (std::strcmp(name, "--model") == 0) {
            args.modelPath = value;
        } else if (std::strcmp(name, "--tokenizer") == 0) {
            args.tokenizerPath = value;
        } else if (extraConfigName != nullptr && std::strcmp(name, extraConfigName) == 0) {
            args.extraConfigPath = value;
        } else if (std::strcmp(name, "--prompt") == 0) {
            args.prompt = value;
        } else if (std::strcmp(name, "--prompt-file") == 0) {
            FILE *f = std::fopen(value, "rb");
            if (!f) throw std::runtime_error(std::string("Cannot open prompt file: ") + value);
            std::fseek(f, 0, SEEK_END);
            long sz = std::ftell(f);
            std::fseek(f, 0, SEEK_SET);
            char *buf = new char[(size_t)sz + 1u];
            size_t rd = std::fread(buf, 1, (size_t)sz, f);
            buf[rd] = 0;
            std::fclose(f);
            args.prompt = buf;
        } else if (std::strcmp(name, "--buffer-float-type") == 0) {
            args.syncType = parseFloatType(value);
        } else if (std::strcmp(name, "--workers") == 0) {
            int j = i + 1;
            for (; j < argc && argv[j][0] != '-'; j++);
            int count = j - i - 1;

            args.nWorkers = count;
            args.workerHosts = new char*[count];
            args.workerPorts = new NnUint[count];

            for (int s = 0; s < count; s++) {
                char *v = argv[i + 1 + s];
                char *separator = std::strstr(v, ":");
                if (separator == NULL) {
                    throw std::runtime_error("Invalid worker address: " + std::string(v));
                }
                int hostLen = separator - v;
                args.workerHosts[s] = new char[hostLen + 1];
                std::memcpy(args.workerHosts[s], v, hostLen);
                args.workerHosts[s][hostLen] = '\0';
                args.workerPorts[s] = std::atoi(separator + 1);
            }

            i += count - 1;
        } else if (std::strcmp(name, "--port") == 0) {
            args.port = atoi(value);
        } else if (std::strcmp(name, "--host") == 0) {
            args.host = value;
        } else if (std::strcmp(name, "--nthreads") == 0) {
            args.nThreads = atoi(value);
        } else if (std::strcmp(name, "--nbatches") == 0) {
            args.nBatches = atoi(value);
        } else if (std::strcmp(name, "--steps") == 0) {
            args.steps = atoi(value);
        } else if (std::strcmp(name, "--spec-draft") == 0) {
            args.specDraft = atoi(value);
        } else if (std::strcmp(name, "--temperature") == 0) {
            args.temperature = atof(value);
        } else if (std::strcmp(name, "--topp") == 0) {
            args.topp = atof(value);
        } else if (std::strcmp(name, "--minp") == 0 || std::strcmp(name, "--min-p") == 0) {
            args.minp = atof(value);
        } else if (std::strcmp(name, "--presence-penalty") == 0) {
            args.presencePenalty = atof(value);
        } else if (std::strcmp(name, "--frequency-penalty") == 0) {
            args.frequencyPenalty = atof(value);
        } else if (std::strcmp(name, "--seed") == 0) {
            args.seed = atoll(value);
        } else if (std::strcmp(name, "--chat-template") == 0) {
            args.chatTemplateType = parseChatTemplateType(value);
        } else if (std::strcmp(name, "--max-seq-len") == 0) {
            args.maxSeqLen = (unsigned int)atoi(value);
        } else if (std::strcmp(name, "--gpu-index") == 0) {
            args.gpuIndex = atoi(value);
        } else if (std::strcmp(name, "--gpu-segments") == 0) {
            char *separator = std::strstr(value, ":");
            if (separator == NULL)
                throw std::runtime_error("GPU segments expected in the format <from>:<to>");
            args.gpuSegmentFrom = atoi(value);
            args.gpuSegmentTo = atoi(separator + 1);
        } else if (std::strcmp(name, "--net-turbo") == 0) {
            args.netTurbo = atoi(value) == 1;
        } else {
            throw std::runtime_error("Unknown option: " + std::string(name));
        }
    }

    if (args.nThreads < 1)
        throw std::runtime_error("Number of threads must be at least 1");
    if (args.nBatches < 1)
        throw std::runtime_error("Number of batches must be at least 1");
    return args;
}

AppCliArgs::~AppCliArgs() {
    if (workerHosts != nullptr) {
        for (NnUint i = 0; i < nWorkers; i++)
            delete[] workerHosts[i];
        delete[] workerHosts;
    }
    if (workerPorts != nullptr)
        delete[] workerPorts;
}

static std::vector<NnExecutorDevice> resolveDevices(AppCliArgs *args, NnNetConfig *netConfig, NnNodeConfig *nodeConfig, NnNetExecution *netExecution) {
    std::vector<NnExecutorDevice> devices;

    if (args->gpuIndex >= 0) {
#if defined(DLLAMA_VULKAN)
        devices.push_back(NnExecutorDevice(
            new NnVulkanDevice(args->gpuIndex, netConfig, nodeConfig, netExecution),
            args->gpuSegmentFrom,
            args->gpuSegmentTo
        ));
#else
        throw std::runtime_error("This build does not support GPU");
#endif
    }

    if (args->gpuIndex < 0 || (args->gpuSegmentFrom >= 0 && args->gpuSegmentTo >= 0)) {
        devices.push_back(NnExecutorDevice(new NnCpuDevice(netConfig, nodeConfig, netExecution), -1, -1));
    }
    return devices;
}

RootLlmInference::RootLlmInference(LlmGraph *graph, NnNetExecution *execution, NnExecutor *executor, NnNetwork *network) {
    assert(graph->tokenPipeIndex != UINT_MAX);
    assert(graph->positionPipeIndex != UINT_MAX);
    assert(graph->outputPipeIndex != UINT_MAX);

    this->header = graph->header;
    this->tokenPipe = (float *)execution->pipes[graph->tokenPipeIndex];
    this->positionPipe = (float *)execution->pipes[graph->positionPipeIndex];
    this->outputPipe = (float *)execution->pipes[graph->outputPipeIndex];
    this->dsparkConfPipe = (graph->dsparkConfPipeIndex != UINT_MAX) ? (float *)execution->pipes[graph->dsparkConfPipeIndex] : nullptr;
    this->execution = execution;
    this->executor = executor;
    this->network = network; // May be nullptr!
    std::memset(&controlPacket, 0, sizeof(controlPacket));
}

void RootLlmInference::setProgram(NnUint program) {
    controlPacket.program = program;
}

void RootLlmInference::setBatchSize(NnUint batchSize) {
    execution->setBatchSize(batchSize);
    controlPacket.batchSize = batchSize;
}

void RootLlmInference::setTreeMode(NnUint mode) {
    controlPacket.treeMode = mode;
}

void RootLlmInference::setTreeCommit(NnUint branch, NnUint commitPos, NnUint commitTok) {
    controlPacket.treeCommitBranch = branch;
    controlPacket.treeCommitPos = commitPos;
    controlPacket.treeCommitToken = commitTok;
}

void RootLlmInference::syncKvSlot(NnUint saveSlot, NnUint saveLen, NnUint loadSlot, NnUint flags, NnUint snapSlot) {
    LlmControlPacket pkt;
    std::memset(&pkt, 0, sizeof(pkt));
    pkt.batchSize = 1u;
    pkt.program = LLM_PROGRAM_KV_SLOT;
    pkt.kvSaveSlot = saveSlot;
    pkt.kvSaveLen = saveLen;
    pkt.kvLoadSlot = loadSlot;
    pkt.kvSlotFlags = flags;
    pkt.kvSnapSlot = snapSlot;
    if (network != nullptr)
        network->writeAll(&pkt, sizeof(LlmControlPacket));
    dsv4ExecuteKvSlotOp(saveSlot, saveLen, loadSlot, flags, snapSlot);
}

void RootLlmInference::setPosition(NnUint position) {
    assert(position >= 0);
    assert(position + (controlPacket.treeMode ? 1u : (execution->batchSize - 1u)) < header->seqLen);

    controlPacket.position = position;
    if (controlPacket.treeMode != 0u) {
        positionPipe[0] = (float)position;
        for (NnUint i = 1u; i < execution->batchSize; i++)
            positionPipe[i] = (float)(position + 1u);
    } else {
        for (NnUint i = 0; i < execution->batchSize; i++)
            positionPipe[i] = (float)(position + i);
    }
}

void RootLlmInference::setToken(NnUint batchIndex, NnUint token) {
    assert(batchIndex >= 0 && batchIndex < execution->batchSize);
    tokenPipe[batchIndex] = (float)token;
    if (batchIndex < LLM_CONTROL_MAX_TOKENS)
        controlPacket.tokens[batchIndex] = token;
}

struct Dsv4MoePiState {
    bool prefillOnly = false;
    bool piEnabled = false;
    float targetK = 6.0f;
    float kp = 0.20f;
    float ki = 0.06f;
    float baseP = 0.85f;
    float integral = 0.0f;
    float curTopP = 1.0f;
    NnUint minK = 6u;
    NnUint edgeProtect = 0u;
    time_t lastMtime = 0;
    long lastMtimeNs = 0;
};
static Dsv4MoePiState gMoePi;

static void formatMoeDesc() {
    const char *pf = gMoePi.prefillOnly ? "pf+" : "";
    if (gMoePi.piEnabled) {
        std::snprintf(gDsv4MoeModeDesc, sizeof(gDsv4MoeModeDesc),
            "%spi(T=%.2f p=%.3f minK=%u ep=%u)", pf, gMoePi.targetK, gMoePi.curTopP, gMoePi.minK, gMoePi.edgeProtect);
    } else if (gMoePi.curTopP >= 0.9999f) {
        std::snprintf(gDsv4MoeModeDesc, sizeof(gDsv4MoeModeDesc), "off");
    } else if (gMoePi.curTopP <= 0.0001f) {
        std::snprintf(gDsv4MoeModeDesc, sizeof(gDsv4MoeModeDesc),
            "%sfixedK=%u(ep=%u)", pf, gMoePi.minK, gMoePi.edgeProtect);
    } else {
        std::snprintf(gDsv4MoeModeDesc, sizeof(gDsv4MoeModeDesc),
            "%stopP=%.3f(minK=%u ep=%u)", pf, gMoePi.curTopP, gMoePi.minK, gMoePi.edgeProtect);
    }
}

static void refreshMoeTopP(float &outTopP, NnUint &outMinK, NnUint &outEdgeProtect) {
    static auto lastCheck = std::chrono::steady_clock::now() - std::chrono::seconds(1);
    const auto now = std::chrono::steady_clock::now();
    if (std::chrono::duration_cast<std::chrono::milliseconds>(now - lastCheck).count() >= 200) {
        lastCheck = now;
        const char *path = std::getenv("DLLAMA_MOE_TOPP_FILE");
        if (path == nullptr || path[0] == 0) path = "/tmp/moe_topp.txt";
        struct stat st{};
        if (stat(path, &st) == 0) {
            if (st.st_mtime != gMoePi.lastMtime || st.st_mtim.tv_nsec != gMoePi.lastMtimeNs) {
                gMoePi.lastMtime = st.st_mtime;
                gMoePi.lastMtimeNs = st.st_mtim.tv_nsec;
                FILE *f = std::fopen(path, "r");
                if (f != nullptr) {
                    char line[256] = {};
                    if (std::fgets(line, sizeof(line), f) != nullptr) {
                        const char *p = line;
                        while (*p == ' ' || *p == '\t') p++;
                        bool pfOnly = false;
                        if ((p[0] == 'p' || p[0] == 'P') && (p[1] == 'f' || p[1] == 'F') && (p[2] == ' ' || p[2] == '\t')) {
                            pfOnly = true;
                            p += 3;
                            while (*p == ' ' || *p == '\t') p++;
                        }
                        if ((p[0] == 'p' || p[0] == 'P') && (p[1] == 'i' || p[1] == 'I') && (p[2] == ' ' || p[2] == '\t')) {
                            float tk = 4.5f, kp = 0.20f, ki = 0.06f;
                            unsigned int mk = 3u, ep = 0u;
                            int n = std::sscanf(p + 2, "%f %u %u %f %f", &tk, &mk, &ep, &kp, &ki);
                            if (n >= 1) {
                                if (tk < 1.0f) tk = 1.0f;
                                if (tk > 6.0f) tk = 6.0f;
                                if (mk < 1u) mk = 1u;
                                if (mk > 6u) mk = 6u;
                                if (ep > 16u) ep = 16u;
                                gMoePi.prefillOnly = pfOnly;
                                gMoePi.piEnabled = (tk < 5.99f);
                                gMoePi.targetK = tk;
                                gMoePi.minK = mk;
                                gMoePi.edgeProtect = ep;
                                gMoePi.kp = kp;
                                gMoePi.ki = ki;
                                gMoePi.integral = 0.0f;
                                gMoePi.baseP = std::max(0.30f, std::min(0.96f, 0.50f + 0.50f * (tk / 6.0f)));
                                gMoePi.curTopP = gMoePi.piEnabled ? gMoePi.baseP : 1.0f;
                            }
                        } else {
                            float tp = 1.0f;
                            unsigned int mk = 4u, ep = 0u;
                            int n = std::sscanf(p, "%f %u %u", &tp, &mk, &ep);
                            if (n >= 1) {
                                if (tp < 0.0f) tp = 0.0f;
                                if (tp > 1.0f) tp = 1.0f;
                                if (n == 1) mk = (tp >= 0.9999f) ? 6u : 4u;
                                if (mk < 1u) mk = 1u;
                                if (mk > 6u) mk = 6u;
                                if (ep > 16u) ep = 16u;
                                gMoePi.prefillOnly = pfOnly;
                                gMoePi.piEnabled = false;
                                gMoePi.curTopP = tp;
                                gMoePi.minK = mk;
                                gMoePi.edgeProtect = ep;
                            }
                        }
                    }
                    std::fclose(f);
                    formatMoeDesc();
                }
            }
        } else {
            gMoePi.prefillOnly = false;
            gMoePi.piEnabled = false;
            gMoePi.curTopP = 1.0f;
            gMoePi.minK = 6u;
            gMoePi.edgeProtect = 0u;
            gMoePi.lastMtime = 0;
            gMoePi.lastMtimeNs = 0;
            formatMoeDesc();
        }
    }
    outTopP = gMoePi.curTopP;
    outMinK = gMoePi.minK;
    outEdgeProtect = gMoePi.edgeProtect;
}

static void updateMoePiAfterForward(unsigned long long prevSum, unsigned long long prevCnt) {
    if (!gMoePi.piEnabled) return;
    unsigned long long curSum = 0u, curCnt = 0u;
    dsv4GetMoeRawStats(&curSum, &curCnt);
    if (curCnt <= prevCnt) return;
    const double stepAvgK = (double)(curSum - prevSum) / (double)(curCnt - prevCnt);
    const float err = (gMoePi.targetK - (float)stepAvgK) / 6.0f;
    const float candInt = gMoePi.integral + gMoePi.ki * err;
    const float rawP = gMoePi.baseP + gMoePi.kp * err + candInt;
    if ((rawP >= 0.05f && rawP <= 0.9998f) ||
        (rawP < 0.05f && err > 0.0f) ||
        (rawP > 0.9998f && err < 0.0f)) {
        gMoePi.integral = std::max(-0.90f, std::min(0.50f, candInt));
    }
    gMoePi.curTopP = std::max(0.05f, std::min(0.9998f, gMoePi.baseP + gMoePi.kp * err + gMoePi.integral));
    formatMoeDesc();
}

void RootLlmInference::forward() {
    gDsv4TreeCommitBranch = controlPacket.treeCommitBranch;
    gDsv4TreeCommitPos = controlPacket.treeCommitPos;
    gDsv4TreeCommitToken = controlPacket.treeCommitToken;
    refreshMoeTopP(controlPacket.moeTopP, controlPacket.moeMinK, controlPacket.moeEdgeProtect);
    const bool moeActive = (!gMoePi.prefillOnly || moeInPrefill);
    if (!moeActive) {
        controlPacket.moeTopP = 1.0f;
        controlPacket.moeMinK = 6u;
        controlPacket.moeEdgeProtect = 0u;
    }
    gDsv4MoeTopP = controlPacket.moeTopP;
    gDsv4MoeMinK = controlPacket.moeMinK;
    gDsv4MoeEdgeProtect = controlPacket.moeEdgeProtect;
    gDsv4YocoSwaMinPos = controlPacket.yocoSwaMinPos;
    {
        auto readOptUintFile = [](const char *envName, const char *defPath, NnUint defVal) -> NnUint {
            const char *p = std::getenv(envName);
            if (p == nullptr || p[0] == 0) p = defPath;
            FILE *f = std::fopen(p, "r");
            if (f != nullptr) {
                unsigned int v = defVal;
                if (std::fscanf(f, "%u", &v) == 1) { std::fclose(f); return (NnUint)v; }
                std::fclose(f);
            }
            return defVal;
        };
        static const NnUint envBudget = []() -> NnUint {
            const char *v = std::getenv("DLLAMA_MOE_SPEC_BUDGET");
            return (v != nullptr && v[0] != 0) ? (NnUint)std::atoi(v) : 0u;
        }();
        static const NnUint envDsaRef = []() -> NnUint {
            const char *v = std::getenv("DLLAMA_DSA_REFRESH");
            return (v != nullptr && v[0] != 0) ? std::max<NnUint>(1u, (NnUint)std::atoi(v)) : 1u;
        }();
        static const NnUint envSyncQ4 = []() -> NnUint {
            const char *v = std::getenv("DLLAMA_SYNC_Q4");
            return (v != nullptr && v[0] != 0) ? (NnUint)std::atoi(v) : 0u;
        }();
        controlPacket.moeSpecBudget = readOptUintFile("DLLAMA_MOE_SPEC_BUDGET_FILE", "/tmp/moe_spec_budget.txt", envBudget);
        controlPacket.dsaRefreshInterval = std::max<NnUint>(1u, readOptUintFile("DLLAMA_DSA_REFRESH_FILE", "/tmp/dsa_refresh.txt", envDsaRef));
        controlPacket.syncQ4Mode = readOptUintFile("DLLAMA_SYNC_Q4_FILE", "/tmp/sync_q4.txt", envSyncQ4);
        gDsv4MoeSpecBudget = controlPacket.moeSpecBudget;
        gDsv4DsaRefreshInterval = controlPacket.dsaRefreshInterval;
        gNnSyncQ4Mode = controlPacket.syncQ4Mode;
        if (gNnSyncQ4Mode == 2u) nnResetEchoError();
    }
    unsigned long long prevSum = 0u, prevCnt = 0u;
    const bool isMainOrYoco = (controlPacket.program == 0u || controlPacket.program == LLM_PROGRAM_YOCO_PREFILL);
    const bool runPi = (moeActive && gMoePi.piEnabled && isMainOrYoco);
    if (runPi) dsv4GetMoeRawStats(&prevSum, &prevCnt);
    if (network != nullptr)
        network->writeAll(&controlPacket, sizeof(LlmControlPacket));
    executor->forward(controlPacket.program);
    if (isMainOrYoco) {
        if (runPi) updateMoePiAfterForward(prevSum, prevCnt);
        if (controlPacket.program == 0u) {
            controlPacket.treeCommitBranch = 0u;
            gDsv4TreeCommitBranch = 0u;
        }
    }
}

void RootLlmInference::finish() {
    if (network != nullptr) {
        controlPacket.batchSize = 0;
        network->writeAll(&controlPacket, sizeof(LlmControlPacket));
    }
}

WorkerLlmInference::WorkerLlmInference(NnNetExecution *execution, NnNetwork *network) {
    this->isFinished = false;
    this->program = 0u;
    this->execution = execution;
    this->network = network;
    this->positionPipe = (float *)execution->pipes[0];
    this->tokenPipe = (execution->nPipes > 1u) ? (float *)execution->pipes[1] : nullptr;
}

bool WorkerLlmInference::tryReadControlPacket() {
    const unsigned long maxAttempts = 10000;
    if (!network->tryReadWithMaxAttempts(ROOT_SOCKET_INDEX, &controlPacket, sizeof(LlmControlPacket), maxAttempts))
        return false;
    if (controlPacket.batchSize == 0) {
        printf("🛑 Stop signal\n");
        isFinished = true;
        return true;
    }
    if (controlPacket.program == LLM_PROGRAM_KV_SLOT) {
        dsv4ExecuteKvSlotOp(controlPacket.kvSaveSlot, controlPacket.kvSaveLen,
            controlPacket.kvLoadSlot, controlPacket.kvSlotFlags, controlPacket.kvSnapSlot);
        program = LLM_PROGRAM_KV_SLOT;
        return true;
    }
    gDsv4TreeCommitBranch = controlPacket.treeCommitBranch;
    gDsv4TreeCommitPos = controlPacket.treeCommitPos;
    gDsv4TreeCommitToken = controlPacket.treeCommitToken;
    gDsv4MoeTopP = controlPacket.moeTopP;
    gDsv4MoeMinK = controlPacket.moeMinK;
    gDsv4MoeEdgeProtect = controlPacket.moeEdgeProtect;
    gDsv4YocoSwaMinPos = controlPacket.yocoSwaMinPos;
    gDsv4MoeSpecBudget = controlPacket.moeSpecBudget;
    gDsv4DsaRefreshInterval = controlPacket.dsaRefreshInterval > 0u ? controlPacket.dsaRefreshInterval : 1u;
    gNnSyncQ4Mode = controlPacket.syncQ4Mode;
    if (gNnSyncQ4Mode == 2u) nnResetEchoError();
    for (NnUint i = 0; i < controlPacket.batchSize; i++) {
        positionPipe[i] = (controlPacket.treeMode != 0u && i >= 1u)
            ? (float)(controlPacket.position + 1u)
            : (float)(controlPacket.position + i);
        if (tokenPipe != nullptr && i < LLM_CONTROL_MAX_TOKENS)
            tokenPipe[i] = (float)controlPacket.tokens[i];
    }
    execution->setBatchSize(controlPacket.batchSize);
    program = controlPacket.program;
    return true;
}

void runInferenceApp(AppCliArgs *args, void (*handler)(AppInferenceContext *context)) {
    if (args->modelPath == nullptr)
        throw std::runtime_error("Model path must be specified");
    if (args->tokenizerPath == nullptr)
        throw std::runtime_error("Tokenizer path must be specified");

    NnUint nNodes = args->nWorkers + 1;

    const int magic = loadLlmMagic(args->modelPath);
    const LlmModel &model = resolveLlmModel(magic);
    std::unique_ptr<LlmHeader> header = loadLlmHeader(
        model, magic, args->modelPath, args->maxSeqLen, args->syncType);
    // More nodes than KV heads: groups of nodes share a KV head (see kvSliceNodes); the graph rejects unsupported cases.
    if (header->weightType == F_Q40 && header->syncType != F_Q80)
        throw std::runtime_error("This version supports only Q40 weights with Q80 sync type");

    Tokenizer tokenizer(args->tokenizerPath);
    if (args->info && tokenizer.vocabSize != header->vocabSize)
        printf("Tokenizer vocab size (%d) does not match the model vocab size (%d)\n", tokenizer.vocabSize, header->vocabSize);

    Sampler sampler(tokenizer.vocabSize, args->temperature, args->topp, args->seed);
    sampler.setMinp(args->minp);
    sampler.setPenalties(args->presencePenalty, args->frequencyPenalty);

    header->specDraft = args->specDraft;
    std::unique_ptr<LlmGraph> graph = model.buildGraph(header.get(), nNodes, args->nBatches);

    NnNodeConfig *rootNodeConfig = &graph->nodeConfigs[0];

    if (args->info) {
        tokenizer.printHeader();
        model.printHeader(header.get());
        printNodeRequiredMemory(&graph->netConfig, rootNodeConfig);
    }

    NnNetExecution execution(args->nThreads, &graph->netConfig);

    std::unique_ptr<NnNodeSynchronizer> synchronizer(nullptr);
    std::unique_ptr<NnNetwork> networkPtr(nullptr);
    NnNetwork *network = nullptr;

    if (nNodes == 1) {
        synchronizer.reset(new NnFakeNodeSynchronizer());
    } else {
        networkPtr = NnNetwork::connect(args->nWorkers, args->workerHosts, args->workerPorts);
        network = networkPtr.get();
        synchronizer.reset(new NnNetworkNodeSynchronizer(network, &execution, &graph->netConfig, rootNodeConfig));

        NnRootConfigWriter configWriter(network);
        configWriter.writeToWorkers(&graph->netConfig, graph->nodeConfigs);
    }

    std::vector<NnExecutorDevice> devices = resolveDevices(args, &graph->netConfig, rootNodeConfig, &execution);
    NnExecutor executor(&graph->netConfig, rootNodeConfig, &devices, &execution, synchronizer.get(), args->benchmark);

    auto computeRootModelKey = [&]() -> unsigned long long {
        const char *wc = std::getenv("DLLAMA_WEIGHT_CACHE");
        if (wc == nullptr || wc[0] != '1') return 0ULL;
        unsigned long long h = 14695981039346656037ULL;
        auto mix = [&](const void *data, size_t len) {
            const unsigned char *b = (const unsigned char *)data;
            for (size_t i = 0; i < len; i++) { h ^= b[i]; h *= 1099511628211ULL; }
        };
        auto mixFile = [&](const char *fpath) {
            if (fpath == nullptr || fpath[0] == 0) return;
            mix(fpath, std::strlen(fpath));
#if !defined(_WIN32)
            struct stat st{};
            if (::stat(fpath, &st) == 0) {
                const unsigned long long sz = (unsigned long long)st.st_size;
                const long long mt = (long long)st.st_mtime;
                mix(&sz, sizeof(sz));
                mix(&mt, sizeof(mt));
            }
#endif
        };
        auto mixEnv = [&](const char *k) {
            mix(k, std::strlen(k));
            const char *v = std::getenv(k);
            if (v != nullptr) mix(v, std::strlen(v));
            const char sep = '|';
            mix(&sep, 1);
        };
        mix(&nNodes, sizeof(nNodes));
        mixFile(args->modelPath);
        mixFile(std::getenv("DLLAMA_DSA_MODEL"));
        mixFile(std::getenv("DLLAMA_DSPARK_MODEL"));
        mixFile(std::getenv("DLLAMA_ENGRAM_FILE"));
        mixEnv("DLLAMA_DENSE_Q4");
        mixEnv("DLLAMA_DSPARK_Q4");
        mixEnv("DLLAMA_ROUTER_Q80");
        mixEnv("DLLAMA_DSA_IDX_I8");
        mixEnv("DLLAMA_ENGRAM_RAM");
        mixEnv("DLLAMA_NO_REPACK");
        const char *ablitEdit = std::getenv("DLLAMA_ABLITERATE_EDIT");
        if (ablitEdit != nullptr && ablitEdit[0] != 0 && !(ablitEdit[0] == '0' && ablitEdit[1] == 0)) {
            mixFile(ablitEdit);
            mixEnv("DLLAMA_ABLITERATE_SCALE");
        }
        return (h == 0ULL) ? 1ULL : h;
    };

    const unsigned long long rootModelKey = computeRootModelKey();
    bool weightCacheAllHit = false;
    if (network != nullptr) {
        for (NnUint si = 0u; si < network->nSockets; si++)
            network->write(si, &rootModelKey, sizeof(rootModelKey));
    }
    if (rootModelKey != 0ULL) {
        unsigned char myHit = executor.tryActivateWeightCache(rootModelKey) ? 1u : 0u;
        unsigned char allHit = myHit;
        if (network != nullptr) {
            for (NnUint si = 0u; si < network->nSockets; si++) {
                unsigned char wHit = 0u;
                network->read(si, &wHit, sizeof(wHit));
                if (!wHit) allHit = 0u;
            }
            for (NnUint si = 0u; si < network->nSockets; si++)
                network->write(si, &allHit, sizeof(allHit));
        }
        weightCacheAllHit = (allHit != 0u);
        if (weightCacheAllHit) {
            printf("⚡ Persistent weight cache HIT across all %u sockets (skipping weight streaming!)\n", nNodes);
            fflush(stdout);
            executor.runCachedPostLoadHooks();
            if (network != nullptr) {
                for (NnUint si = 0u; si < network->nSockets; si++) {
                    unsigned char ready = 0u;
                    network->read(si, &ready, sizeof(ready));
                }
            }
        } else if (myHit) {
            executor.invalidateWeightCache();
        }
    }

    if (!weightCacheAllHit) {
        NnRootWeightLoader weightLoader(&executor, network, nNodes);
        model.loadGraph(args->modelPath, graph.get(), &weightLoader);
        if (hasAsyncRepacksPending()) waitAllAsyncRepacks();
        if (rootModelKey != 0ULL)
            executor.commitWeightCache(rootModelKey);
    }

    RootLlmInference inference(graph.get(), &execution, &executor, network);

    if (network != nullptr) {
        network->resetStats();
        if (args->netTurbo) {
            network->setTurbo(true);
            printf("🚁 Network is in non-blocking mode\n");
        }
    }

    AppInferenceContext context;
    context.args = args;
    context.header = header.get();
    context.inference = &inference;
    context.sampler = &sampler;
    context.tokenizer = &tokenizer;
    context.network = network;
    context.executor = &executor;

    handler(&context);

    inference.finish();
}

void runWorkerApp(AppCliArgs *args) {
    for (NnUint attempt = 0; ; attempt++) {
        try {
            std::unique_ptr<NnNetwork> networkPtr = NnNetwork::serve(args->host, args->port);
            NnNetwork *network = networkPtr.get();

            NnWorkerConfigReader configReader(network);
            NnNetConfig netConfig = configReader.readNet();
            std::unique_ptr<NnNetConfig, void(*)(NnNetConfig *)> netConfigPtr(&netConfig, releaseNetConfig);
            NnNodeConfig nodeConfig = configReader.readNode();
            std::unique_ptr<NnNodeConfig, void(*)(NnNodeConfig *)> nodeConfigPtr(&nodeConfig, releaseNodeConfig);

            if (attempt == 0)
                printNodeRequiredMemory(&netConfig, &nodeConfig);

            NnNetExecution execution(args->nThreads, &netConfig);

            std::vector<NnExecutorDevice> devices = resolveDevices(args, &netConfig, &nodeConfig, &execution);
            NnNetworkNodeSynchronizer synchronizer(network, &execution, &netConfig, &nodeConfig);
            // DLLAMA_WORKER_STATS=1: print average compute/sync time per single-token forward every 32 tokens.
            const char *statsEnv = std::getenv("DLLAMA_WORKER_STATS");
            const bool workerStats = statsEnv != nullptr && statsEnv[0] == '1';
            // DLLAMA_WORKER_STATS_BATCH=n: time the forwards of n rows (speculative verification) instead of single ones
            const NnUint statsBatch = std::getenv("DLLAMA_WORKER_STATS_BATCH") ? (NnUint)std::atoi(std::getenv("DLLAMA_WORKER_STATS_BATCH")) : 1u;
            NnExecutor executor(&netConfig, &nodeConfig, &devices, &execution, &synchronizer, workerStats);
            NnUint statsN = 0u;
            unsigned long long statsExec = 0u, statsSync = 0u;

            unsigned long long rootModelKey = 0ULL;
            network->read(ROOT_SOCKET_INDEX, &rootModelKey, sizeof(rootModelKey));
            bool weightCacheAllHit = false;
            if (rootModelKey != 0ULL) {
                unsigned char myHit = executor.tryActivateWeightCache(rootModelKey) ? 1u : 0u;
                network->write(ROOT_SOCKET_INDEX, &myHit, sizeof(myHit));
                unsigned char allHit = 0u;
                network->read(ROOT_SOCKET_INDEX, &allHit, sizeof(allHit));
                weightCacheAllHit = (allHit != 0u);
                if (weightCacheAllHit) {
                    executor.runCachedPostLoadHooks();
                    unsigned char ready = 1u;
                    network->write(ROOT_SOCKET_INDEX, &ready, sizeof(ready));
                } else if (myHit) {
                    executor.invalidateWeightCache();
                }
            }
            if (!weightCacheAllHit) {
                NnWorkerWeightReader weightReader(&executor, network);
                weightReader.read();
                if (rootModelKey != 0ULL)
                    executor.commitWeightCache(rootModelKey);
            }

            WorkerLlmInference inference(&execution, network);
            bool isFirstAttempt = true;
            bool isTurboEnabled = false;
            clock_t startTime;
            while (true) {
                if (isFirstAttempt)
                    startTime = clock();

                if (!inference.tryReadControlPacket()) {
                    if (isTurboEnabled && !isFirstAttempt && clock() - startTime > CLOCKS_PER_SEC) {
                        network->setTurbo(false);
                        isTurboEnabled = false;
                        printf("🚁 Network is in blocking mode\n");
                    }
                    isFirstAttempt = false;
                    continue;
                }
                if (inference.isFinished)
                    break;
                if (inference.program == LLM_PROGRAM_KV_SLOT) {
                    isFirstAttempt = true;
                    continue;
                }

                if (args->netTurbo && !isTurboEnabled) {
                    network->setTurbo(true);
                    isTurboEnabled = true;
                    printf("🚁 Network is in non-blocking mode\n");
                }
                executor.forward(inference.program);
                if (workerStats && execution.batchSize == statsBatch && inference.program == 0u) {
                    statsExec += executor.getTotalTime(STEP_EXECUTE_OP);
                    statsSync += executor.getTotalTime(STEP_SYNC_NODES);
                    if (++statsN == 32u) {
                        executor.printStepTimes(32u);
                        printf("📊 node %u: compute %.2f ms, sync %.2f ms per token (avg of 32)\n", nodeConfig.nodeIndex,
                            statsExec / 32000.0, statsSync / 32000.0);
                        fflush(stdout);
                        statsN = 0u; statsExec = 0u; statsSync = 0u;
                    }
                }
                isFirstAttempt = true;
            }
        } catch (const NnTransferSocketException &e) {
            printf("🚨 Network error: %s\n", e.what());
        } catch (const NnExecutorException &e) {
            printf("🚨 Inference error: %s\n", e.what());
        }
    }
}
