#pragma once

#include <chrono>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <deque>
#include <mutex>
#include <sstream>
#include <string>
#include <vector>
#if !defined(_WIN32)
#include <unistd.h>
#include <dirent.h>
#endif

#include "app.hpp"
#include "json.hpp"
#include "spec-drafter.hpp"

struct MetricsSample {
    double tps;
    double comp;
    double sync;
    double draft;
    double acc;
    double netMBs;
    NnUint rows;
};

struct CompletedReqRecord {
    unsigned long long id;
    std::string timeStr;
    NnUint prompt;
    NnUint cached;
    NnUint output;
    double ttftMs;
    double prefillTps;
    double decodeTps;
    double acceptPct;
    double tokPerFwd;
};

struct LocalHostStats {
    std::string name;
    double cpuPct;
    double ramUsedGb;
    double ramTotalGb;
    double netTxMBs;
    double netRxMBs;
    unsigned long long prevCpuTotal;
    unsigned long long prevCpuIdle;
    unsigned long long prevTxBytes;
    unsigned long long prevRxBytes;
    std::chrono::steady_clock::time_point prevNetTime;
    std::string nicName;
    bool initialized;

    LocalHostStats()
        : cpuPct(0.0), ramUsedGb(0.0), ramTotalGb(0.0), netTxMBs(0.0), netRxMBs(0.0),
          prevCpuTotal(0), prevCpuIdle(0), prevTxBytes(0), prevRxBytes(0), initialized(false) {
#if !defined(_WIN32)
        char buf[128];
        if (gethostname(buf, sizeof(buf) - 1) == 0) {
            buf[sizeof(buf) - 1] = '\0';
            name = buf;
        } else {
            name = "root";
        }
        const char *preferred = "ens3f0";
        std::string testPath = std::string("/sys/class/net/") + preferred + "/statistics/tx_bytes";
        FILE *tf = std::fopen(testPath.c_str(), "r");
        if (tf != nullptr) {
            std::fclose(tf);
            nicName = preferred;
        } else {
            DIR *d = opendir("/sys/class/net");
            if (d != nullptr) {
                struct dirent *ent;
                while ((ent = readdir(d)) != nullptr) {
                    if (ent->d_name[0] == '.' || std::strcmp(ent->d_name, "lo") == 0) continue;
                    nicName = ent->d_name;
                    break;
                }
                closedir(d);
            }
        }
#else
        name = "root";
#endif
    }

    void sample() {
#if !defined(_WIN32)
        FILE *f = std::fopen("/proc/stat", "r");
        if (f != nullptr) {
            unsigned long long u=0, n=0, s=0, id=0, io=0, irq=0, sirq=0, st=0;
            if (std::fscanf(f, "cpu %llu %llu %llu %llu %llu %llu %llu %llu",
                    &u, &n, &s, &id, &io, &irq, &sirq, &st) >= 4) {
                unsigned long long total = u + n + s + id + io + irq + sirq + st;
                unsigned long long idle = id + io;
                if (initialized && total > prevCpuTotal) {
                    unsigned long long dt = total - prevCpuTotal;
                    unsigned long long di = idle - prevCpuIdle;
                    cpuPct = 100.0 * (double)(dt > di ? dt - di : 0) / (double)dt;
                }
                prevCpuTotal = total;
                prevCpuIdle = idle;
            }
            std::fclose(f);
        }
        f = std::fopen("/proc/meminfo", "r");
        if (f != nullptr) {
            char key[64];
            unsigned long long val = 0, memTotalKb = 0, memAvailKb = 0;
            while (std::fscanf(f, "%63[^:]: %llu kB\n", key, &val) == 2) {
                if (std::strcmp(key, "MemTotal") == 0) memTotalKb = val;
                else if (std::strcmp(key, "MemAvailable") == 0) memAvailKb = val;
                if (memTotalKb && memAvailKb) break;
            }
            std::fclose(f);
            if (memTotalKb > 0) {
                ramTotalGb = (double)memTotalKb / (1024.0 * 1024.0);
                ramUsedGb = (double)(memTotalKb > memAvailKb ? memTotalKb - memAvailKb : 0) / (1024.0 * 1024.0);
            }
        }
        auto now = std::chrono::steady_clock::now();
        if (!nicName.empty()) {
            unsigned long long tx = 0, rx = 0;
            std::string ptx = "/sys/class/net/" + nicName + "/statistics/tx_bytes";
            std::string prx = "/sys/class/net/" + nicName + "/statistics/rx_bytes";
            FILE *ftx = std::fopen(ptx.c_str(), "r");
            if (ftx) { if (std::fscanf(ftx, "%llu", &tx) != 1) tx = 0; std::fclose(ftx); }
            FILE *frx = std::fopen(prx.c_str(), "r");
            if (frx) { if (std::fscanf(frx, "%llu", &rx) != 1) rx = 0; std::fclose(frx); }
            if (initialized) {
                double dtSec = std::chrono::duration<double>(now - prevNetTime).count();
                if (dtSec > 0.05) {
                    netTxMBs = (tx >= prevTxBytes ? (double)(tx - prevTxBytes) : 0.0) / (dtSec * 1048576.0);
                    netRxMBs = (rx >= prevRxBytes ? (double)(rx - prevRxBytes) : 0.0) / (dtSec * 1048576.0);
                }
            }
            prevTxBytes = tx;
            prevRxBytes = rx;
        }
        prevNetTime = now;
        initialized = true;
#endif
    }
};

class MetricsCollector {
private:
    std::mutex mtx;
    std::chrono::steady_clock::time_point startTime;

    std::string modelName;
    std::string modelArch;
    NnUint dim, layers, experts, activeExperts, maxSeqLen;
    std::string weightType, syncType;
    NnUint nNodes, nHosts, nThreads;
    bool pairedReduce;
    std::string logitsMode;
    NnUint maxDraft;
    float mtpMargin;

    std::string state;
    double liveDecodeTps;
    double lastDecodeTps;
    double emaDecodeTps;
    double livePrefillTps;
    double lastTtftMs;
    double avgComputeMs;
    double avgSyncMs;
    double liveNetMBs;
    double liveNetKbPerFwd;

    unsigned long long totalRequests;
    unsigned long long totalPromptTokens;
    unsigned long long totalCachedTokens;
    unsigned long long totalGenTokens;
    unsigned long long totalForwards;
    unsigned long long totalDrafted;
    unsigned long long totalAccepted;
    unsigned long long totalDraftSteps;
    double totalDraftMs;
    double peakDecodeTps;
    unsigned long long cacheHits;
    NnUint ctxPos;

    unsigned long long batchCount[17];
    double batchMsSum[17];

    std::deque<MetricsSample> series;
    std::deque<CompletedReqRecord> recent;
    LocalHostStats hostStats;

    static std::string nowTimeStr() {
        std::time_t t = std::time(nullptr);
        struct tm tmBuf;
#if defined(_WIN32)
        localtime_s(&tmBuf, &t);
#else
        localtime_r(&t, &tmBuf);
#endif
        char buf[16];
        std::snprintf(buf, sizeof(buf), "%02d:%02d:%02d", tmBuf.tm_hour, tmBuf.tm_min, tmBuf.tm_sec);
        return std::string(buf);
    }

public:
    MetricsCollector(AppCliArgs *args, LlmHeader *header, NnNetwork *network, SpecDrafter *drafter)
        : startTime(std::chrono::steady_clock::now()),
          state("idle"), liveDecodeTps(0.0), lastDecodeTps(0.0), emaDecodeTps(0.0), livePrefillTps(0.0),
          lastTtftMs(0.0), avgComputeMs(0.0), avgSyncMs(0.0), liveNetMBs(0.0), liveNetKbPerFwd(0.0),
          totalRequests(0), totalPromptTokens(0), totalCachedTokens(0), totalGenTokens(0),
          totalForwards(0), totalDrafted(0), totalAccepted(0), totalDraftSteps(0),
          totalDraftMs(0.0), peakDecodeTps(0.0), cacheHits(0), ctxPos(0) {
        std::memset(batchCount, 0, sizeof(batchCount));
        std::memset(batchMsSum, 0, sizeof(batchMsSum));

        const char *slash = std::strrchr(args->modelPath, '/');
        modelName = slash ? (slash + 1) : args->modelPath;
        const LlmModel::Summary sum = resolveLlmModel(header->magic).summary(header);
        modelArch = sum.arch;
        dim = sum.dim;
        layers = sum.nLayers;
        experts = sum.nExperts;
        activeExperts = sum.nActiveExperts;
        maxSeqLen = header->seqLen;
        weightType = floatTypeToString(header->weightType);
        syncType = floatTypeToString(header->syncType);
        nNodes = network != nullptr ? (network->nSockets + 1u) : 1u;
        pairedReduce = network != nullptr && network->pairedReduce;
        nHosts = pairedReduce ? (NnUint)network->pairHostLow.size() : nNodes;
        nThreads = args->nThreads;
        if (logitsArgmaxEnabled()) logitsMode = "ARGMAX";
        else if (logitsTopKCount() > 0u) logitsMode = "TOP-K " + std::to_string(logitsTopKCount());
        else logitsMode = "FULL";
        maxDraft = drafter->getMaxDraft();
        mtpMargin = drafter->getMtpMinMargin();
        hostStats.sample();
    }

    void beginPrefill(NnUint cachedTok, bool hit) {
        std::lock_guard<std::mutex> g(mtx);
        state = "prefill";
        if (hit) {
            cacheHits++;
            totalCachedTokens += cachedTok;
        }
    }

    void finishPrefill(NnUint promptTok, double prefillMs, NnUint newPos) {
        std::lock_guard<std::mutex> g(mtx);
        state = "decoding";
        ctxPos = newPos;
        lastTtftMs = prefillMs;
        if (promptTok > 0u && prefillMs > 0.01)
            livePrefillTps = (double)promptTok / (prefillMs / 1000.0);
        totalPromptTokens += promptTok;
    }

    void recordStep(const SpecStepStats &s, NnUint newPos) {
        std::lock_guard<std::mutex> g(mtx);
        ctxPos = newPos;
        const double totalMs = s.draftMs + s.verifyMs;
        const double tps = totalMs > 0.01 ? ((double)s.emitted / (totalMs / 1000.0)) : 0.0;
        const double accPct = s.drafted > 0u ? (100.0 * (double)s.accepted / (double)s.drafted) : 100.0;
        const double totalBytes = (double)(s.sentBytes + s.recvBytes);
        const double netMBs = totalMs > 0.01 ? (totalBytes / (totalMs * 1048.576)) : 0.0;

        liveDecodeTps = tps;
        emaDecodeTps = (emaDecodeTps <= 0.01) ? tps : (0.78 * emaDecodeTps + 0.22 * tps);
        if (tps > peakDecodeTps && s.emitted >= 2u) peakDecodeTps = tps;
        avgComputeMs = (avgComputeMs <= 0.01) ? s.computeMs : (0.85 * avgComputeMs + 0.15 * s.computeMs);
        avgSyncMs = (avgSyncMs <= 0.01) ? s.syncMs : (0.85 * avgSyncMs + 0.15 * s.syncMs);
        liveNetMBs = netMBs;
        liveNetKbPerFwd = totalBytes / 1024.0;

        totalGenTokens += s.emitted;
        totalForwards += 1u;
        totalDrafted += s.drafted;
        totalAccepted += s.accepted;
        totalDraftSteps += s.draftSteps;
        totalDraftMs += s.draftMs;

        const NnUint r = s.batchRows < 17u ? s.batchRows : 16u;
        batchCount[r]++;
        batchMsSum[r] += s.verifyMs;

        series.push_back(MetricsSample{ tps, s.computeMs, s.syncMs, s.draftMs, accPct, netMBs, s.batchRows });
        if (series.size() > 120u) series.pop_front();
    }

    void finishRequest(NnUint promptTok, NnUint cachedTok, NnUint outTok, double ttftMs, double prefillTps,
        double decodeTps, NnUint reqForwards, NnUint reqDrafted, NnUint reqAccepted, NnUint finalPos) {
        std::lock_guard<std::mutex> g(mtx);
        state = "idle";
        liveDecodeTps = 0.0;
        liveNetMBs = 0.0;
        livePrefillTps = 0.0;
        if (decodeTps > 0.01) lastDecodeTps = decodeTps;
        ctxPos = finalPos;
        totalRequests++;
        if (decodeTps > peakDecodeTps && outTok >= 8u) peakDecodeTps = decodeTps;

        CompletedReqRecord rec;
        rec.id = totalRequests;
        rec.timeStr = nowTimeStr();
        rec.prompt = promptTok;
        rec.cached = cachedTok;
        rec.output = outTok;
        rec.ttftMs = ttftMs;
        rec.prefillTps = prefillTps;
        rec.decodeTps = decodeTps;
        rec.acceptPct = reqDrafted > 0u ? (100.0 * (double)reqAccepted / (double)reqDrafted) : 0.0;
        rec.tokPerFwd = reqForwards > 0u ? ((double)outTok / (double)reqForwards) : 1.0;
        recent.push_back(rec);
        if (recent.size() > 15u) recent.pop_front();
    }

    std::string getState() {
        std::lock_guard<std::mutex> g(mtx);
        return state;
    }

    std::string toJson() {
        std::lock_guard<std::mutex> g(mtx);
        hostStats.sample();
        const double uptimeSec = std::chrono::duration<double>(std::chrono::steady_clock::now() - startTime).count();

        nlohmann::json j;
        j["uptimeSec"] = uptimeSec;
        j["model"] = {
            {"name", modelName}, {"arch", modelArch}, {"dim", dim}, {"layers", layers},
            {"experts", experts}, {"activeExperts", activeExperts},
            {"weightType", weightType}, {"syncType", syncType}
        };
        j["cluster"] = {
            {"nNodes", nNodes}, {"nHosts", nHosts}, {"nThreads", nThreads},
            {"pairedReduce", pairedReduce}, {"logitsMode", logitsMode}
        };
        j["live"] = {
            {"state", state},
            {"decodeTps", liveDecodeTps},
            {"lastDecodeTps", lastDecodeTps},
            {"decodeEmaTps", emaDecodeTps},
            {"prefillTps", livePrefillTps},
            {"ttftMs", lastTtftMs},
            {"avgComputeMs", avgComputeMs},
            {"avgSyncMs", avgSyncMs},
            {"netMBs", liveNetMBs},
            {"netKbPerFwd", liveNetKbPerFwd}
        };
        j["totals"] = {
            {"requests", totalRequests},
            {"promptTokens", totalPromptTokens},
            {"genTokens", totalGenTokens},
            {"forwards", totalForwards},
            {"peakDecodeTps", peakDecodeTps}
        };
        nlohmann::json rowArr = nlohmann::json::array();
        for (NnUint r = 1u; r < 17u; r++) {
            rowArr.push_back({
                {"rows", r},
                {"count", batchCount[r]},
                {"avgMs", batchCount[r] > 0u ? (batchMsSum[r] / (double)batchCount[r]) : 0.0}
            });
        }
        j["mtp"] = {
            {"maxDraft", maxDraft},
            {"margin", mtpMargin},
            {"drafted", totalDrafted},
            {"accepted", totalAccepted},
            {"acceptPct", totalDrafted > 0u ? (100.0 * (double)totalAccepted / (double)totalDrafted) : 0.0},
            {"tokPerFwd", totalForwards > 0u ? ((double)totalGenTokens / (double)totalForwards) : 1.0},
            {"avgDraftStepMs", totalDraftSteps > 0u ? (totalDraftMs / (double)totalDraftSteps) : 0.0},
            {"rows", rowArr}
        };
        j["context"] = {
            {"pos", ctxPos},
            {"maxSeqLen", maxSeqLen},
            {"cacheHits", cacheHits},
            {"cachedTokens", totalCachedTokens}
        };
        j["host"] = {
            {"name", hostStats.name},
            {"cpuPct", hostStats.cpuPct},
            {"ramUsedGb", hostStats.ramUsedGb},
            {"ramTotalGb", hostStats.ramTotalGb},
            {"netTxMBs", hostStats.netTxMBs},
            {"netRxMBs", hostStats.netRxMBs}
        };
        nlohmann::json serArr = nlohmann::json::array();
        for (size_t i = 0; i < series.size(); i++) {
            const MetricsSample &p = series[i];
            serArr.push_back({
                {"tps", p.tps}, {"comp", p.comp}, {"sync", p.sync},
                {"draft", p.draft}, {"acc", p.acc}, {"rows", p.rows}
            });
        }
        j["series"] = serArr;

        nlohmann::json reqArr = nlohmann::json::array();
        for (size_t i = 0; i < recent.size(); i++) {
            const CompletedReqRecord &r = recent[i];
            reqArr.push_back({
                {"id", r.id}, {"time", r.timeStr}, {"prompt", r.prompt}, {"cached", r.cached},
                {"output", r.output}, {"ttftMs", r.ttftMs}, {"prefillTps", r.prefillTps},
                {"decodeTps", r.decodeTps}, {"acceptPct", r.acceptPct}, {"tokPerFwd", r.tokPerFwd}
            });
        }
        j["recent"] = reqArr;
        return j.dump();
    }

    std::string toPrometheus() {
        std::lock_guard<std::mutex> g(mtx);
        std::ostringstream o;
        o << "# HELP dllama_decode_tokens_per_second Live decode throughput\n"
          << "# TYPE dllama_decode_tokens_per_second gauge\n"
          << "dllama_decode_tokens_per_second " << liveDecodeTps << "\n"
          << "# HELP dllama_prefill_tokens_per_second Last prefill throughput\n"
          << "# TYPE dllama_prefill_tokens_per_second gauge\n"
          << "dllama_prefill_tokens_per_second " << livePrefillTps << "\n"
          << "# HELP dllama_ttft_milliseconds Last time-to-first-token in ms\n"
          << "# TYPE dllama_ttft_milliseconds gauge\n"
          << "dllama_ttft_milliseconds " << lastTtftMs << "\n"
          << "# HELP dllama_compute_ms Average compute time per forward in ms\n"
          << "# TYPE dllama_compute_ms gauge\n"
          << "dllama_compute_ms " << avgComputeMs << "\n"
          << "# HELP dllama_sync_ms Average 10GbE sync time per forward in ms\n"
          << "# TYPE dllama_sync_ms gauge\n"
          << "dllama_sync_ms " << avgSyncMs << "\n"
          << "# HELP dllama_context_tokens Active KV context tokens\n"
          << "# TYPE dllama_context_tokens gauge\n"
          << "dllama_context_tokens " << ctxPos << "\n"
          << "# HELP dllama_context_max_tokens Maximum configured context window\n"
          << "# TYPE dllama_context_max_tokens gauge\n"
          << "dllama_context_max_tokens " << maxSeqLen << "\n"
          << "# HELP dllama_mtp_acceptance_ratio Speculative draft acceptance ratio\n"
          << "# TYPE dllama_mtp_acceptance_ratio gauge\n"
          << "dllama_mtp_acceptance_ratio " << (totalDrafted > 0u ? ((double)totalAccepted / (double)totalDrafted) : 0.0) << "\n"
          << "# HELP dllama_requests_total Total completed requests\n"
          << "# TYPE dllama_requests_total counter\n"
          << "dllama_requests_total " << totalRequests << "\n"
          << "# HELP dllama_generated_tokens_total Total generated output tokens\n"
          << "# TYPE dllama_generated_tokens_total counter\n"
          << "dllama_generated_tokens_total " << totalGenTokens << "\n"
          << "# HELP dllama_prompt_tokens_total Total evaluated prompt tokens\n"
          << "# TYPE dllama_prompt_tokens_total counter\n"
          << "dllama_prompt_tokens_total " << totalPromptTokens << "\n";
        return o.str();
    }
};
