#include "nn/nn-network.hpp"
#include "nn/nn-quants.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <chrono>
#include <vector>
#include <thread>
#include <atomic>

// Exact DeepSeek-V4.1-Flash Z_SYNC geometry: 8 sockets, dim=5120 -> 160 Q8_0 blocks/row = 5440 B/row
static constexpr NnUint DIM = 5120u;
static constexpr NnUint N_BLOCKS = DIM / Q80_BLOCK_SIZE; // 160
static constexpr NnUint N_NODES = 8u;
static constexpr NnUint N_THREADS = 4u; // >= 3 active threads for NUMA-0 leader

struct BenchHeader {
    NnUint mode;
    NnUint batchSize;
    NnUint iters;
    NnUint warmup;
};

static void fillNodeSlice(std::vector<NnByte> &pipe, NnUint nodeIndex, NnUint batchSize, NnSize batchBytes, NnSize sliceBytes) {
    std::memset(pipe.data(), 0, (NnSize)batchSize * batchBytes);
    float tmp[Q80_BLOCK_SIZE];
    for (NnUint b = 0u; b < batchSize; b++) {
        NnBlockQ80 *dst = (NnBlockQ80 *)(pipe.data() + (NnSize)b * batchBytes + (NnSize)nodeIndex * sliceBytes);
        for (NnUint j = 0u; j < N_BLOCKS; j++) {
            for (NnUint k = 0u; k < Q80_BLOCK_SIZE; k++) {
                int seed = (int)(nodeIndex * 100003u + b * 1009u + j * 37u + k);
                tmp[k] = std::sin((float)seed * 0.0137f) * 0.5f;
            }
            quantizeF32toQ80(tmp, &dst[j], Q80_BLOCK_SIZE, 1u, 0u);
        }
    }
}

static void dequantRow(const NnBlockQ80 *src, std::vector<float> &out) {
    out.resize(DIM);
    for (NnUint j = 0u; j < N_BLOCKS; j++) {
        const float d = CONVERT_F16_TO_F32(src[j].d);
        for (NnUint k = 0u; k < Q80_BLOCK_SIZE; k++)
            out[j * Q80_BLOCK_SIZE + k] = (float)src[j].qs[k] * d;
    }
}

static void runSyncIters(NnNetwork *net, NnUint nodeIndex, std::vector<NnByte> &pipe,
    NnSize batchBytes, NnUint batchSize, NnUint nIters) {
    std::atomic<NnUint> startGen(0u), doneCnt(0u), doneGen(0u);
    std::atomic<bool> stop(false);
    std::vector<std::thread> pool;
    for (NnUint tid = 1u; tid < N_THREADS; tid++) {
        pool.emplace_back([&, tid]() {
            NnUint g = 0u;
            while (true) {
                while (startGen.load(std::memory_order_acquire) == g) {
                    if (stop.load(std::memory_order_relaxed)) return;
                }
                g++;
                net->syncNodeSlicesPairedReduce(nodeIndex, N_NODES, pipe.data(), batchBytes, batchSize, N_THREADS, tid);
                if (doneCnt.fetch_add(1u, std::memory_order_acq_rel) + 1u == N_THREADS - 1u) {
                    doneCnt.store(0u, std::memory_order_relaxed);
                    doneGen.fetch_add(1u, std::memory_order_release);
                }
            }
        });
    }
    for (NnUint it = 0u; it < nIters; it++) {
        const NnUint g = doneGen.load(std::memory_order_relaxed);
        startGen.fetch_add(1u, std::memory_order_release);
        net->syncNodeSlicesPairedReduce(nodeIndex, N_NODES, pipe.data(), batchBytes, batchSize, N_THREADS, 0u);
        while (doneGen.load(std::memory_order_acquire) == g) {}
    }
    stop.store(true, std::memory_order_release);
    for (auto &th : pool) th.join();
}

int main(int argc, char **argv) {
    initQuants();
    if (argc < 2) {
        printf("Usage:\n  %s worker <host> <port> <nodeIndex>\n  %s root <h1:p1> ... <h7:p7>\n", argv[0], argv[0]);
        return 1;
    }
    const NnSize sliceBytes = (NnSize)N_BLOCKS * sizeof(NnBlockQ80);
    const NnSize batchBytes = sliceBytes * N_NODES;

    if (std::strcmp(argv[1], "worker") == 0) {
        const char *host = argv[2];
        const int port = std::atoi(argv[3]);
        const NnUint nodeIndex = (NnUint)std::atoi(argv[4]);
        auto net = NnNetwork::serve(host, port);
        net->setTurbo(true);
        std::vector<NnByte> pipe(64u * batchBytes);
        while (true) {
            BenchHeader hdr{};
            net->read(0u, &hdr, sizeof(hdr));
            if (hdr.batchSize == 0u) break;
            nnSetXdpOverride(hdr.mode == 3u ? 1 : 0); nnSetAllReduceMode(hdr.mode == 3u ? 0 : (int)hdr.mode, 1u);
            fillNodeSlice(pipe, nodeIndex, hdr.batchSize, batchBytes, sliceBytes);
            runSyncIters(net.get(), nodeIndex, pipe, batchBytes, hdr.batchSize, hdr.warmup);
            fillNodeSlice(pipe, nodeIndex, hdr.batchSize, batchBytes, sliceBytes);
            net->writeAck(0u);
            net->readAck(0u);
            runSyncIters(net.get(), nodeIndex, pipe, batchBytes, hdr.batchSize, hdr.iters);
            // Accuracy verification single step
            fillNodeSlice(pipe, nodeIndex, hdr.batchSize, batchBytes, sliceBytes);
            runSyncIters(net.get(), nodeIndex, pipe, batchBytes, hdr.batchSize, 1u);
        }
        return 0;
    }

    // Root mode
    const NnUint nWorkers = (NnUint)(argc - 2);
    std::vector<char *> hosts(nWorkers);
    std::vector<NnUint> ports(nWorkers);
    std::vector<std::string> hStorage(nWorkers);
    for (NnUint i = 0u; i < nWorkers; i++) {
        std::string arg(argv[2 + i]);
        auto colon = arg.rfind(':');
        hStorage[i] = arg.substr(0, colon);
        hosts[i] = &hStorage[i][0];
        ports[i] = (NnUint)std::atoi(arg.substr(colon + 1).c_str());
    }
    auto net = NnNetwork::connect(nWorkers, hosts.data(), ports.data());
    net->setTurbo(true);
    if (!net->pairedReduce) {
        printf("ERROR: pairedReduce not active!\n");
        return 1;
    }

    const NnUint batches[] = { 1u, 4u, 8u, 16u, 24u, 32u, 48u, 64u };
    const NnUint nModes = net->xdpActive ? 4u : 3u;
    const char *modeNames[] = { "0:all2all(TCP)", "1:bfly2(TCP)  ", "2:raben4(TCP) ", "3:AF_XDP(ZC)  " };
    std::vector<NnByte> pipe(64u * batchBytes);

    printf("\n%-5s | %-16s | %-16s | %-16s | %-16s | %s\n", "rows", modeNames[0], modeNames[1], modeNames[2], modeNames[3], "maxDiff");
    printf("------+------------------+------------------+------------------+------------------+------------------\n");

    for (NnUint batchSize : batches) {
        const NnUint iters = (batchSize <= 8u) ? 400u : 240u; // report ms per 80 barriers (1 full 40L forward!)
        const NnUint warmup = 40u;
        double ms80[4] = {0, 0, 0, 0};
        std::vector<float> refRow, m1Row, m2Row, m3Row;

        for (NnUint mode = 0u; mode < nModes; mode++) {
            BenchHeader hdr{ mode, batchSize, iters, warmup };
            for (NnUint s = 0u; s < nWorkers; s++) net->write(s, &hdr, sizeof(hdr));
            nnSetXdpOverride(mode == 3u ? 1 : 0); nnSetAllReduceMode(mode == 3u ? 0 : (int)mode, 1u);
            fillNodeSlice(pipe, 0u, batchSize, batchBytes, sliceBytes);
            runSyncIters(net.get(), 0u, pipe, batchBytes, batchSize, warmup);
            fillNodeSlice(pipe, 0u, batchSize, batchBytes, sliceBytes);
            for (NnUint s = 0u; s < nWorkers; s++) net->readAck(s);
            for (NnUint s = 0u; s < nWorkers; s++) net->writeAck(s);

            auto t0 = std::chrono::steady_clock::now();
            runSyncIters(net.get(), 0u, pipe, batchBytes, batchSize, iters);
            auto t1 = std::chrono::steady_clock::now();
            double totalMs = std::chrono::duration<double, std::milli>(t1 - t0).count();
            ms80[mode] = totalMs * (80.0 / (double)iters);

            // Accuracy check on row 0
            fillNodeSlice(pipe, 0u, batchSize, batchBytes, sliceBytes);
            runSyncIters(net.get(), 0u, pipe, batchBytes, batchSize, 1u);
            if (mode == 0u) dequantRow((const NnBlockQ80 *)pipe.data(), refRow);
            else if (mode == 1u) dequantRow((const NnBlockQ80 *)pipe.data(), m1Row);
            else if (mode == 2u) dequantRow((const NnBlockQ80 *)pipe.data(), m2Row);
            else dequantRow((const NnBlockQ80 *)pipe.data(), m3Row);
        }

        float diff1 = 0.0f, diff2 = 0.0f, diff3 = 0.0f;
        for (NnUint i = 0u; i < DIM; i++) {
            diff1 = std::max(diff1, std::fabs(m1Row[i] - refRow[i]));
            diff2 = std::max(diff2, std::fabs(m2Row[i] - refRow[i]));
            if (nModes == 4u) diff3 = std::max(diff3, std::fabs(m3Row[i] - refRow[i]));
        }
        if (nModes == 4u)
            printf("%-5u | %6.2f ms/80b    | %6.2f ms/80b    | %6.2f ms/80b    | %6.2f ms/80b    | xdp=%.4f bfly=%.4f\n", batchSize, ms80[0], ms80[1], ms80[2], ms80[3], diff3, diff1);
        else
            printf("%-5u | %6.2f ms/80b    | %6.2f ms/80b    | %6.2f ms/80b    |      n/a         | bfly=%.4f\n", batchSize, ms80[0], ms80[1], ms80[2], diff1);
        fflush(stdout);
    }

    BenchHeader stopHdr{ 0u, 0u, 0u, 0u };
    for (NnUint s = 0u; s < nWorkers; s++) net->write(s, &stopHdr, sizeof(stopHdr));
    return 0;
}
