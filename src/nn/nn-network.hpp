#ifndef NN_NETWORK_H
#define NN_NETWORK_H

#include <vector>
#include <atomic>
#include <thread>
#include <mutex>
#include <condition_variable>

#include "nn-executor.hpp"

#define ROOT_SOCKET_INDEX 0

void initSockets();
void cleanupSockets();
void setReuseAddr(int socket);
void writeSocket(int socket, const void* data, NnSize size);
void readSocket(int socket, void* data, NnSize size);
int createServerSocket(const char *host, const int port);
void destroySocket(int serverSocket);

class NnConnectionSocketException : public std::runtime_error {
public:
    NnConnectionSocketException(const std::string message);
};

class NnTransferSocketException : public std::runtime_error {
public:
    int code;
    NnTransferSocketException(int code, const std::string message);
};

class NnSocket {
public:
    int fd;
    NnSocket();
    NnSocket(NnSocket &&other);
    NnSocket(int fd);
    ~NnSocket();
    void assign(int fd);
    int release();
};

class NnAccept {
private:
    int listener;
    std::atomic<bool> interrupted;
#ifdef _WIN32
    HANDLE stopEvent;
    HANDLE acceptEvent;
#else
    int stopPipe[2];
    int listenerFlags;
#endif

public:
    explicit NnAccept(int socket);
    ~NnAccept();
    int accept();
    void interrupt();
};

struct NnSocketIo {
    NnUint socketIndex;
    const void *data;
    NnSize size;
};

struct NnShmLink;
struct NnShmBoard;
class NnXdpTransport;

class NnNetwork {
private:
    int *sockets;
    NnShmLink **shmLinks; // per socket: shared-memory channel to a peer on the same machine, or nullptr
    void upgradeToShm(const std::vector<bool> &isCreator, bool isRoot, NnUint myNodeIndex);
    void initPairedReduce(NnUint myNodeIndex);
    void initPairedXdp(NnUint myNodeIndex);
    NnSize *sentBytes;
    NnSize *recvBytes;

public:
    static std::unique_ptr<NnNetwork> serve(const char *host, const int port);
    static std::unique_ptr<NnNetwork> connect(NnUint nSockets, char **hosts, NnUint *ports);

    NnUint nSockets;
    NnShmBoard *board;            // shared by all nodes when they all run on one machine, else nullptr
    unsigned long long boardRound; // sync rounds done on the board (thread 0 only)
    bool boardReady();
    void checkShmPeers();

    // 2-level intra-host SHM pre-reduce + 50/50 split inter-host exchange (4x less NIC traffic on dual-socket hosts)
    bool pairedReduce;
    NnUint pairLocalSock;
    NnUint pairLocalNode;
    bool pairIsHigh;
    NnUint pairMyHostIdx;
    std::vector<NnUint> pairHostLow;
    std::vector<NnUint> pairHostHigh;
    std::vector<NnUint> pairRemoteSocks;
    std::vector<NnUint> pairRemoteHostIdx;
    std::vector<NnUint> pairHostSock;
    std::atomic<NnUint> pairShmReady;
    std::atomic<NnUint> pairAddDone;
    std::atomic<NnUint> pairPhase1Ready;
    std::atomic<NnUint> pairPhase2Done;
    std::atomic<NnUint> pairPhase3Ready;
    std::atomic<NnUint> pairBarCount;
    std::atomic<NnUint> pairBarGen;
    void pairBarrier(NnUint nActive);
    NnXdpTransport *xdpTransport;
    bool xdpActive;
    const NnByte *xdpHostPtrs[16];
    std::vector<NnByte> pairLowRecvBuf;
    std::vector<NnByte> pairHostBuf;
    std::vector<NnByte> pairHostQ4Buf;
    std::vector<NnByte> pairLowQ4Buf;
    std::vector<float> pairEchoErr;
    unsigned long long pairEchoLastGen = 0ull;
    // Persistent async comm pool for split-half compute-communication overlap
    struct AsyncPairJob {
        NnUint nodeIndex;
        NnUint nNodes;
        NnByte *pipe;
        NnSize batchBytes;
        NnUint batchSize;
        NnUint blockStart;
        NnUint blockCount;
    };
    bool asyncCommInited;
    bool asyncCommShutdown;
    NnUint asyncCommNThreads;
    std::vector<std::thread> asyncCommThreads;
    AsyncPairJob asyncJob;
    std::atomic<NnUint> asyncStartGen;
    std::atomic<NnUint> asyncDoneCount;
    std::atomic<NnUint> asyncDoneGen;
    std::atomic<NnUint> asyncSleeping;
    std::mutex asyncMutex;
    std::condition_variable asyncCv;
    void ensureAsyncCommPool();
    void asyncCommWorker(NnUint tid);
    bool canPairedReduce(const NnPipeConfig *pipeConfig, NnUint nNodes, NnUint batchSize) const;
    void syncNodeSlicesPairedReduceSub(NnUint nodeIndex, NnUint nNodes, NnByte *pipe, NnSize batchBytes, NnUint batchSize,
        NnUint blockStart, NnUint blockCount, NnUint nThreads, NnUint threadIndex);
    void syncNodeSlicesPairedReduce(NnUint nodeIndex, NnUint nNodes, NnByte *pipe, NnSize batchBytes, NnUint batchSize, NnUint nThreads, NnUint threadIndex);
    void startAsyncPairedReduceSub(NnUint nodeIndex, NnUint nNodes, NnByte *pipe, NnSize batchBytes, NnUint batchSize,
        NnUint blockStart, NnUint blockCount);
    void waitAsyncPairedReduceSub();

    NnNetwork(std::vector<NnSocket> *sockets);
    ~NnNetwork();

    void setTurbo(bool enabled);
    void write(const NnUint socketIndex, const void *data, const NnSize size);
    void read(const NnUint socketIndex, void *data, const NnSize size);
    void writeAck(const NnUint socketIndex);
    void readAck(const NnUint socketIndex);
    bool tryReadWithMaxAttempts(NnUint socketIndex, void *data, NnSize size, unsigned long maxAttempts);
    void writeMany(NnUint n, NnSocketIo *ios);
    void writeAll(void *data, NnSize size);
    void readMany(NnUint n, NnSocketIo *ios);
    void getStats(NnSize *sentBytes, NnSize *recvBytes);
    void resetStats();
};

class NnNetworkNodeSynchronizer : public NnNodeSynchronizer {
private:
    NnNetwork *network;
    NnNetExecution *execution;
    NnNetConfig *netConfig;
    NnNodeConfig *nodeConfig;
public:
    NnNetworkNodeSynchronizer(NnNetwork *network, NnNetExecution *execution, NnNetConfig *netConfig, NnNodeConfig *nodeConfig);
    ~NnNetworkNodeSynchronizer() override {};
    void sync(NnUint segmentIndex, NnUint nThreads, NnUint threadIndex) override;
    bool isSingleThreadSync() override;
    bool canSplitPairedReduce(NnUint segmentIndex, NnUint batchSize, NnUint &outTotalBlocks, NnUint &outHalf0Blocks) override;
    void startAsyncPairedReduceSub(NnUint segmentIndex, NnUint blockStart, NnUint blockCount) override;
    void waitAsyncPairedReduceSub() override;
};

class NnRootConfigWriter {
private:
    NnNetwork *network;
public:
    NnRootConfigWriter(NnNetwork *network);
    void writeNet(NnUint socketIndex, NnNetConfig *config);
    void writeNode(NnUint socketIndex, NnNodeConfig *config);
    void writeToWorkers(NnNetConfig *netConfig, NnNodeConfig *nodeConfigs);
};

class NnWorkerConfigReader {
private:
    NnNetwork *network;
public:
    NnWorkerConfigReader(NnNetwork *network);
    NnNetConfig readNet();
    NnNodeConfig readNode();
};

class NnRootWeightLoader {
private:
    NnExecutor *executor;
    NnNetwork *network;
    NnUint nNodes;
    NnByte *temp;
    NnSize tempSize;
public:
    NnRootWeightLoader(NnExecutor *executor, NnNetwork *network, NnUint nNodes);
    ~NnRootWeightLoader();
    void writeWeight(NnUint nodeIndex, const char *opName, NnUint opIndex, NnSize offset, NnSize nBytes, NnByte *weight);
    NnSize loadRoot(const char *opName, NnUint opIndex, NnSize nBytes, NnByte *weight);
    NnSize loadAll(const char *opName, NnUint opIndex, NnSize nBytes, NnByte *weight);
    NnSize loadRowMatmulSlices(const char *opName, const NnUint opIndex, const NnUint expertIndex, NnRowMatmulSlice *slice, NnByte *weight);
    NnSize loadColMatmulSlices(const char *opName, const NnUint opIndex, const NnUint expertIndex, NnColMatmulSlice *slice, NnByte *weight);
    NnSize loadRowMatmulExpertBatch(const char *opName, const NnUint opIndex, const NnUint nExperts, NnRowMatmulSlice *slice, NnByte *weight);
    NnSize loadColMatmulExpertBatch(const char *opName, const NnUint opIndex, const NnUint nExperts, NnColMatmulSlice *slice, NnByte *weight);
    void finish();
private:
    void allocate(NnSize size);};

class NnWorkerWeightReader {
private:
    NnExecutor *executor;
    NnNetwork *network;
    NnByte *temp;
    NnSize tempSize;
public:
    NnWorkerWeightReader(NnExecutor *executor, NnNetwork *network);
    ~NnWorkerWeightReader();
    void read();
private:
    void allocate(NnSize size);
};

bool logitsArgmaxEnabled();
NnUint logitsTopKCount();
void nnSetAllReduceMode(int mode, NnUint minBatch);
void nnSetXdpOverride(int mode);
void nnResetSyncProfile();
void nnDumpSyncProfile(const char *tag, NnUint nForwards);

#endif
