#include <cstdint>
#include <algorithm>
#include <cstdlib>
#include <cstdio>
#include <atomic>
#if defined(__AVX2__)
#include <immintrin.h>
#endif
#include <chrono>
#ifdef _WIN32
#include <winsock2.h>
#include <ws2tcpip.h> // For inet_addr and other functions
#include <windows.h>  // For SSIZE_T
typedef SSIZE_T ssize_t;
#else
#include <sys/socket.h>
#include <netinet/tcp.h>
#include <arpa/inet.h>
#include <poll.h>
#include <unistd.h>
#include <netdb.h>  // for getaddrinfo
#endif
#include "nn-network.hpp"
#include "nn-xdp.hpp"
#include "nn-cpu-ops.hpp"
#include "nn-quants.hpp"
#include <cassert>
#include <cerrno>
#include <cstring>
#include <csignal>
#include <stdexcept>
#include <thread>
#include <vector>
#include <fcntl.h>

#define SOCKET_LAST_ERRCODE errno
#define SOCKET_LAST_ERROR strerror(errno)

#define ACK 23571114

// ---- Shared-memory channel between two nodes on the same machine ------------------------------------------------
// A TCP send on loopback costs about 10 us; a copy into a shared ring costs well under 1 us. After the TCP mesh is
// up, every pair of nodes on the same machine (same boot id) moves its traffic to two single-writer rings in one
// shared segment. The TCP connection stays open and is only used to notice that the peer has gone.
// DLLAMA_SHM=0 turns this off.
#if defined(__linux__)
#include <sys/mman.h>
#include <sys/stat.h>
#define NN_SHM_SUPPORTED 1
#else
#define NN_SHM_SUPPORTED 0
#endif

#define NN_SHM_RING_BYTES ((NnSize)8u << 20)

static unsigned long long syncNowNsForName() {
    return (unsigned long long)std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

struct NnShmRing {
    std::atomic<std::uint64_t> head; // bytes written, owned by the writer
    char pad0[56];
    std::atomic<std::uint64_t> tail; // bytes read, owned by the reader
    char pad1[56];
};

struct NnShmLink {
    NnShmRing *tx;
    NnByte *txData;
    NnShmRing *rx;
    NnByte *rxData;
    int fd; // the TCP socket of this peer
    unsigned long idleReads;
};

struct NnShmHello {
    char hostId[96];
    char name[64];
    char board[64]; // from the root only: the board segment
};

// The board: when every node runs on one machine, a sync step does not exchange messages. Each node copies what it
// has to share into the board, all nodes meet once, and each copies out what it needs. With n nodes that is n small
// copies and one meeting instead of n * (n - 1) messages.
// Round r of a node: wait until everyone consumed round r - 1 (so nothing unread is overwritten), publish, wait
// until everyone published r, consume. All nodes run the same sync steps, so their rounds stay in step.
// DLLAMA_SHM_BOARD=0 (on the root) turns it off.
#define NN_SHM_BOARD_SLOTS 2u
#define NN_SHM_BOARD_BYTES ((NnSize)16u << 20)
#define NN_SHM_BOARD_MAX_NODES 64u

struct NnShmBoardNode {
    std::atomic<std::uint64_t> published;
    char pad0[56];
};

struct NnShmBoard {
    std::atomic<std::uint32_t> state; // 0: the root has not decided yet, 1: in use, 2: not used
    char pad[60];
    NnShmBoardNode nodes[NN_SHM_BOARD_MAX_NODES];
    NnByte data[NN_SHM_BOARD_SLOTS][NN_SHM_BOARD_BYTES];
};

static inline void shmRelax() {
#if defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#endif
}

static NnSize shmWriteSome(NnShmLink *l, const NnByte *data, NnSize size) {
    const std::uint64_t h = l->tx->head.load(std::memory_order_relaxed);
    const std::uint64_t t = l->tx->tail.load(std::memory_order_acquire);
    const NnSize n = std::min(size, NN_SHM_RING_BYTES - (NnSize)(h - t));
    if (n == 0) return 0;
    const NnSize offset = (NnSize)(h % NN_SHM_RING_BYTES);
    const NnSize first = std::min(n, NN_SHM_RING_BYTES - offset);
    std::memcpy(l->txData + offset, data, first);
    std::memcpy(l->txData, data + first, n - first);
    l->tx->head.store(h + n, std::memory_order_release);
    return n;
}

static NnSize shmReadSome(NnShmLink *l, NnByte *data, NnSize size) {
    const std::uint64_t t = l->rx->tail.load(std::memory_order_relaxed);
    const std::uint64_t h = l->rx->head.load(std::memory_order_acquire);
    const NnSize n = std::min(size, (NnSize)(h - t));
    if (n == 0) return 0;
    const NnSize offset = (NnSize)(t % NN_SHM_RING_BYTES);
    const NnSize first = std::min(n, NN_SHM_RING_BYTES - offset);
    std::memcpy(data, l->rxData + offset, first);
    std::memcpy(data + first, l->rxData, n - first);
    l->rx->tail.store(t + n, std::memory_order_release);
    return n;
}

static inline NnSize shmAvailable(NnShmLink *l) {
    return (NnSize)(l->rx->head.load(std::memory_order_acquire) - l->rx->tail.load(std::memory_order_relaxed));
}

// the peer closes its TCP socket when it exits
static void shmCheckPeer(NnShmLink *l) {
#if NN_SHM_SUPPORTED
    char byte;
    const ssize_t r = recv(l->fd, &byte, 1, MSG_PEEK | MSG_DONTWAIT);
    if (r == 0 || (r < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR))
        throw NnTransferSocketException(0, "Socket closed");
#endif
}

static void shmWrite(NnShmLink *l, const void *data, NnSize size) {
    const NnByte *d = (const NnByte *)data;
    unsigned long spins = 0;
    while (size > 0) {
        const NnSize n = shmWriteSome(l, d, size);
        d += n;
        size -= n;
        if (n == 0) {
            shmRelax();
            if ((++spins & 0xFFFFFu) == 0u) shmCheckPeer(l);
        }
    }
}

static void shmRead(NnShmLink *l, void *data, NnSize size) {
    NnByte *d = (NnByte *)data;
    unsigned long spins = 0;
    while (size > 0) {
        const NnSize n = shmReadSome(l, d, size);
        d += n;
        size -= n;
        if (n == 0) {
            shmRelax();
            if ((++spins & 0xFFFFFu) == 0u) shmCheckPeer(l);
        }
    }
}

static void shmHostId(char *out, size_t size) {
    std::memset(out, 0, size);
#if NN_SHM_SUPPORTED
    FILE *f = std::fopen("/proc/sys/kernel/random/boot_id", "r");
    if (f != nullptr) {
        if (std::fgets(out, (int)size, f) == nullptr) out[0] = '\0';
        std::fclose(f);
    }
#endif
}

static bool shmEnabled() {
    const char *v = std::getenv("DLLAMA_SHM");
    return NN_SHM_SUPPORTED && !(v != nullptr && v[0] == '0');
}

static void *shmMap(const char *name, bool create, NnSize total = 2u * (sizeof(NnShmRing) + NN_SHM_RING_BYTES)) {
#if NN_SHM_SUPPORTED
    const int fd = shm_open(name, create ? (O_CREAT | O_EXCL | O_RDWR) : O_RDWR, 0600);
    if (fd < 0) return nullptr;
    if (create && ftruncate(fd, (off_t)total) != 0) {
        close(fd);
        shm_unlink(name);
        return nullptr;
    }
    void *map = mmap(nullptr, total, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    close(fd);
    if (map == MAP_FAILED) {
        if (create) shm_unlink(name);
        return nullptr;
    }
    return map;
#else
    (void)name; (void)create; (void)total;
    return nullptr;
#endif
}

static NnShmLink *shmLink(void *map, bool isCreator, int fd) {
    NnByte *base = (NnByte *)map;
    NnShmRing *a = (NnShmRing *)base;
    NnByte *aData = base + sizeof(NnShmRing);
    NnShmRing *b = (NnShmRing *)(aData + NN_SHM_RING_BYTES);
    NnByte *bData = (NnByte *)b + sizeof(NnShmRing);
    NnShmLink *l = new NnShmLink();
    l->tx = isCreator ? a : b;
    l->txData = isCreator ? aData : bData;
    l->rx = isCreator ? b : a;
    l->rxData = isCreator ? bData : aData;
    l->fd = fd;
    l->idleReads = 0;
    return l;
}
#define MAX_CHUNK_SIZE 65536
#define MAX_WIRE_STRING 4096

static inline bool isEagainError() {
    #ifdef _WIN32
    return WSAGetLastError() == WSAEWOULDBLOCK;
    #else
    return SOCKET_LAST_ERRCODE == EAGAIN;
    #endif
}

static inline void setNonBlocking(int socket, bool enabled) {
#ifdef _WIN32
    u_long mode = enabled ? 1 : 0;
    if (ioctlsocket(socket, FIONBIO, &mode) != 0) {
        throw std::runtime_error("Error setting socket to non-blocking");
    }
#else
    int flags = fcntl(socket, F_GETFL, 0);
    if (enabled) {
        flags |= O_NONBLOCK;
    } else {
        flags = flags & (~O_NONBLOCK);
    }
    if (fcntl(socket, F_SETFL, flags) < 0)
        throw std::runtime_error("Error setting socket to non-blocking");
#endif
}

static inline void setNoDelay(int socket) {
    int flag = 1;
    if (setsockopt(socket, IPPROTO_TCP, TCP_NODELAY, (char*)&flag, sizeof(int)) < 0)
        throw std::runtime_error("Error setting socket to no-delay");
}

static inline void setQuickAck(int socket) {
#ifndef _WIN32
#ifdef TCP_QUICKACK
    int value = 1;
    if (setsockopt(socket, IPPROTO_TCP, TCP_QUICKACK, (char*)&value, sizeof(int)) < 0)
        throw std::runtime_error("Error setting quick ack");
#endif
#endif
}

static inline void setBusyPoll(int socket) {
#if defined(__linux__) && defined(SO_BUSY_POLL)
    int usec = 50;
    if (const char *env = std::getenv("DLLAMA_BUSY_POLL_US"))
        usec = std::atoi(env);
    if (usec > 0)
        setsockopt(socket, SOL_SOCKET, SO_BUSY_POLL, &usec, sizeof(usec));
    int sockBuf = 4 * 1024 * 1024;
    setsockopt(socket, SOL_SOCKET, SO_SNDBUF, &sockBuf, sizeof(sockBuf));
    setsockopt(socket, SOL_SOCKET, SO_RCVBUF, &sockBuf, sizeof(sockBuf));
#else
    (void)socket;
#endif
}

void setReuseAddr(int socket) {
    int opt = 1;
    #ifdef _WIN32
    int iresult = setsockopt(socket, SOL_SOCKET, SO_REUSEADDR, (char*)&opt, sizeof(opt));
    if (iresult == SOCKET_ERROR) {
        closesocket(socket);
        throw std::runtime_error("setsockopt failed: " + std::to_string(WSAGetLastError()));
    }
    #else
    if (setsockopt(socket, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt)) < 0) {
        close(socket);
        throw std::runtime_error("setsockopt failed: " + std::string(strerror(errno)));
    }
    #endif
}

void writeSocket(int socket, const void *data, NnSize size) {
    while (size > 0) {
        ssize_t s = send(socket, (const char*)data, size, 0);
        if (s < 0) {
            if (isEagainError()) {
                continue;
            }
            throw NnTransferSocketException(0, "Error writing to socket");
        } else if (s == 0) {
            throw NnTransferSocketException(0, "Socket closed");
        }
        size -= s;
        data = (const char*)data + s;
    }
}

static inline bool tryReadSocket(int socket, void *data, NnSize size, unsigned long maxAttempts) {
    // maxAttempts = 0 means infinite attempts
    NnSize s = size;
    while (s > 0) {
        ssize_t r = recv(socket, (char*)data, s, 0);
        if (r < 0) {
            if (isEagainError()) {
                if (s == size && maxAttempts > 0) {
                    maxAttempts--;
                    if (maxAttempts == 0) {
                        return false;
                    }
                }
                continue;
            }
            throw NnTransferSocketException(0, "Error reading from socket");
        } else if (r == 0) {
            throw NnTransferSocketException(0, "Socket closed");
        }
        data = (char*)data + r;
        s -= r;
    }
    return true;
}

void readSocket(int socket, void *data, NnSize size) {
    if (!tryReadSocket(socket, data, size, 0)) {
        throw std::runtime_error("Error reading from socket");
    }
}

static void readAckPacket(int socket) {
    NnUint packet;
    readSocket(socket, &packet, sizeof(packet));
    if (packet != ACK)
        throw std::runtime_error("Invalid ack packet");
}

static void writeAckPacket(int socket) {
    NnUint packet = ACK;
    writeSocket(socket, &packet, sizeof(packet));
}

static inline int connectSocket(char *host, int port) {
    struct addrinfo hints;
    struct addrinfo *addr = NULL;
    std::memset(&hints, 0, sizeof(hints));
    hints.ai_family = AF_INET;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_protocol = IPPROTO_TCP;

    char portStr[11];
    snprintf(portStr, sizeof(portStr), "%d", port);

    int addrinfoError = getaddrinfo(host, portStr, &hints, &addr);
    if (addrinfoError != 0 || addr == NULL) {
        printf("Cannot resolve target %s (%s)\n", host, gai_strerror(addrinfoError));
        throw NnConnectionSocketException("Cannot resolve address");
    }

    int sock = ::socket(addr->ai_family, addr->ai_socktype, addr->ai_protocol);
    if (sock < 0)
        throw std::runtime_error("Cannot create socket");

    int connectResult = ::connect(sock, addr->ai_addr, addr->ai_addrlen);
    if (connectResult != 0) {
        printf("Cannot connect to %s:%d (%s)\n", host, port, SOCKET_LAST_ERROR);
        throw NnConnectionSocketException("Cannot connect");
    }

    setNoDelay(sock);
    setQuickAck(sock);
    setBusyPoll(sock);
    return sock;
}

int createServerSocket(const char *host, const int port) {
    struct sockaddr_in serverAddr;

    int serverSocket = ::socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (serverSocket < 0)
        throw std::runtime_error("Cannot create socket");
    setReuseAddr(serverSocket);

    memset(&serverAddr, 0, sizeof(serverAddr));
    serverAddr.sin_family = AF_INET;
    serverAddr.sin_port = htons(port);
    serverAddr.sin_addr.s_addr = inet_addr(host);
    if (serverAddr.sin_addr.s_addr == INADDR_NONE) {
        destroySocket(serverSocket);
        throw std::runtime_error("Invalid bind host");
    }

    int bindResult;
    #ifdef _WIN32
    bindResult = bind(serverSocket, (SOCKADDR*)&serverAddr, sizeof(serverAddr));
    if (bindResult == SOCKET_ERROR) {
        int error = WSAGetLastError();
        closesocket(serverSocket);
        throw std::runtime_error("Cannot bind port: " + std::to_string(error));
    }
    #else
    bindResult = bind(serverSocket, (struct sockaddr*)&serverAddr, sizeof(serverAddr));
    if (bindResult < 0) {
        close(serverSocket);
        throw std::runtime_error("Cannot bind port: " + std::string(strerror(errno)));
    }
    #endif

    int listenResult = listen(serverSocket, SOMAXCONN);
    if (listenResult != 0) {
        #ifdef _WIN32
        closesocket(serverSocket);
        throw std::runtime_error("Cannot listen on port: " + std::to_string(WSAGetLastError()));
        #else
        close(serverSocket);
        throw std::runtime_error("Cannot listen on port: " + std::string(strerror(errno)));
        #endif
    }

    printf("Listening on %s:%d...\n", host, port);

    setNoDelay(serverSocket);
    setQuickAck(serverSocket);
    return serverSocket;
}

void destroySocket(int serverSocket) {
    shutdown(serverSocket, 2);
    #ifdef _WIN32
    closesocket(serverSocket);
    #else
    close(serverSocket);
    #endif
}

static int acceptSocket(int serverSocket, bool nonBlockingListener) {
    struct sockaddr_in clientAddr;
    socklen_t clientAddrSize = sizeof(clientAddr);
    int clientSocket = ::accept(serverSocket, (struct sockaddr*)&clientAddr, &clientAddrSize);
    if (clientSocket < 0) {
#ifdef _WIN32
        const int error = WSAGetLastError();
        if (nonBlockingListener && (error == WSAEWOULDBLOCK || error == WSAEINTR))
            return -1;
#else
        const int error = errno;
        if (nonBlockingListener && (error == EAGAIN || error == EWOULDBLOCK || error == EINTR))
            return -1;
#endif
        throw std::runtime_error("Error accepting connection");
    }

    NnSocket client(clientSocket);
    if (nonBlockingListener) {
#ifdef _WIN32
        if (WSAEventSelect(client.fd, nullptr, 0) == SOCKET_ERROR)
            throw NnConnectionSocketException("Error clearing client socket events");
#endif
        setNonBlocking(client.fd, false);
    }
    setNoDelay(client.fd);
    setQuickAck(client.fd);
    setBusyPoll(client.fd);
    return client.release();
}

void initSockets() {
#ifdef SIGPIPE
    std::signal(SIGPIPE, SIG_IGN);
#endif
#ifdef _WIN32
    WSADATA wsaData;
    if (WSAStartup(MAKEWORD(2, 2), &wsaData) != 0) {
        throw std::runtime_error("WSAStartup failed: " + std::to_string(WSAGetLastError()));
    }
#endif
}

void cleanupSockets() {
#ifdef _WIN32
    WSACleanup();
#endif
}

NnConnectionSocketException::NnConnectionSocketException(const std::string message)
    : std::runtime_error(message)
{}

NnTransferSocketException::NnTransferSocketException(int code, const std::string message)
    : code(code), std::runtime_error(message)
{}

NnSocket::NnSocket() {
    this->fd = -1;
}

NnSocket::NnSocket(NnSocket &&other) : NnSocket() {
    if (other.fd >= 0)
        this->fd = other.release();
}

NnSocket::NnSocket(int fd) : NnSocket() {
    assign(fd);
}

NnSocket::~NnSocket() {
    if (this->fd >= 0)
        destroySocket(this->fd);
}

void NnSocket::assign(int fd) {
    assert(this->fd == -1);
    assert(fd >= 0);
    this->fd = fd;
}

int NnSocket::release() {
    assert(this->fd >= 0);
    int fd = this->fd;
    this->fd = -1;
    return fd;
}

NnAccept::NnAccept(int socket) : listener(socket), interrupted(false) {
#ifdef _WIN32
    stopEvent = WSACreateEvent();
    acceptEvent = WSACreateEvent();
    if (stopEvent == WSA_INVALID_EVENT || acceptEvent == WSA_INVALID_EVENT ||
        WSAEventSelect(listener, acceptEvent, FD_ACCEPT) == SOCKET_ERROR) {
        if (stopEvent != WSA_INVALID_EVENT)
            WSACloseEvent(stopEvent);
        if (acceptEvent != WSA_INVALID_EVENT)
            WSACloseEvent(acceptEvent);
        throw NnConnectionSocketException("Error setting up accept events");
    }
#else
    listenerFlags = fcntl(listener, F_GETFL, 0);
    if (listenerFlags < 0 || pipe(stopPipe) < 0)
        throw NnConnectionSocketException("Error setting up interruptible accept");
    if (fcntl(listener, F_SETFL, listenerFlags | O_NONBLOCK) < 0) {
        close(stopPipe[0]);
        close(stopPipe[1]);
        throw NnConnectionSocketException("Error setting listener to non-blocking");
    }
#endif
}

NnAccept::~NnAccept() {
#ifdef _WIN32
    if (WSAEventSelect(listener, nullptr, 0) == 0) {
        u_long mode = 0;
        ioctlsocket(listener, FIONBIO, &mode);
    }
    WSACloseEvent(acceptEvent);
    WSACloseEvent(stopEvent);
#else
    fcntl(listener, F_SETFL, listenerFlags);
    close(stopPipe[0]);
    close(stopPipe[1]);
#endif
}

int NnAccept::accept() {
    while (!interrupted.load()) {
#ifdef _WIN32
        const WSAEVENT events[] = {stopEvent, acceptEvent};
        const DWORD ready = WSAWaitForMultipleEvents(2, events, FALSE, WSA_INFINITE, FALSE);
        if (ready == WSA_WAIT_EVENT_0 || interrupted.load())
            return -1;
        if (ready != WSA_WAIT_EVENT_0 + 1)
            throw NnConnectionSocketException("Error waiting for a connection");

        WSANETWORKEVENTS networkEvents;
        if (WSAEnumNetworkEvents(listener, acceptEvent, &networkEvents) == SOCKET_ERROR)
            throw NnConnectionSocketException("Error reading accept events");
        if (!(networkEvents.lNetworkEvents & FD_ACCEPT))
            continue;
        if (networkEvents.iErrorCode[FD_ACCEPT_BIT] != 0)
            throw NnConnectionSocketException("Error accepting connection");
#else
        pollfd events[] = {{stopPipe[0], POLLIN, 0}, {listener, POLLIN, 0}};
        if (poll(events, 2, -1) < 0) {
            if (errno == EINTR)
                continue;
            throw NnConnectionSocketException("Error waiting for a connection");
        }
        if ((events[0].revents & POLLIN) || interrupted.load())
            return -1;
        if (events[0].revents || (events[1].revents & (POLLERR | POLLHUP | POLLNVAL)))
            throw NnConnectionSocketException("Error waiting for a connection");
#endif

        const int client = acceptSocket(listener, true);
        if (client < 0)
            continue;
        if (!interrupted.load())
            return client;
        destroySocket(client);
    }
    return -1;
}

void NnAccept::interrupt() {
    if (interrupted.exchange(true))
        return;
#ifdef _WIN32
    if (!WSASetEvent(stopEvent))
        throw NnConnectionSocketException("Error signaling accept interruption");
#else
    const char signal = 0;
    ssize_t written;
    do {
        written = ::write(stopPipe[1], &signal, sizeof(signal));
    } while (written < 0 && errno == EINTR);
    if (written != sizeof(signal))
        throw NnConnectionSocketException("Error signaling accept interruption");
#endif
}

std::unique_ptr<NnNetwork> NnNetwork::serve(const char *host, const int port) {
    NnSocket socketSocket(createServerSocket(host, port));

    NnUint nSockets;
    NnUint nodeIndex;
    int rootSocketFd = acceptSocket(socketSocket.fd, false);
    NnSocket rootSocket(rootSocketFd);
    printf("⭕ The root node has connected\n");

    readSocket(rootSocketFd, &nSockets, sizeof(nSockets));
    NnUint nNodes = nSockets - 1; // nSockets - 1 root node
    printf("⭕ nNodes: %d\n", nNodes);
    readSocket(rootSocketFd, &nodeIndex, sizeof(nodeIndex));
    printf("⭕ NodeIndex: %d\n", nodeIndex);

    std::vector<NnSocket> sockets(nSockets);
    std::vector<bool> shmCreator(nSockets, false);
    sockets[0].assign(rootSocket.release());

    printf("⭕ Socket[0]: accepted root node\n");
    std::vector<std::unique_ptr<char[]>> hosts(nNodes);
    std::vector<int> ports(nNodes);

    NnUint hostLen;
    for (NnUint i = 0; i < nNodes; i++) {
        readSocket(rootSocketFd, &hostLen, sizeof(hostLen));

        std::unique_ptr<char[]> host(new char[hostLen]);
        readSocket(rootSocketFd, host.get(), hostLen);
        hosts[i] = std::move(host);

        readSocket(rootSocketFd, &ports[i], sizeof(ports[i]));
    }

    writeAckPacket(rootSocketFd);

    // We need to wait here until the root node will send a "root is ready" packet
    readAckPacket(rootSocketFd);

    // Workers 0..nodeIndex-1 may connect in any arrival order across multiple hosts;
    // identify each accepted peer with its worker index so every socket lands in its exact slot.
    std::vector<bool> acceptedPeer(nodeIndex, false);
    for (NnUint i = 0; i < nNodes; i++) {
        char *host = hosts[i].get();
        int port = ports[i];
        NnUint socketIndex = i + 1;
        if (i >= nodeIndex) {
            printf("⭕ Socket[%d]: connecting to %s:%d worker\n", socketIndex, host, port);
            NnSocket peerSocket(connectSocket(host, port));
            writeSocket(peerSocket.fd, &nodeIndex, sizeof(nodeIndex));
            sockets[socketIndex].assign(peerSocket.release());
            shmCreator[socketIndex] = true;
            printf("⭕ Socket[%d]: connected\n", socketIndex);
        } else {
            printf("⭕ Socket[%d]: waiting for incoming worker\n", socketIndex);
            NnSocket peerSocket(acceptSocket(socketSocket.fd, false));
            NnUint peerWorkerIndex = ~0u;
            readSocket(peerSocket.fd, &peerWorkerIndex, sizeof(peerWorkerIndex));
            if (peerWorkerIndex >= nodeIndex || acceptedPeer[peerWorkerIndex])
                throw NnTransferSocketException(0, "Invalid peer worker handshake");
            acceptedPeer[peerWorkerIndex] = true;
            sockets[peerWorkerIndex + 1].assign(peerSocket.release());
            printf("⭕ Socket[%d]: accepted worker %u\n", peerWorkerIndex + 1, peerWorkerIndex);
        }
    }

    printf("⭕ Network is initialized\n");
    std::unique_ptr<NnNetwork> network(new NnNetwork(&sockets));
    network->upgradeToShm(shmCreator, false, nodeIndex + 1u);
    return network;
}

std::unique_ptr<NnNetwork> NnNetwork::connect(NnUint nSockets, char **hosts, NnUint *ports) {
    assert(nSockets > 0);

    std::vector<NnSocket> sockets(nSockets);
    struct sockaddr_in addr;
    for (NnUint i = 0; i < nSockets; i++) {
        printf("⭕ Socket[%d]: connecting to %s:%d worker\n", i, hosts[i], ports[i]);
        int fd = connectSocket(hosts[i], ports[i]);
        sockets[i].assign(fd);
        writeSocket(fd, &nSockets, sizeof(nSockets));
        writeSocket(fd, &i, sizeof(i)); // send node index
        for (NnUint j = 0; j < nSockets; j++) {
            if (j == i)
                continue;
            NnUint hostLen = strlen(hosts[j]) + 1;
            writeSocket(fd, &hostLen, sizeof(hostLen));
            writeSocket(fd, hosts[j], hostLen);
            writeSocket(fd, &ports[j], sizeof(ports[j]));
        }
        readAckPacket(fd);
        printf("⭕ Socket[%d]: connected\n", i);
    }
    for (NnUint i = 0; i < nSockets; i++) {
        writeAckPacket(sockets[i].fd);
    }
    printf("⭕ Network is initialized\n");
    std::unique_ptr<NnNetwork> network(new NnNetwork(&sockets));
    network->upgradeToShm(std::vector<bool>(nSockets, true), true, 0u);
    return network;
}

// One side of every connection (the one that opened it) creates the segment and names it; the other maps it if it is
// on the same machine. All sides first send on the sockets they created, then answer the others, then read answers.
void NnNetwork::upgradeToShm(const std::vector<bool> &isCreator, bool isRoot, NnUint myNodeIndex) {
    char hostId[96];
    shmHostId(hostId, sizeof(hostId));
    const bool enabled = shmEnabled() && hostId[0] != '\0';
    std::vector<void *> maps(nSockets, nullptr);
    std::vector<NnShmHello> hellos(nSockets);
    char boardName[64] = {0};
    NnShmBoard *myBoard = nullptr;
    const char *boardEnv = std::getenv("DLLAMA_SHM_BOARD");
    if (isRoot && enabled && nSockets + 1u <= NN_SHM_BOARD_MAX_NODES && !(boardEnv != nullptr && boardEnv[0] == '0')) {
        std::snprintf(boardName, sizeof(boardName), "/dllama-board-%d-%llx", (int)getpid(), syncNowNsForName());
        myBoard = (NnShmBoard *)shmMap(boardName, true, sizeof(NnShmBoard));
        if (myBoard == nullptr) boardName[0] = '\0';
    }
    bool everyoneHasBoard = myBoard != nullptr;
    for (NnUint i = 0; i < nSockets; i++) {
        if (!isCreator[i]) continue;
        NnShmHello &h = hellos[i];
        std::memset(&h, 0, sizeof(h));
        std::memcpy(h.hostId, hostId, sizeof(h.hostId));
        if (enabled) {
            std::snprintf(h.name, sizeof(h.name), "/dllama-%d-%u-%llx", (int)getpid(), i, syncNowNsForName());
            maps[i] = shmMap(h.name, true);
            if (maps[i] == nullptr) h.name[0] = '\0';
        }
        std::memcpy(h.board, boardName, sizeof(h.board));
        writeSocket(sockets[i], &h, sizeof(h));
    }
    for (NnUint i = 0; i < nSockets; i++) {
        if (isCreator[i]) continue;
        NnShmHello h;
        readSocket(sockets[i], &h, sizeof(h));
        h.hostId[sizeof(h.hostId) - 1] = '\0';
        h.name[sizeof(h.name) - 1] = '\0';
        NnByte ok = 0;
        if (enabled && h.name[0] != '\0' && std::strcmp(h.hostId, hostId) == 0) {
            maps[i] = shmMap(h.name, false);
            ok = maps[i] != nullptr ? 1 : 0;
        }
        h.board[sizeof(h.board) - 1] = '\0';
        if (enabled && h.board[0] != '\0' && board == nullptr && std::strcmp(h.hostId, hostId) == 0) {
            board = (NnShmBoard *)shmMap(h.board, false, sizeof(NnShmBoard));
            if (board != nullptr) ok |= 2;
        }
        writeSocket(sockets[i], &ok, sizeof(ok));
        if (ok & 1) shmLinks[i] = shmLink(maps[i], false, sockets[i]);
    }
    NnUint nLinks = 0;
    for (NnUint i = 0; i < nSockets; i++) {
        if (isCreator[i]) {
            NnByte ok = 0;
            readSocket(sockets[i], &ok, sizeof(ok));
#if NN_SHM_SUPPORTED
            if (hellos[i].name[0] != '\0') shm_unlink(hellos[i].name);
            if (!(ok & 2)) everyoneHasBoard = false;
            if ((ok & 1) && maps[i] != nullptr)
                shmLinks[i] = shmLink(maps[i], true, sockets[i]);
            else if (maps[i] != nullptr)
                munmap(maps[i], 2u * (sizeof(NnShmRing) + NN_SHM_RING_BYTES));
#endif
        }
        if (shmLinks[i] != nullptr) nLinks++;
    }
#if NN_SHM_SUPPORTED
    if (myBoard != nullptr) {
        shm_unlink(boardName);
        myBoard->state.store(everyoneHasBoard ? 1u : 2u, std::memory_order_release);
        if (everyoneHasBoard)
            board = myBoard;
        else
            munmap(myBoard, sizeof(NnShmBoard));
    }
#endif
    if (nLinks > 0)
        printf("⭕ Shared memory: %u of %u connections%s\n", nLinks, nSockets, board != nullptr ? ", sync board" : "");
    initPairedReduce(myNodeIndex);
}

void NnNetwork::initPairedReduce(NnUint myNodeIndex) {
    pairedReduce = false;
    pairLocalSock = 0u;
    pairLocalNode = 0u;
    pairIsHigh = false;
    pairMyHostIdx = 0u;
    pairHostLow.clear();
    pairHostHigh.clear();
    pairRemoteSocks.clear();
    pairRemoteHostIdx.clear();
    pairHostSock.clear();

    const NnUint nNodes = nSockets + 1u;
    if (nNodes < 4u || (nNodes % 2u) != 0u || boardReady())
        return;

    const char *env = std::getenv("DLLAMA_PAIR_REDUCE");
    const bool disabled = (env != nullptr && env[0] == '0');

    NnUint nLocal = 0u, localSock = 0u;
    for (NnUint s = 0u; s < nSockets; s++) {
        if (shmLinks[s] != nullptr) {
            nLocal++;
            localSock = s;
        }
    }
    const int32_t myLocalPeer = (!disabled && nLocal == 1u)
        ? (int32_t)(localSock >= myNodeIndex ? localSock + 1u : localSock)
        : -1;

    // Exchange 4-byte local partner id across all peers (sockets are still blocking during init).
    std::vector<int32_t> partner(nNodes, -1);
    partner[myNodeIndex] = myLocalPeer;
    for (NnUint s = 0u; s < nSockets; s++)
        writeSocket(sockets[s], &myLocalPeer, sizeof(myLocalPeer));
    for (NnUint s = 0u; s < nSockets; s++) {
        int32_t p = -1;
        readSocket(sockets[s], &p, sizeof(p));
        const NnUint peerNode = (s >= myNodeIndex) ? (s + 1u) : s;
        partner[peerNode] = p;
    }

    for (NnUint u = 0u; u < nNodes; u++) {
        const int32_t p = partner[u];
        if (p < 0 || (NnUint)p >= nNodes || (NnUint)p == u || partner[p] != (int32_t)u)
            return;
    }

    // Valid symmetric 2-sockets/host pairing across all hosts!
    pairedReduce = true;
    pairLocalSock = localSock;
    pairLocalNode = (NnUint)myLocalPeer;
    pairIsHigh = (myNodeIndex > pairLocalNode);
    for (NnUint u = 0u; u < nNodes; u++) {
        if (u < (NnUint)partner[u]) {
            pairHostLow.push_back(u);
            pairHostHigh.push_back((NnUint)partner[u]);
        }
    }
    const NnUint nHosts = (NnUint)pairHostLow.size();
    pairHostSock.assign(nHosts, ~0u);
    for (NnUint h = 0u; h < nHosts; h++) {
        const NnUint roleNode = pairIsHigh ? pairHostHigh[h] : pairHostLow[h];
        if (roleNode == myNodeIndex) {
            pairMyHostIdx = h;
            pairHostSock[h] = ~0u;
        } else {
            const NnUint sock = (roleNode > myNodeIndex) ? (roleNode - 1u) : roleNode;
            pairRemoteSocks.push_back(sock);
            pairRemoteHostIdx.push_back(h);
            pairHostSock[h] = sock;
        }
    }
    if (myNodeIndex == 0u)
        printf("⭕ Paired host-reduce v2: %u hosts x 2 sockets (NUMA-0 NIC leader, 4x less NIC traffic)\n", nHosts);
    initPairedXdp(myNodeIndex);
}

void NnNetwork::initPairedXdp(NnUint myNodeIndex) {
#if defined(__linux__)
    xdpActive = false;
    if (!pairedReduce || pairIsHigh) return;
    const NnUint nHosts = (NnUint)pairHostLow.size();
    if (nHosts < 2u || nHosts > NnXdpTransport::MAX_HOSTS || pairRemoteSocks.empty()) return;

    const char *envIface = std::getenv("DLLAMA_XDP_IFACE");
    std::string myIfname;
    NnXdpPeerMeta myMeta{};
    NnXdpTransport::detectLocalMeta(envIface, sockets[pairRemoteSocks[0]], myIfname, myMeta);

    std::vector<NnXdpPeerMeta> allMeta(nHosts);
    allMeta[pairMyHostIdx] = myMeta;
    for (NnUint r = 0u; r < pairRemoteSocks.size(); r++)
        writeSocket(sockets[pairRemoteSocks[r]], &myMeta, sizeof(myMeta));
    for (NnUint r = 0u; r < pairRemoteSocks.size(); r++)
        readSocket(sockets[pairRemoteSocks[r]], &allMeta[pairRemoteHostIdx[r]], sizeof(NnXdpPeerMeta));

    uint16_t commonMaxPay = 0xFFFFu;
    for (NnUint h = 0u; h < nHosts; h++) {
        if (!allMeta[h].enabled) return;
        if (allMeta[h].maxPayload < commonMaxPay) commonMaxPay = allMeta[h].maxPayload;
    }

    uint16_t xdpPort = 19998u;
    if (const char *ep = std::getenv("DLLAMA_XDP_PORT")) {
        int pv = std::atoi(ep);
        if (pv > 1024 && pv < 65535) xdpPort = (uint16_t)pv;
    }
    uint32_t xdpQueue = 0u;
    if (const char *eq = std::getenv("DLLAMA_XDP_QUEUE")) {
        int qv = std::atoi(eq);
        if (qv >= 0 && qv < 64) xdpQueue = (uint32_t)qv;
    }

    NnXdpTransport *tr = new NnXdpTransport();
    uint8_t myOk = tr->init(myIfname, (uint16_t)pairMyHostIdx, (uint16_t)nHosts, allMeta.data(), commonMaxPay, xdpPort, xdpQueue) ? 1u : 0u;

    // TCP barrier ensures ALL hosts have finished XDP attach + bind + link-up before sending any XDP frames!
    uint8_t allOk = myOk;
    for (NnUint r = 0u; r < pairRemoteSocks.size(); r++)
        writeSocket(sockets[pairRemoteSocks[r]], &myOk, sizeof(myOk));
    for (NnUint r = 0u; r < pairRemoteSocks.size(); r++) {
        uint8_t peerOk = 0u;
        readSocket(sockets[pairRemoteSocks[r]], &peerOk, sizeof(peerOk));
        allOk &= peerOk;
    }

    if (!allOk) {
        delete tr;
        if (myNodeIndex == 0u) printf("⚠️ AF_XDP init failed on at least one host; falling back to TCP\n");
        return;
    }

    // 2-round live XDP self-test barrier (3s timeout) + TCP confirm
    uint8_t dummy[64];
    std::memset(dummy, (int)(pairMyHostIdx + 1u), sizeof(dummy));
    const uint8_t *ptrs[NnXdpTransport::MAX_HOSTS];
    uint8_t testOk = (tr->exchangeAll2All(dummy, sizeof(dummy), ptrs, 3000) &&
                      tr->exchangeAll2All(dummy, sizeof(dummy), ptrs, 3000)) ? 1u : 0u;
    uint8_t allTestOk = testOk;
    for (NnUint r = 0u; r < pairRemoteSocks.size(); r++)
        writeSocket(sockets[pairRemoteSocks[r]], &testOk, sizeof(testOk));
    for (NnUint r = 0u; r < pairRemoteSocks.size(); r++) {
        uint8_t pOk = 0u;
        readSocket(sockets[pairRemoteSocks[r]], &pOk, sizeof(pOk));
        allTestOk &= pOk;
    }
    if (!allTestOk) {
        delete tr;
        if (myNodeIndex == 0u) printf("⚠️ AF_XDP self-test failed; falling back to TCP\n");
        return;
    }

    xdpTransport = tr;
    xdpActive = true;
    if (myNodeIndex == 0u) {
        printf("⚡ AF_XDP ZEROCOPY active on %s (%u hosts, UDP:%u, maxPay=%u B, Z_SYNC fast path)\n",
            myIfname.c_str(), nHosts, (unsigned)xdpPort, (unsigned)commonMaxPay);
        fflush(stdout);
    }
#else
    (void)myNodeIndex;
#endif
}

// workers learn the root's decision the first time they sync
bool NnNetwork::boardReady() {
    if (board == nullptr) return false;
    std::uint32_t state = board->state.load(std::memory_order_acquire);
    for (unsigned long spins = 0; state == 0u; state = board->state.load(std::memory_order_acquire)) {
        shmRelax();
        if ((++spins & 0xFFFFFu) == 0u) checkShmPeers();
    }
    return state == 1u;
}

void NnNetwork::checkShmPeers() {
    for (NnUint i = 0; i < nSockets; i++)
        if (shmLinks[i] != nullptr) shmCheckPeer(shmLinks[i]);
}

NnNetwork::NnNetwork(std::vector<NnSocket> *sockets) {
    this->nSockets = sockets->size();
    this->sockets = new int[nSockets];
    for (NnUint i = 0; i < nSockets; i++)
        this->sockets[i] = sockets->at(i).release();
    this->sentBytes = new NnSize[nSockets]();
    this->recvBytes = new NnSize[nSockets]();
    this->shmLinks = new NnShmLink*[nSockets]();
    this->board = nullptr;
    this->boardRound = 0u;
    this->pairedReduce = false;
    this->pairLocalSock = 0u;
    this->pairLocalNode = 0u;
    this->pairIsHigh = false;
    this->pairMyHostIdx = 0u;
    this->pairShmReady.store(0u);
    this->pairAddDone.store(0u);
    this->pairPhase1Ready.store(0u);
    this->pairPhase2Done.store(0u);
    this->pairPhase3Ready.store(0u);
    this->pairBarCount.store(0u);
    this->pairBarGen.store(0u);
    this->xdpTransport = nullptr;
    this->xdpActive = false;
    this->asyncCommInited = false;
    this->asyncCommShutdown = false;
    this->asyncCommNThreads = 0u;
    this->asyncStartGen.store(0u);
    this->asyncDoneCount.store(0u);
    this->asyncDoneGen.store(0u);
    this->asyncSleeping.store(0u);
}

NnNetwork::~NnNetwork() {
    if (xdpTransport != nullptr) {
        delete xdpTransport;
        xdpTransport = nullptr;
        xdpActive = false;
    }
    if (asyncCommInited) {
        {
            std::lock_guard<std::mutex> lk(asyncMutex);
            asyncCommShutdown = true;
        }
        asyncCv.notify_all();
        for (auto &th : asyncCommThreads)
            if (th.joinable()) th.join();
    }
    delete[] sentBytes;
    delete[] recvBytes;
    for (NnUint i = 0; i < nSockets; i++)
        delete shmLinks[i];
    delete[] shmLinks;
#if NN_SHM_SUPPORTED
    if (board != nullptr) munmap(board, sizeof(NnShmBoard));
#endif
    for (NnUint i = 0; i < nSockets; i++)
        destroySocket(sockets[i]);
    delete[] sockets;
    printf("⭕ Network is closed\n");
}

void NnNetwork::setTurbo(bool enabled) {
    for (NnUint i = 0; i < nSockets; i++) {
        ::setNonBlocking(sockets[i], enabled);
    }
}

void NnNetwork::write(const NnUint socketIndex, const void *data, const NnSize size) {
    assert(socketIndex < nSockets);

    if (shmLinks[socketIndex] != nullptr) {
        shmWrite(shmLinks[socketIndex], data, size);
        sentBytes[socketIndex] += size;
        return;
    }
    NnByte *current = (NnByte *)data;
    int s = sockets[socketIndex];
    for (NnSize chunk = 0; chunk < size; chunk += MAX_CHUNK_SIZE) {
        NnSize chunkSize = chunk + MAX_CHUNK_SIZE < size ? MAX_CHUNK_SIZE : size - chunk;
        writeSocket(s, current, chunkSize);
        current += chunkSize;
    }
    sentBytes[socketIndex] += size;
}

void NnNetwork::read(const NnUint socketIndex, void *data, const NnSize size) {
    assert(socketIndex < nSockets);

    if (shmLinks[socketIndex] != nullptr) {
        shmRead(shmLinks[socketIndex], data, size);
        recvBytes[socketIndex] += size;
        return;
    }
    NnByte *current = (NnByte *)data;
    int s = sockets[socketIndex];
    for (NnSize chunk = 0; chunk < size; chunk += MAX_CHUNK_SIZE) {
        NnSize chunkSize = chunk + MAX_CHUNK_SIZE < size ? MAX_CHUNK_SIZE : size - chunk;
        readSocket(s, current, chunkSize);
        current += chunkSize;
    }
    recvBytes[socketIndex] += size;
}

void NnNetwork::writeAck(const NnUint socketIndex) {
    assert(socketIndex >= 0 && socketIndex < nSockets);
    if (shmLinks[socketIndex] != nullptr) {
        NnUint packet = ACK;
        shmWrite(shmLinks[socketIndex], &packet, sizeof(packet));
        return;
    }
    writeAckPacket(sockets[socketIndex]);
}

void NnNetwork::readAck(const NnUint socketIndex) {
    assert(socketIndex >= 0 && socketIndex < nSockets);
    if (shmLinks[socketIndex] != nullptr) {
        NnUint packet;
        shmRead(shmLinks[socketIndex], &packet, sizeof(packet));
        if (packet != ACK)
            throw std::runtime_error("Invalid ack packet");
        return;
    }
    readAckPacket(sockets[socketIndex]);
}

bool NnNetwork::tryReadWithMaxAttempts(NnUint socketIndex, void *data, NnSize size, unsigned long maxAttempts) {
    assert(socketIndex >= 0 && socketIndex < nSockets);
    if (shmLinks[socketIndex] != nullptr) {
        NnShmLink *l = shmLinks[socketIndex];
        for (unsigned long attempt = 0; shmAvailable(l) < size; attempt++) {
            if (maxAttempts > 0 && attempt >= maxAttempts) {
                // nothing to do: after a while stop burning the core, and notice a peer that has gone
                if (++l->idleReads > 200u) {
                    shmCheckPeer(l);
                    usleep(200);
                }
                return false;
            }
            shmRelax();
        }
        l->idleReads = 0;
        shmRead(l, data, size);
        recvBytes[socketIndex] += size;
        return true;
    }
    if (tryReadSocket(sockets[socketIndex], data, size, maxAttempts)) {
        recvBytes[socketIndex] += size;
        return true;
    }
    return false;
}

void NnNetwork::writeMany(NnUint n, NnSocketIo *ios) {
    bool isWriting;
    NnSize nBytes = 0;
    for (NnUint i = 0; i < n; i++) {
        NnSocketIo *io = &ios[i];
        assert(io->socketIndex < nSockets);
        sentBytes[io->socketIndex] += io->size;
    }
    do {
        isWriting = false;
        for (NnUint i = 0; i < n; i++) {
            NnSocketIo *io = &ios[i];
            if (io->size > 0) {
                if (shmLinks[io->socketIndex] != nullptr) {
                    shmWrite(shmLinks[io->socketIndex], io->data, io->size);
                    io->size = 0;
                    continue;
                }
                isWriting = true;
                int socket = sockets[io->socketIndex];
                ssize_t chunkSize = io->size > MAX_CHUNK_SIZE ? MAX_CHUNK_SIZE : io->size;
                ssize_t s = send(socket, (const char*)io->data, chunkSize, 0);
                if (s < 0) {
                    if (isEagainError()) {
                        continue;
                    }
                    throw NnTransferSocketException(SOCKET_LAST_ERRCODE, SOCKET_LAST_ERROR);
                } else if (s == 0) {
                    throw NnTransferSocketException(0, "Socket closed");
                }
                io->size -= s;
                io->data = (char*)io->data + s;
            }
        }
    } while (isWriting);
}

void NnNetwork::writeAll(void *data, NnSize size) {
    std::vector<NnSocketIo> ios(nSockets);
    for (NnUint i = 0; i < nSockets; i++) {
        NnSocketIo *io = &ios[i];
        io->socketIndex = i;
        io->data = data;
        io->size = size;
    }
    writeMany(nSockets, &ios[0]);
}

void NnNetwork::readMany(NnUint n, NnSocketIo *ios) {
    bool isReading;
    unsigned long shmSpins = 0;
    NnSize nBytes = 0;
    for (NnUint i = 0; i < n; i++) {
        NnSocketIo *io = &ios[i];
        assert(io->socketIndex < nSockets);
        recvBytes[io->socketIndex] += io->size;
    }
    do {
        isReading = false;
        for (NnUint i = 0; i < n; i++) {
            NnSocketIo *io = &ios[i];
            if (io->size > 0) {
                isReading = true;
                if (shmLinks[io->socketIndex] != nullptr) {
                    NnShmLink *l = shmLinks[io->socketIndex];
                    const NnSize got = shmReadSome(l, (NnByte *)io->data, io->size);
                    io->size -= got;
                    io->data = (char*)io->data + got;
                    if (got == 0) {
                        shmRelax();
                        if ((++shmSpins & 0xFFFFFu) == 0u) shmCheckPeer(l);
                    }
                    continue;
                }
                int socket = sockets[io->socketIndex];
                ssize_t r = recv(socket, (char*)io->data, io->size, 0);
                if (r < 0) {
                    if (isEagainError()) {
                        continue;
                    }
                    throw NnTransferSocketException(SOCKET_LAST_ERRCODE, SOCKET_LAST_ERROR);
                } else if (r == 0) {
                    throw NnTransferSocketException(0, "Socket closed");
                }
                io->size -= r;
                io->data = (char*)io->data + r;
            }
        }
    } while (isReading);
}

void NnNetwork::getStats(NnSize *sentBytes, NnSize *recvBytes) {
    *sentBytes = 0;
    *recvBytes = 0;
    for (NnUint i = 0; i < nSockets; i++) {
        *sentBytes += this->sentBytes[i];
        *recvBytes += this->recvBytes[i];
    }
    resetStats();
}

void NnNetwork::resetStats() {
    for (NnUint i = 0; i < nSockets; i++) {
        sentBytes[i] = 0;
        recvBytes[i] = 0;
    }
}

static void syncFromNode(NnNetwork *network, NnUint me, NnUint nNodes, NnUint owner, NnByte *pipe, NnSize rowBytes, NnUint batchSize, NnUint partIndex, NnUint nParts, NnUint threadIndex) {
    if (threadIndex != 0u) return;
    const NnUint np = (nParts == 0u) ? 1u : nParts;
    const NnSize partBytes = rowBytes / np;
    const NnSize partOff = (NnSize)partIndex * partBytes;
    const NnSize totalBytes = partBytes * batchSize;
    std::vector<NnByte> tmp(totalBytes);
    auto pack = [&]() {
        for (NnUint b = 0u; b < batchSize; b++)
            std::memcpy(tmp.data() + (NnSize)b * partBytes, pipe + (NnSize)b * rowBytes + partOff, partBytes);
    };
    auto unpack = [&]() {
        for (NnUint b = 0u; b < batchSize; b++)
            std::memcpy(pipe + (NnSize)b * rowBytes + partOff, tmp.data() + (NnSize)b * partBytes, partBytes);
    };
    if (owner == 0u) {
        if (me == 0u) {
            pack();
            std::vector<NnSocketIo> ios(network->nSockets);
            for (NnUint s = 0u; s < network->nSockets; s++) {
                ios[s].socketIndex = s; ios[s].data = tmp.data(); ios[s].size = totalBytes;
            }
            if (network->nSockets > 0u) network->writeMany(network->nSockets, ios.data());
        } else {
            NnSocketIo io{ 0u, tmp.data(), totalBytes };
            network->readMany(1u, &io);
            unpack();
        }
    } else {
        if (me == owner) {
            pack();
            NnSocketIo io{ 0u, tmp.data(), totalBytes };
            network->writeMany(1u, &io);
        } else if (me == 0u) {
            const NnUint ownerSock = owner - 1u;
            NnSocketIo rio{ ownerSock, tmp.data(), totalBytes };
            network->readMany(1u, &rio);
            unpack();
            std::vector<NnSocketIo> ios;
            ios.reserve(network->nSockets);
            for (NnUint s = 0u; s < network->nSockets; s++) {
                if (s == ownerSock) continue;
                ios.push_back(NnSocketIo{ s, tmp.data(), totalBytes });
            }
            if (!ios.empty()) network->writeMany((NnUint)ios.size(), ios.data());
        } else {
            NnSocketIo io{ 0u, tmp.data(), totalBytes };
            network->readMany(1u, &io);
            unpack();
        }
    }
}

static void syncWithRoot(NnNetwork *network, NnByte nodeIndex, NnByte *buffer, NnSize nBytes, NnUint nThreads, NnUint threadIndex) {
    if (nodeIndex == 0) {
        // root

        NnUint nSocketsPerThread = network->nSockets / nThreads + (network->nSockets % nThreads > threadIndex ? 1 : 0);
        if (nSocketsPerThread == 0) return;

        std::vector<NnSocketIo> ios(nSocketsPerThread);
        for (NnUint i = 0; i < nSocketsPerThread; i++) {
            ios[i].socketIndex = threadIndex + i * nThreads;
            ios[i].data = buffer;
            ios[i].size = nBytes;
        }
        network->writeMany(nSocketsPerThread, &ios[0]);
    } else {
        // worker

        if (threadIndex != 0) return;

        NnSocketIo ios;
        ios.data = buffer;
        ios.size = nBytes;
        ios.socketIndex = 0; // root
        network->readMany(1, &ios);
    }
}

// DLLAMA_SYNC_STATS=1: per peer socket, average time from entering the all-gather until the peer's slice arrived
// (wait) and how long our own send took. Written every 3072 all-gathers to /tmp/dlsync-node<N>.log.
static bool syncStatsEnabled() {
    static const bool enabled = [] { const char *v = std::getenv("DLLAMA_SYNC_STATS"); return v != nullptr && v[0] == '1'; }();
    return enabled;
}
static std::atomic<unsigned long long> gSyncWaitNs[64], gSyncSendNs[64], gSyncCount[64];
static std::atomic<unsigned long long> gSyncStepNs(0), gSyncSteps(0);
static inline unsigned long long syncNowNs() {
    return (unsigned long long)std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// DLLAMA_ARGMAX_LOGITS=1 (greedy only, set on every node): for the logits gather (worker -> root), each worker
// sends only its slice's best (value, global index) and second best value, in the first 12 bytes of its slice,
// instead of the whole slice. The second best lets the root tell how sure a prediction is.
bool logitsArgmaxEnabled() {
    static const bool enabled = [] { const char *v = std::getenv("DLLAMA_ARGMAX_LOGITS"); return v != nullptr && v[0] == '1'; }();
    return enabled;
}

// DLLAMA_TOPK_LOGITS=<K> (set on every node, e.g. 64): each worker sends only its slice's top-K
// (value, global index) pairs sorted descending, cutting sampled (TEMP > 0) logits traffic by ~240x
// and letting root run softmax/top-p over nNodes*K candidates instead of the full vocab.
// Note: first 3 floats match argmax layout (bestVal, bestGlobalIdx, secondVal) so MTP argmax works identically.
NnUint logitsTopKCount() {
    static const NnUint k = []() -> NnUint {
        if (logitsArgmaxEnabled()) return 0u;
        const char *v = std::getenv("DLLAMA_TOPK_LOGITS");
        if (v == nullptr || v[0] == 0) return 0u;
        const int val = std::atoi(v);
        if (val < 2) return 0u;
        return (NnUint)std::min(val, 256);
    }();
    return k;
}

static void packSliceArgmax(float *slice, NnSize n, NnUint nodeIndex) {
    NnSize best = 0;
    float bestVal = slice[0];
    float second = -1e30f;
    NnSize k = 0;
#if defined(__AVX2__)
    if (n >= 16u) {
        __m256 vmax = _mm256_loadu_ps(slice);
        __m256i vidx = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
        const __m256i vstep = _mm256_set1_epi32(8);
        __m256i vcur = vidx;
        for (k = 8u; k + 8u <= n; k += 8u) {
            vcur = _mm256_add_epi32(vcur, vstep);
            const __m256 v = _mm256_loadu_ps(slice + k);
            const __m256 cmp = _mm256_cmp_ps(v, vmax, _CMP_GT_OQ);
            vmax = _mm256_blendv_ps(vmax, v, cmp);
            vidx = _mm256_blendv_epi8(vidx, vcur, _mm256_castps_si256(cmp));
        }
        float vals[8]; int idxs[8];
        _mm256_storeu_ps(vals, vmax);
        _mm256_storeu_si256((__m256i *)idxs, vidx);
        bestVal = vals[0]; best = (NnSize)idxs[0];
        for (int t = 1; t < 8; t++) {
            if (vals[t] > bestVal) { second = bestVal; bestVal = vals[t]; best = (NnSize)idxs[t]; }
            else if (vals[t] > second) { second = vals[t]; }
        }
    }
#endif
    for (; k < n; k++) {
        if (slice[k] > bestVal) { second = bestVal; bestVal = slice[k]; best = k; }
        else if (slice[k] > second && k != best) { second = slice[k]; }
    }
    slice[0] = bestVal;
    slice[1] = (float)(n * nodeIndex + best);
    slice[2] = second;
}

static void packSliceTopK(float *slice, NnSize n, NnUint nodeIndex, NnUint topK) {
    const NnUint K = (NnUint)std::min<NnSize>(topK, n);
    struct Item { float v; NnUint i; };
    Item heap[256];
    for (NnUint i = 0u; i < K; i++)
        heap[i] = Item{slice[i], i};
    auto siftDown = [&](NnUint idx) {
        while (true) {
            NnUint l = 2u * idx + 1u;
            if (l >= K) break;
            NnUint smallest = l;
            NnUint r = l + 1u;
            if (r < K && heap[r].v < heap[l].v) smallest = r;
            if (heap[idx].v <= heap[smallest].v) break;
            std::swap(heap[idx], heap[smallest]);
            idx = smallest;
        }
    };
    for (int i = (int)(K / 2u) - 1; i >= 0; i--)
        siftDown((NnUint)i);
    float thresh = heap[0].v;
    for (NnSize i = K; i < n; i++) {
        const float v = slice[i];
        if (v > thresh) {
            heap[0] = Item{v, (NnUint)i};
            siftDown(0u);
            thresh = heap[0].v;
        }
    }
    std::sort(heap, heap + K, [](const Item &a, const Item &b) {
        return a.v > b.v || (a.v == b.v && a.i < b.i);
    });
    const NnSize base = n * nodeIndex;
    for (NnUint j = 0u; j < K; j++) {
        slice[2u * j] = heap[j].v;
        slice[2u * j + 1u] = (float)(base + heap[j].i);
    }
    for (NnUint j = K; j < topK; j++) {
        slice[2u * j] = -1e30f;
        slice[2u * j + 1u] = 0.0f;
    }
}

static void syncNodeSlices(bool onlyFromWorkerToRoot, NnNetwork *network, NnUint nodeIndex, NnUint nNodes, NnByte *buffer, NnSize nBytes, NnUint nThreads, NnUint threadIndex) {
    bool isWorker = nodeIndex != 0;
    NnUint nSockets = onlyFromWorkerToRoot && isWorker ? 1 : network->nSockets;
    NnUint nSocketsPerThread = nSockets / nThreads + (nSockets % nThreads > threadIndex ? 1 : 0);
    if (nSocketsPerThread == 0) return;
    NnSize sliceBytes = nBytes / nNodes;

    NnSocketIo iosStack[16];
    std::vector<NnSocketIo> iosHeap;
    NnSocketIo *ios = iosStack;
    if (nSocketsPerThread > 16u) { iosHeap.resize(nSocketsPerThread); ios = iosHeap.data(); }
    const bool stats = syncStatsEnabled() && !onlyFromWorkerToRoot && nSocketsPerThread == 1u;
    const unsigned long long t0 = stats ? syncNowNs() : 0u;
    unsigned long long t1 = t0;

    const bool compactArgmax = onlyFromWorkerToRoot && logitsArgmaxEnabled();
    const NnUint topK = (onlyFromWorkerToRoot && !compactArgmax) ? logitsTopKCount() : 0u;
    if (isWorker && (compactArgmax || topK > 0u)) {
        float *slice = (float *)&buffer[sliceBytes * nodeIndex];
        const NnSize n = sliceBytes / sizeof(float);
        if (compactArgmax)
            packSliceArgmax(slice, n, nodeIndex);
        else
            packSliceTopK(slice, n, nodeIndex, topK);
    }
    const NnSize sendBytes = compactArgmax ? (3u * sizeof(float))
        : (topK > 0u ? (2u * topK * sizeof(float)) : sliceBytes);

    if (!onlyFromWorkerToRoot || isWorker) {
        NnByte *mySliceData = &buffer[sliceBytes * nodeIndex];

        for (NnUint i = 0; i < nSocketsPerThread; i++) {
            NnUint socketIndex = threadIndex + i * nThreads;
            ios[i].socketIndex = socketIndex;
            ios[i].data = mySliceData;
            ios[i].size = sendBytes;
        }
        network->writeMany(nSocketsPerThread, &ios[0]);
        if (stats) t1 = syncNowNs();
    }

    if (!onlyFromWorkerToRoot || !isWorker) {
        for (NnUint i = 0; i < nSocketsPerThread; i++) {
            NnUint socketIndex = threadIndex + i * nThreads;
            NnUint sliceIndex = socketIndex >= nodeIndex ? socketIndex + 1 : socketIndex;
            NnByte *sliceData = &buffer[sliceBytes * sliceIndex];
            ios[i].socketIndex = socketIndex;
            ios[i].data = sliceData;
            ios[i].size = sendBytes;
        }
        network->readMany(nSocketsPerThread, &ios[0]);
        if (stats) {
            const NnUint sock = ios[0].socketIndex;
            gSyncWaitNs[sock] += syncNowNs() - t0;
            gSyncSendNs[sock] += t1 - t0;
            gSyncCount[sock] += 1u;
        }
    }
}

// All batch rows in one message per peer: pack this node's slice of every row, send once, unpack what arrives.
// One round trip per sync instead of one per row (matters for speculative verification batches).
static inline void q80AddBlocks(NnBlockQ80 *dst, const NnBlockQ80 *a, const NnBlockQ80 *b, NnUint nBlocks) {
#if defined(__AVX2__) && defined(__F16C__)
    const __m256 absMask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    const __m256i perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    for (NnUint i = 0u; i < nBlocks; i++) {
        const __m256 da = _mm256_set1_ps(CONVERT_F16_TO_F32(a[i].d));
        const __m256 db = _mm256_set1_ps(CONVERT_F16_TO_F32(b[i].d));
        const __m128i aLo = _mm_loadu_si128((const __m128i *)a[i].qs);
        const __m128i aHi = _mm_loadu_si128((const __m128i *)(a[i].qs + 16));
        const __m128i bLo = _mm_loadu_si128((const __m128i *)b[i].qs);
        const __m128i bHi = _mm_loadu_si128((const __m128i *)(b[i].qs + 16));
        const __m256 v0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(bLo)), db,
            _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(aLo)), da));
        const __m256 v1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(bLo, 8))), db,
            _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(aLo, 8))), da));
        const __m256 v2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(bHi)), db,
            _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(aHi)), da));
        const __m256 v3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(bHi, 8))), db,
            _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(aHi, 8))), da));
        const __m256 m01 = _mm256_max_ps(_mm256_and_ps(v0, absMask), _mm256_and_ps(v1, absMask));
        const __m256 m23 = _mm256_max_ps(_mm256_and_ps(v2, absMask), _mm256_and_ps(v3, absMask));
        const __m256 maxAbs = _mm256_max_ps(m01, m23);
        __m128 m128 = _mm_max_ps(_mm256_extractf128_ps(maxAbs, 1), _mm256_castps256_ps128(maxAbs));
        m128 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
        m128 = _mm_max_ss(m128, _mm_shuffle_ps(m128, m128, _MM_SHUFFLE(1, 1, 1, 1)));
        const float amax = _mm_cvtss_f32(m128);
        const float d = amax / 127.0f;
        const float id = (d != 0.0f) ? 1.0f / d : 0.0f;
        dst[i].d = CONVERT_F32_TO_F16(d);
        const __m256 idVec = _mm256_set1_ps(id);
        const __m256i i0 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(v0, idVec), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
        const __m256i i1 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(v1, idVec), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
        const __m256i i2 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(v2, idVec), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
        const __m256i i3 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(v3, idVec), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
        const __m256i p01 = _mm256_packs_epi32(i0, i1);
        const __m256i p23 = _mm256_packs_epi32(i2, i3);
        _mm256_storeu_si256((__m256i *)dst[i].qs, _mm256_permutevar8x32_epi32(_mm256_packs_epi16(p01, p23), perm));
    }
#else
    for (NnUint i = 0u; i < nBlocks; i++) {
        const float da = CONVERT_F16_TO_F32(a[i].d);
        const float db = CONVERT_F16_TO_F32(b[i].d);
        float v[Q80_BLOCK_SIZE];
        float amax = 0.0f;
        for (NnUint k = 0u; k < Q80_BLOCK_SIZE; k++) {
            v[k] = (float)a[i].qs[k] * da + (float)b[i].qs[k] * db;
            const float av = v[k] < 0.0f ? -v[k] : v[k];
            if (av > amax) amax = av;
        }
        const float d = amax / 127.0f;
        const float id = (d != 0.0f) ? 1.0f / d : 0.0f;
        dst[i].d = CONVERT_F32_TO_F16(d);
        for (NnUint k = 0u; k < Q80_BLOCK_SIZE; k++) {
            int q = (int)std::round(v[k] * id);
            if (q > 127) q = 127;
            else if (q < -127) q = -127;
            dst[i].qs[k] = (int8_t)q;
        }
    }
#endif
}


// Sum nHosts Q80 blocks at identical offsets into dst[0..nBlocks-1] in AVX2 F32 -> 1 Q80 block (4x less SHM & HC_POST!)
static inline void q80AddNBlocks(NnBlockQ80 *dst, const NnBlockQ80 *const *srcs, NnUint nHosts, NnUint nBlocks) {
#if defined(__AVX2__) && defined(__F16C__)
    const __m256 absMask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    const __m256i perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    for (NnUint i = 0u; i < nBlocks; i++) {
        const NnBlockQ80 *s0 = &srcs[0][i];
        const __m256 d0 = _mm256_set1_ps(CONVERT_F16_TO_F32(s0->d));
        const __m128i lo0 = _mm_loadu_si128((const __m128i *)s0->qs);
        const __m128i hi0 = _mm_loadu_si128((const __m128i *)(s0->qs + 16));
        __m256 v0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo0)), d0);
        __m256 v1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo0, 8))), d0);
        __m256 v2 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi0)), d0);
        __m256 v3 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi0, 8))), d0);
        for (NnUint h = 1u; h < nHosts; h++) {
            const NnBlockQ80 *sh = &srcs[h][i];
            const __m256 dh = _mm256_set1_ps(CONVERT_F16_TO_F32(sh->d));
            const __m128i loh = _mm_loadu_si128((const __m128i *)sh->qs);
            const __m128i hih = _mm_loadu_si128((const __m128i *)(sh->qs + 16));
            v0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(loh)), dh, v0);
            v1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(loh, 8))), dh, v1);
            v2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hih)), dh, v2);
            v3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hih, 8))), dh, v3);
        }
        const __m256 m01 = _mm256_max_ps(_mm256_and_ps(v0, absMask), _mm256_and_ps(v1, absMask));
        const __m256 m23 = _mm256_max_ps(_mm256_and_ps(v2, absMask), _mm256_and_ps(v3, absMask));
        const __m256 maxAbs = _mm256_max_ps(m01, m23);
        __m128 m128 = _mm_max_ps(_mm256_extractf128_ps(maxAbs, 1), _mm256_castps256_ps128(maxAbs));
        m128 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
        m128 = _mm_max_ss(m128, _mm_shuffle_ps(m128, m128, _MM_SHUFFLE(1, 1, 1, 1)));
        const float amax = _mm_cvtss_f32(m128);
        const float d = amax / 127.0f;
        const float id = (d != 0.0f) ? 1.0f / d : 0.0f;
        dst[i].d = CONVERT_F32_TO_F16(d);
        const __m256 idVec = _mm256_set1_ps(id);
        const __m256i i0 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(v0, idVec), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
        const __m256i i1 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(v1, idVec), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
        const __m256i i2 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(v2, idVec), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
        const __m256i i3 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(v3, idVec), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
        const __m256i p01 = _mm256_packs_epi32(i0, i1);
        const __m256i p23 = _mm256_packs_epi32(i2, i3);
        _mm256_storeu_si256((__m256i *)dst[i].qs, _mm256_permutevar8x32_epi32(_mm256_packs_epi16(p01, p23), perm));
    }
#else
    for (NnUint i = 0u; i < nBlocks; i++) {
        float v[Q80_BLOCK_SIZE] = {0};
        for (NnUint h = 0u; h < nHosts; h++) {
            const float dh = CONVERT_F16_TO_F32(srcs[h][i].d);
            for (NnUint k = 0u; k < Q80_BLOCK_SIZE; k++) v[k] += (float)srcs[h][i].qs[k] * dh;
        }
        float amax = 0.0f;
        for (NnUint k = 0u; k < Q80_BLOCK_SIZE; k++) {
            const float av = v[k] < 0.0f ? -v[k] : v[k];
            if (av > amax) amax = av;
        }
        const float d = amax / 127.0f;
        const float id = (d != 0.0f) ? 1.0f / d : 0.0f;
        dst[i].d = CONVERT_F32_TO_F16(d);
        for (NnUint k = 0u; k < Q80_BLOCK_SIZE; k++) {
            int q = (int)std::round(v[k] * id);
            if (q > 127) q = 127; else if (q < -127) q = -127;
            dst[i].qs[k] = (int8_t)q;
        }
    }
#endif
}

static std::atomic<int> gAllReduceModeOverride(-1);
static std::atomic<NnUint> gButterflyMinBatchOverride(0u);

static std::atomic<int> gXdpOverride(-1);

void nnSetAllReduceMode(int mode, NnUint minBatch) {
    gAllReduceModeOverride.store(mode, std::memory_order_release);
    gButterflyMinBatchOverride.store(minBatch, std::memory_order_release);
}

void nnSetXdpOverride(int mode) {
    gXdpOverride.store(mode, std::memory_order_release);
}

static std::atomic<unsigned long long> gEchoResetGen(1ull);
void nnResetEchoError() {
    gEchoResetGen.fetch_add(1ull, std::memory_order_release);
}

#if defined(__AVX2__) && defined(__F16C__)
// Orthogonal 32-point Fast Walsh-Hadamard Transform across 4 YMM registers (v0..v3 = x[0..31]).
// Self-inverse up to factor 32: FWHT32(FWHT32(x)) == 32 * x.
static inline void fwht32_avx2(__m256 &v0, __m256 &v1, __m256 &v2, __m256 &v3) {
    __m256 t0 = _mm256_add_ps(v0, v2);
    __m256 t2 = _mm256_sub_ps(v0, v2);
    __m256 t1 = _mm256_add_ps(v1, v3);
    __m256 t3 = _mm256_sub_ps(v1, v3);
    v0 = _mm256_add_ps(t0, t1);
    v1 = _mm256_sub_ps(t0, t1);
    v2 = _mm256_add_ps(t2, t3);
    v3 = _mm256_sub_ps(t2, t3);
    auto inner8 = [](__m256 &v) {
        __m256 sw = _mm256_permute2f128_ps(v, v, 0x01);
        v = _mm256_blend_ps(_mm256_add_ps(v, sw), _mm256_sub_ps(sw, v), 0xF0);
        sw = _mm256_shuffle_ps(v, v, _MM_SHUFFLE(1, 0, 3, 2));
        v = _mm256_blend_ps(_mm256_add_ps(v, sw), _mm256_sub_ps(sw, v), 0xCC);
        sw = _mm256_shuffle_ps(v, v, _MM_SHUFFLE(2, 3, 0, 1));
        v = _mm256_blend_ps(_mm256_add_ps(v, sw), _mm256_sub_ps(sw, v), 0xAA);
    };
    inner8(v0); inner8(v1); inner8(v2); inner8(v3);
}

static inline void packF32ToQ80_avx2(NnBlockQ80 *dst, __m256 v0, __m256 v1, __m256 v2, __m256 v3) {
    const __m256 absMask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    const __m256i perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    const __m256 maxAbs = _mm256_max_ps(
        _mm256_max_ps(_mm256_and_ps(v0, absMask), _mm256_and_ps(v1, absMask)),
        _mm256_max_ps(_mm256_and_ps(v2, absMask), _mm256_and_ps(v3, absMask)));
    __m128 m128 = _mm_max_ps(_mm256_extractf128_ps(maxAbs, 1), _mm256_castps256_ps128(maxAbs));
    m128 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
    m128 = _mm_max_ss(m128, _mm_shuffle_ps(m128, m128, _MM_SHUFFLE(1, 1, 1, 1)));
    const float amax = _mm_cvtss_f32(m128);
    const float d = amax / 127.0f;
    const float id = (d != 0.0f) ? 1.0f / d : 0.0f;
    dst->d = CONVERT_F32_TO_F16(d);
    const __m256 idv = _mm256_set1_ps(id);
    const __m256i i0 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(v0, idv), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
    const __m256i i1 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(v1, idv), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
    const __m256i i2 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(v2, idv), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
    const __m256i i3 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(v3, idv), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
    const __m256i p01 = _mm256_packs_epi32(i0, i1);
    const __m256i p23 = _mm256_packs_epi32(i2, i3);
    _mm256_storeu_si256((__m256i *)dst->qs, _mm256_permutevar8x32_epi32(_mm256_packs_epi16(p01, p23), perm));
}

static inline void unpackQ40ToF32_avx2(const NnBlockQ40 *src, __m256 &v0, __m256 &v1, __m256 &v2, __m256 &v3) {
    const __m256 d = _mm256_set1_ps(CONVERT_F16_TO_F32(src->d));
    const __m128i bytes = _mm_loadu_si128((const __m128i *)src->qs);
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const __m128i bias8 = _mm_set1_epi8(8);
    const __m128i lo = _mm_sub_epi8(_mm_and_si128(bytes, mask0f), bias8);
    const __m128i hi = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(bytes, 4), mask0f), bias8);
    v0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo)), d);
    v1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8))), d);
    v2 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi)), d);
    v3 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8))), d);
}

static inline void packF32ToQ40_avx2(NnBlockQ40 *dst, __m256 v0, __m256 v1, __m256 v2, __m256 v3, float *echoErr) {
    const __m256 absMask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    const __m256 maxAbs = _mm256_max_ps(
        _mm256_max_ps(_mm256_and_ps(v0, absMask), _mm256_and_ps(v1, absMask)),
        _mm256_max_ps(_mm256_and_ps(v2, absMask), _mm256_and_ps(v3, absMask)));
    __m128 m128 = _mm_max_ps(_mm256_extractf128_ps(maxAbs, 1), _mm256_castps256_ps128(maxAbs));
    m128 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
    m128 = _mm_max_ss(m128, _mm_shuffle_ps(m128, m128, _MM_SHUFFLE(1, 1, 1, 1)));
    const float amax = _mm_cvtss_f32(m128);
    const float d = amax / 7.0f;
    const float id = (d != 0.0f) ? 1.0f / d : 0.0f;
    dst->d = CONVERT_F32_TO_F16(d);
    const float dEff = CONVERT_F16_TO_F32(dst->d);
    const __m256 idv = _mm256_set1_ps(id);
    const __m256 loClamp = _mm256_set1_ps(-7.0f);
    const __m256 hiClamp = _mm256_set1_ps(7.0f);
    const __m256 q0f = _mm256_min_ps(hiClamp, _mm256_max_ps(loClamp, _mm256_round_ps(_mm256_mul_ps(v0, idv), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)));
    const __m256 q1f = _mm256_min_ps(hiClamp, _mm256_max_ps(loClamp, _mm256_round_ps(_mm256_mul_ps(v1, idv), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)));
    const __m256 q2f = _mm256_min_ps(hiClamp, _mm256_max_ps(loClamp, _mm256_round_ps(_mm256_mul_ps(v2, idv), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)));
    const __m256 q3f = _mm256_min_ps(hiClamp, _mm256_max_ps(loClamp, _mm256_round_ps(_mm256_mul_ps(v3, idv), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)));
    if (echoErr != nullptr) {
        const __m256 dv = _mm256_set1_ps(dEff);
        _mm256_storeu_ps(echoErr + 0, _mm256_fnmadd_ps(q0f, dv, v0));
        _mm256_storeu_ps(echoErr + 8, _mm256_fnmadd_ps(q1f, dv, v1));
        _mm256_storeu_ps(echoErr + 16, _mm256_fnmadd_ps(q2f, dv, v2));
        _mm256_storeu_ps(echoErr + 24, _mm256_fnmadd_ps(q3f, dv, v3));
    }
    const __m256i bias = _mm256_set1_epi32(8);
    const __m256i i0 = _mm256_add_epi32(_mm256_cvtps_epi32(q0f), bias);
    const __m256i i1 = _mm256_add_epi32(_mm256_cvtps_epi32(q1f), bias);
    const __m256i i2 = _mm256_add_epi32(_mm256_cvtps_epi32(q2f), bias);
    const __m256i i3 = _mm256_add_epi32(_mm256_cvtps_epi32(q3f), bias);
    const __m256i lo16 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i0, i1), 0xD8);
    const __m256i hi16 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i2, i3), 0xD8);
    const __m256i u8all = _mm256_packus_epi16(lo16, hi16);
    const __m128i loBytes = _mm_unpacklo_epi64(_mm256_castsi256_si128(u8all), _mm256_extracti128_si256(u8all, 1));
    const __m128i hiBytes = _mm_unpackhi_epi64(_mm256_castsi256_si128(u8all), _mm256_extracti128_si256(u8all, 1));
    const __m128i packed = _mm_or_si128(loBytes, _mm_slli_epi16(hiBytes, 4));
    _mm_storeu_si128((__m128i *)dst->qs, packed);
}
#else
static inline void fwht32_scalar(float v[32]) {
    for (int len = 1; len < 32; len <<= 1) {
        for (int i = 0; i < 32; i += (len << 1)) {
            for (int j = 0; j < len; j++) {
                float a = v[i + j], b = v[i + j + len];
                v[i + j] = a + b;
                v[i + j + len] = a - b;
            }
        }
    }
}
static inline void unpackQ40ToF32_scalar(const NnBlockQ40 *src, float v[32]) {
    const float d = CONVERT_F16_TO_F32(src->d);
    for (int k = 0; k < 16; k++) {
        v[k] = (float)((int)(src->qs[k] & 0x0Fu) - 8) * d;
        v[k + 16] = (float)((int)(src->qs[k] >> 4) - 8) * d;
    }
}
static inline void packF32ToQ40_scalar(NnBlockQ40 *dst, const float v[32], float *echoErr) {
    float amax = 0.0f;
    for (int k = 0; k < 32; k++) { float av = v[k] < 0.0f ? -v[k] : v[k]; if (av > amax) amax = av; }
    const float d = amax / 7.0f;
    const float id = (d != 0.0f) ? 1.0f / d : 0.0f;
    dst->d = CONVERT_F32_TO_F16(d);
    const float dEff = CONVERT_F16_TO_F32(dst->d);
    int q[32];
    for (int k = 0; k < 32; k++) {
        int qi = (int)std::round(v[k] * id);
        if (qi > 7) qi = 7; else if (qi < -7) qi = -7;
        q[k] = qi;
        if (echoErr != nullptr) echoErr[k] = v[k] - (float)qi * dEff;
    }
    for (int k = 0; k < 16; k++)
        dst->qs[k] = (std::uint8_t)(((q[k] + 8) & 0x0F) | (((q[k + 16] + 8) & 0x0F) << 4));
}
static inline void packF32ToQ80_scalar(NnBlockQ80 *dst, const float v[32]) {
    float amax = 0.0f;
    for (int k = 0; k < 32; k++) { float av = v[k] < 0.0f ? -v[k] : v[k]; if (av > amax) amax = av; }
    const float d = amax / 127.0f;
    const float id = (d != 0.0f) ? 1.0f / d : 0.0f;
    dst->d = CONVERT_F32_TO_F16(d);
    for (int k = 0; k < 32; k++) {
        int qi = (int)std::round(v[k] * id);
        if (qi > 127) qi = 127; else if (qi < -127) qi = -127;
        dst->qs[k] = (std::int8_t)qi;
    }
}
#endif

static inline void q80AddToQ40Fwht(NnBlockQ40 *dst, const NnBlockQ80 *a, const NnBlockQ80 *b, float *echoErr, NnUint nBlocks) {
#if defined(__AVX2__) && defined(__F16C__)
    for (NnUint i = 0u; i < nBlocks; i++) {
        const __m256 da = _mm256_set1_ps(CONVERT_F16_TO_F32(a[i].d));
        const __m256 db = _mm256_set1_ps(CONVERT_F16_TO_F32(b[i].d));
        const __m128i aLo = _mm_loadu_si128((const __m128i *)a[i].qs);
        const __m128i aHi = _mm_loadu_si128((const __m128i *)(a[i].qs + 16));
        const __m128i bLo = _mm_loadu_si128((const __m128i *)b[i].qs);
        const __m128i bHi = _mm_loadu_si128((const __m128i *)(b[i].qs + 16));
        __m256 v0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(bLo)), db,
            _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(aLo)), da));
        __m256 v1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(bLo, 8))), db,
            _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(aLo, 8))), da));
        __m256 v2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(bHi)), db,
            _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(aHi)), da));
        __m256 v3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(bHi, 8))), db,
            _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(aHi, 8))), da));
        fwht32_avx2(v0, v1, v2, v3);
        float *errPtr = (echoErr != nullptr) ? (echoErr + (NnSize)i * 32u) : nullptr;
        if (errPtr != nullptr) {
            v0 = _mm256_add_ps(v0, _mm256_loadu_ps(errPtr + 0));
            v1 = _mm256_add_ps(v1, _mm256_loadu_ps(errPtr + 8));
            v2 = _mm256_add_ps(v2, _mm256_loadu_ps(errPtr + 16));
            v3 = _mm256_add_ps(v3, _mm256_loadu_ps(errPtr + 24));
        }
        packF32ToQ40_avx2(&dst[i], v0, v1, v2, v3, errPtr);
    }
#else
    for (NnUint i = 0u; i < nBlocks; i++) {
        const float da = CONVERT_F16_TO_F32(a[i].d);
        const float db = CONVERT_F16_TO_F32(b[i].d);
        float v[32];
        for (int k = 0; k < 32; k++) v[k] = (float)a[i].qs[k] * da + (float)b[i].qs[k] * db;
        fwht32_scalar(v);
        float *errPtr = (echoErr != nullptr) ? (echoErr + (NnSize)i * 32u) : nullptr;
        if (errPtr != nullptr) for (int k = 0; k < 32; k++) v[k] += errPtr[k];
        packF32ToQ40_scalar(&dst[i], v, errPtr);
    }
#endif
}

static inline void q40AddBlocks(NnBlockQ40 *dst, const NnBlockQ40 *a, const NnBlockQ40 *b, NnUint nBlocks) {
#if defined(__AVX2__) && defined(__F16C__)
    for (NnUint i = 0u; i < nBlocks; i++) {
        __m256 a0, a1, a2, a3, b0, b1, b2, b3;
        unpackQ40ToF32_avx2(&a[i], a0, a1, a2, a3);
        unpackQ40ToF32_avx2(&b[i], b0, b1, b2, b3);
        packF32ToQ40_avx2(&dst[i], _mm256_add_ps(a0, b0), _mm256_add_ps(a1, b1),
            _mm256_add_ps(a2, b2), _mm256_add_ps(a3, b3), nullptr);
    }
#else
    for (NnUint i = 0u; i < nBlocks; i++) {
        float va[32], vb[32];
        unpackQ40ToF32_scalar(&a[i], va);
        unpackQ40ToF32_scalar(&b[i], vb);
        for (int k = 0; k < 32; k++) va[k] += vb[k];
        packF32ToQ40_scalar(&dst[i], va, nullptr);
    }
#endif
}

static inline void q40InvFwhtToQ80(NnBlockQ80 *dst, const NnBlockQ40 *src, NnUint nBlocks) {
#if defined(__AVX2__) && defined(__F16C__)
    const __m256 inv32 = _mm256_set1_ps(1.0f / 32.0f);
    for (NnUint i = 0u; i < nBlocks; i++) {
        __m256 v0, v1, v2, v3;
        unpackQ40ToF32_avx2(&src[i], v0, v1, v2, v3);
        fwht32_avx2(v0, v1, v2, v3);
        packF32ToQ80_avx2(&dst[i], _mm256_mul_ps(v0, inv32), _mm256_mul_ps(v1, inv32),
            _mm256_mul_ps(v2, inv32), _mm256_mul_ps(v3, inv32));
    }
#else
    for (NnUint i = 0u; i < nBlocks; i++) {
        float v[32];
        unpackQ40ToF32_scalar(&src[i], v);
        fwht32_scalar(v);
        for (int k = 0; k < 32; k++) v[k] *= (1.0f / 32.0f);
        packF32ToQ80_scalar(&dst[i], v);
    }
#endif
}

static inline void q40AddNInvFwhtToQ80(NnBlockQ80 *dst, const NnBlockQ40 *const *srcs, NnUint nHosts, NnUint nBlocks) {
#if defined(__AVX2__) && defined(__F16C__)
    const __m256 inv32 = _mm256_set1_ps(1.0f / 32.0f);
    for (NnUint i = 0u; i < nBlocks; i++) {
        __m256 v0, v1, v2, v3;
        unpackQ40ToF32_avx2(&srcs[0][i], v0, v1, v2, v3);
        for (NnUint h = 1u; h < nHosts; h++) {
            __m256 h0, h1, h2, h3;
            unpackQ40ToF32_avx2(&srcs[h][i], h0, h1, h2, h3);
            v0 = _mm256_add_ps(v0, h0);
            v1 = _mm256_add_ps(v1, h1);
            v2 = _mm256_add_ps(v2, h2);
            v3 = _mm256_add_ps(v3, h3);
        }
        fwht32_avx2(v0, v1, v2, v3);
        packF32ToQ80_avx2(&dst[i], _mm256_mul_ps(v0, inv32), _mm256_mul_ps(v1, inv32),
            _mm256_mul_ps(v2, inv32), _mm256_mul_ps(v3, inv32));
    }
#else
    for (NnUint i = 0u; i < nBlocks; i++) {
        float v[32], vh[32];
        unpackQ40ToF32_scalar(&srcs[0][i], v);
        for (NnUint h = 1u; h < nHosts; h++) {
            unpackQ40ToF32_scalar(&srcs[h][i], vh);
            for (int k = 0; k < 32; k++) v[k] += vh[k];
        }
        fwht32_scalar(v);
        for (int k = 0; k < 32; k++) v[k] *= (1.0f / 32.0f);
        packF32ToQ80_scalar(&dst[i], v);
    }
#endif
}

static int getAllReduceMode(NnUint batchSize, NnUint nHosts, NnUint totalBlk) {
    if (nHosts < 4u || (nHosts & (nHosts - 1u)) != 0u || nHosts > 16u || totalBlk < nHosts)
        return 0;
    int ov = gAllReduceModeOverride.load(std::memory_order_acquire);
    if (ov >= 0) {
        NnUint mb = gButterflyMinBatchOverride.load(std::memory_order_acquire);
        return (batchSize >= mb) ? ov : 0;
    }
    static const int envMode = []() -> int {
        const char *v = std::getenv("DLLAMA_ALLREDUCE_MODE");
        if (v == nullptr || v[0] == 0 || std::strcmp(v, "auto") == 0)
            return 2; // Rabenseifner (4-step butterfly) for large prefill batches >= envMinBatch
        if (std::strcmp(v, "0") == 0 || std::strcmp(v, "all2all") == 0)
            return 0;
        if (std::strcmp(v, "1") == 0 || std::strcmp(v, "butterfly") == 0 || std::strcmp(v, "2step") == 0)
            return 1;
        if (std::strcmp(v, "2") == 0 || std::strcmp(v, "rabenseifner") == 0 || std::strcmp(v, "4step") == 0)
            return 2;
        return 0;
    }();
    static const NnUint envMinBatch = []() -> NnUint {
        const char *v = std::getenv("DLLAMA_BUTTERFLY_MIN_BATCH");
        return (v != nullptr && v[0] != 0) ? (NnUint)std::atoi(v) : 16u;
    }();
    return (envMode > 0 && batchSize >= envMinBatch) ? envMode : 0;
}

void NnNetwork::pairBarrier(NnUint nActive) {
    if (nActive <= 1u) return;
    const NnUint g = pairBarGen.load(std::memory_order_relaxed);
    if (pairBarCount.fetch_add(1u, std::memory_order_acq_rel) + 1u == nActive) {
        pairBarCount.store(0u, std::memory_order_relaxed);
        pairBarGen.store(g + 1u, std::memory_order_release);
    } else {
        while (pairBarGen.load(std::memory_order_acquire) == g)
            shmRelax();
    }
}

bool NnNetwork::canPairedReduce(const NnPipeConfig *pipeConfig, NnUint nNodes, NnUint batchSize) const {
    if (!pairedReduce || pipeConfig->size.floatType != F_Q80) return false;
    static const NnUint minBatch = [] {
        const char *v = std::getenv("DLLAMA_PAIR_REDUCE_MIN_BATCH");
        return v != nullptr ? (NnUint)std::atoi(v) : 1u;
    }();
    if (batchSize < minBatch) return false;
    const NnUint sliceElems = pipeConfig->size.x / nNodes;
    if (sliceElems % Q80_BLOCK_SIZE != 0u) return false;
    const NnSize sliceBytes = (NnSize)(sliceElems / Q80_BLOCK_SIZE) * sizeof(NnBlockQ80);
    const NnSize totalHostBytes = (NnSize)pairHostLow.size() * (NnSize)batchSize * sliceBytes;
    return totalHostBytes < (NN_SHM_RING_BYTES / 2u);
}

// 2-level NUMA-0 leader reduce:
// - High socket (NUMA 1): zero TCP! Pushes slice to low socket over SHM, waits for all host sums back over SHM.
// - Low socket (NUMA 0, NIC-local): sums both local sockets, exchanges host sum in parallel across nRemote threads
//   with only the nHosts-1 other NUMA-0 leaders (4x less NIC traffic, zero cross-QPI NIC contention), pushes back to high.
struct SyncPhaseProfile {
    unsigned long long shmInNs = 0;
    unsigned long long localAddNs = 0;
    unsigned long long xdpWireNs = 0;
    unsigned long long tcpWireNs = 0;
    unsigned long long hostRedNs = 0;
    unsigned long long shmOutNs = 0;
    unsigned long long calls = 0;
    unsigned long long xdpCalls = 0;
    unsigned long long rabenCalls = 0;
    unsigned long long a2aCalls = 0;
    unsigned long long totalMsgBytes = 0;
};
static SyncPhaseProfile gSyncProf;
static inline bool syncPhaseProfileEnabled() {
    static const bool en = []() {
        const char *v = std::getenv("DLLAMA_PROFILE_PHASES");
        return v != nullptr && v[0] != 0 && v[0] != '0';
    }();
    return en;
}
void nnResetSyncProfile() { gSyncProf = SyncPhaseProfile{}; }
void nnDumpSyncProfile(const char *tag, NnUint nForwards) {
    const double nf = nForwards > 0u ? (double)nForwards : 1.0;
    const double shmIn = gSyncProf.shmInNs / 1e6 / nf;
    const double locAdd = gSyncProf.localAddNs / 1e6 / nf;
    const double xdpW = gSyncProf.xdpWireNs / 1e6 / nf;
    const double tcpW = gSyncProf.tcpWireNs / 1e6 / nf;
    const double hRed = gSyncProf.hostRedNs / 1e6 / nf;
    const double shmOut = gSyncProf.shmOutNs / 1e6 / nf;
    const double tot = shmIn + locAdd + xdpW + tcpW + hRed + shmOut;
    printf("📡 SYNC_PROF [%s] fwds=%u calls=%.1f/fwd (xdp=%llu raben=%llu a2a=%llu) msg=%.1f KB/fwd | "
           "total=%.2f ms/fwd | shmIn=%.2f localAdd=%.2f xdpWire=%.2f tcpWire=%.2f hostRed=%.2f shmOut=%.2f\n",
        tag, nForwards, (double)gSyncProf.calls / nf,
        gSyncProf.xdpCalls, gSyncProf.rabenCalls, gSyncProf.a2aCalls,
        (double)gSyncProf.totalMsgBytes / 1024.0 / nf,
        tot, shmIn, locAdd, xdpW, tcpW, hRed, shmOut);
    fflush(stdout);
    gSyncProf = SyncPhaseProfile{};
}

void NnNetwork::syncNodeSlicesPairedReduceSub(NnUint nodeIndex, NnUint nNodes, NnByte *pipe, NnSize batchBytes, NnUint batchSize,
    NnUint blockStart, NnUint blockCount, NnUint nThreads, NnUint threadIndex) {
    const NnSize sliceBytes = batchBytes / nNodes;
    const NnSize subBytes = (NnSize)blockCount * sizeof(NnBlockQ80);
    const NnSize subOff = (NnSize)blockStart * sizeof(NnBlockQ80);
    const NnSize msgBytes = (NnSize)batchSize * subBytes;
    const NnUint nHosts = (NnUint)pairHostLow.size();
    const NnUint nRemote = (NnUint)pairRemoteSocks.size();
    NnShmLink *localShm = shmLinks[pairLocalSock];
    static const bool reduce4to1 = [] {
        const char *v = std::getenv("DLLAMA_PAIR_REDUCE_4TO1");
        return !(v != nullptr && v[0] == '0');
    }();
    const bool do4to1 = reduce4to1 && nHosts > 1u && nHosts <= 16u;

    if (pairIsHigh) {
        if (threadIndex != 0u) return;
        static thread_local std::vector<NnByte> highSendBuf, highRecvBuf;
        highSendBuf.resize(msgBytes);
        for (NnUint b = 0u; b < batchSize; b++)
            std::memcpy(&highSendBuf[(NnSize)b * subBytes],
                &pipe[(NnSize)b * batchBytes + (NnSize)nodeIndex * sliceBytes + subOff], subBytes);
        shmWrite(localShm, highSendBuf.data(), msgBytes);
        if (do4to1) {
            highRecvBuf.resize(msgBytes);
            shmRead(localShm, highRecvBuf.data(), msgBytes);
            for (NnUint b = 0u; b < batchSize; b++) {
                std::memcpy(&pipe[(NnSize)b * batchBytes + subOff], &highRecvBuf[(NnSize)b * subBytes], subBytes);
                for (NnUint sl = 1u; sl < nNodes; sl++) {
                    NnBlockQ80 *dstZ = (NnBlockQ80 *)&pipe[(NnSize)b * batchBytes + (NnSize)sl * sliceBytes + subOff];
                    for (NnUint j = 0u; j < blockCount; j++) dstZ[j].d = 0;
                }
            }
            return;
        }
        highRecvBuf.resize((NnSize)nHosts * msgBytes);
        shmRead(localShm, highRecvBuf.data(), (NnSize)nHosts * msgBytes);
        for (NnUint h = 0u; h < nHosts; h++) {
            const NnUint lowSlice = pairHostLow[h];
            const NnUint highSlice = pairHostHigh[h];
            const NnByte *srcH = &highRecvBuf[(NnSize)h * msgBytes];
            for (NnUint b = 0u; b < batchSize; b++) {
                std::memcpy(&pipe[(NnSize)b * batchBytes + (NnSize)lowSlice * sliceBytes + subOff],
                    srcH + (NnSize)b * subBytes, subBytes);
                NnBlockQ80 *dstHigh = (NnBlockQ80 *)&pipe[(NnSize)b * batchBytes + (NnSize)highSlice * sliceBytes + subOff];
                for (NnUint j = 0u; j < blockCount; j++) dstHigh[j].d = 0;
            }
        }
        return;
    }

    // Low socket (NUMA-0 NIC leader): nActive threads (up to nRemote) run Phase 1 add + Phase 2 TCP in parallel
    const NnUint nActive = std::min(nThreads, std::max(nRemote, 1u));
    if (threadIndex >= nActive) return;

    static const NnUint envSyncQ4Default = []() -> NnUint {
        const char *v = std::getenv("DLLAMA_SYNC_Q4");
        return (v != nullptr && v[0] != 0) ? (NnUint)std::atoi(v) : 0u;
    }();
    const NnUint q4Mode = do4to1 ? (gNnSyncQ4Mode > 0u ? gNnSyncQ4Mode : envSyncQ4Default) : 0u;
    const bool useQ4Wire = (q4Mode >= 1u);
    const NnUint totalBlk = batchSize * blockCount;
    const NnSize subQ4Bytes = (NnSize)blockCount * sizeof(NnBlockQ40);
    const NnSize msgQ4Bytes = (NnSize)batchSize * subQ4Bytes;
    const NnSize wireMsgBytes = useQ4Wire ? msgQ4Bytes : msgBytes;

    const bool prof = syncPhaseProfileEnabled();
    unsigned long long pT0 = 0, pT1 = 0, pT2 = 0;
    if (threadIndex == 0u) {
        if (prof) pT0 = syncNowNs();
        if (pairLowRecvBuf.size() < msgBytes)
            pairLowRecvBuf.resize(msgBytes);
        if (pairHostBuf.size() < (NnSize)nHosts * msgBytes)
            pairHostBuf.resize((NnSize)nHosts * msgBytes);
        if (useQ4Wire) {
            if (pairLowQ4Buf.size() < msgQ4Bytes)
                pairLowQ4Buf.resize(msgQ4Bytes);
            if (pairHostQ4Buf.size() < (NnSize)nHosts * msgQ4Bytes)
                pairHostQ4Buf.resize((NnSize)nHosts * msgQ4Bytes);
            if (q4Mode == 2u) {
                const NnSize needErr = (NnSize)totalBlk * 32u;
                const unsigned long long curGen = gEchoResetGen.load(std::memory_order_acquire);
                if (pairEchoErr.size() < needErr || pairEchoLastGen != curGen) {
                    if (pairEchoErr.size() < needErr) pairEchoErr.resize(needErr);
                    std::memset(pairEchoErr.data(), 0, needErr * sizeof(float));
                    pairEchoLastGen = curGen;
                }
            }
        }
        shmRead(localShm, pairLowRecvBuf.data(), msgBytes);
        if (prof) {
            pT1 = syncNowNs();
            gSyncProf.shmInNs += (pT1 - pT0);
            gSyncProf.calls++;
            gSyncProf.totalMsgBytes += wireMsgBytes;
        }
        if (nActive > 1u)
            pairShmReady.store(1u, std::memory_order_release);
    } else {
        while (pairShmReady.load(std::memory_order_acquire) == 0u)
            shmRelax();
    }

    // Parallel Phase 1: sum local low + high slices across nActive threads
    NnByte *myHostDst = &pairHostBuf[(NnSize)pairMyHostIdx * msgBytes];
    NnByte *myHostQ4Dst = useQ4Wire ? &pairHostQ4Buf[(NnSize)pairMyHostIdx * msgQ4Bytes] : nullptr;
    const NnUint kSlice = totalBlk / nActive;
    const NnUint kRest = totalBlk % nActive;
    const NnUint kStart = threadIndex * kSlice + (threadIndex < kRest ? threadIndex : kRest);
    const NnUint kEnd = kStart + kSlice + (threadIndex < kRest ? 1u : 0u);
    for (NnUint k = kStart; k < kEnd; ) {
        const NnUint b = k / blockCount;
        const NnUint j = k % blockCount;
        const NnUint run = std::min(blockCount - j, kEnd - k);
        const NnBlockQ80 *srcA = (const NnBlockQ80 *)&pipe[(NnSize)b * batchBytes + (NnSize)nodeIndex * sliceBytes + subOff];
        const NnBlockQ80 *srcB = (const NnBlockQ80 *)&pairLowRecvBuf[(NnSize)b * subBytes];
        if (useQ4Wire) {
            NnBlockQ40 *dst4 = (NnBlockQ40 *)&myHostQ4Dst[(NnSize)b * subQ4Bytes];
            float *errBase = (q4Mode == 2u) ? (pairEchoErr.data() + ((NnSize)b * blockCount + j) * 32u) : nullptr;
            q80AddToQ40Fwht(dst4 + j, srcA + j, srcB + j, errBase, run);
        } else {
            NnBlockQ80 *dst = (NnBlockQ80 *)&myHostDst[(NnSize)b * subBytes];
            q80AddBlocks(dst + j, srcA + j, srcB + j, run);
        }
        k += run;
    }

    if (nActive > 1u) {
        if (threadIndex != 0u) {
            pairAddDone.fetch_add(1u, std::memory_order_release);
            while (pairPhase1Ready.load(std::memory_order_acquire) == 0u)
                shmRelax();
        } else {
            while (pairAddDone.load(std::memory_order_acquire) < nActive - 1u)
                shmRelax();
            pairShmReady.store(0u, std::memory_order_relaxed);
            pairAddDone.store(0u, std::memory_order_relaxed);
            pairPhase1Ready.store(1u, std::memory_order_release);
        }
    }
    if (prof && threadIndex == 0u) {
        pT2 = syncNowNs();
        gSyncProf.localAddNs += (pT2 - pT1);
    }

#if defined(__linux__)
    // AF_XDP XDP_ZEROCOPY fast path (opt-in via DLLAMA_XDP_IFACE)
    const int xdpOv = gXdpOverride.load(std::memory_order_acquire);
    static const NnUint xdpMaxBatch = []() -> NnUint {
        const char *v = std::getenv("DLLAMA_XDP_MAX_BATCH");
        return (v != nullptr && v[0] != 0) ? (NnUint)std::atoi(v) : 8u;
    }();
    const bool xdpBatchOk = (xdpOv == 1) || (xdpMaxBatch == 0u) || (batchSize <= xdpMaxBatch);
    const bool useXdp = do4to1 && xdpActive && xdpTransport != nullptr && (xdpOv != 0) && xdpBatchOk && xdpTransport->canHandle(wireMsgBytes);
    if (useXdp) {
        const bool stats = syncStatsEnabled();
        if (threadIndex == 0u) {
            const unsigned long long t0 = (stats || prof) ? syncNowNs() : 0u;
            xdpTransport->exchangeAll2All(useQ4Wire ? myHostQ4Dst : myHostDst, (uint32_t)wireMsgBytes, xdpHostPtrs, 0);
            const unsigned long long t1x = (stats || prof) ? syncNowNs() : 0u;
            const unsigned long long dt = t1x - t0;
            if (prof) { gSyncProf.xdpWireNs += dt; gSyncProf.xdpCalls++; pT1 = t1x; }
            for (NnUint r = 0u; r < nRemote; r++) {
                const NnUint sock = pairRemoteSocks[r];
                sentBytes[sock] += wireMsgBytes;
                recvBytes[sock] += wireMsgBytes;
                if (stats) {
                    gSyncWaitNs[sock] += dt;
                    gSyncCount[sock] += 1u;
                }
            }
        }
        pairBarrier(nActive);
        if (threadIndex == 0u)
            pairPhase1Ready.store(0u, std::memory_order_relaxed);
        if (kEnd > kStart) {
            if (useQ4Wire) {
                const NnBlockQ40 *subPtrs4[16];
                for (NnUint h = 0u; h < nHosts; h++)
                    subPtrs4[h] = (const NnBlockQ40 *)xdpHostPtrs[h] + kStart;
                q40AddNInvFwhtToQ80((NnBlockQ80 *)pairLowRecvBuf.data() + kStart, subPtrs4, nHosts, kEnd - kStart);
            } else {
                const NnBlockQ80 *subPtrs[16];
                for (NnUint h = 0u; h < nHosts; h++)
                    subPtrs[h] = (const NnBlockQ80 *)xdpHostPtrs[h] + kStart;
                q80AddNBlocks((NnBlockQ80 *)pairLowRecvBuf.data() + kStart, subPtrs, nHosts, kEnd - kStart);
            }
        }
        pairBarrier(nActive);
        if (threadIndex != 0u) return;
        if (prof) { pT2 = syncNowNs(); gSyncProf.hostRedNs += (pT2 - pT1); }
        shmWrite(localShm, pairLowRecvBuf.data(), msgBytes);
        for (NnUint b = 0u; b < batchSize; b++) {
            std::memcpy(&pipe[(NnSize)b * batchBytes + subOff], &pairLowRecvBuf[(NnSize)b * subBytes], subBytes);
            for (NnUint sl = 1u; sl < nNodes; sl++) {
                NnBlockQ80 *dstZ = (NnBlockQ80 *)&pipe[(NnSize)b * batchBytes + (NnSize)sl * sliceBytes + subOff];
                for (NnUint j = 0u; j < blockCount; j++) dstZ[j].d = 0;
            }
        }
        if (prof) gSyncProf.shmOutNs += (syncNowNs() - pT2);
        return;
    }
#endif

    // Select AllReduce topology:
    //   0 = 1-step all-to-all (best for small latency-bound batches)
    //   1 = 2-step butterfly / recursive doubling (2*M wire, 2 RTT, zero in-cast)
    //   2 = 4-step butterfly / Rabenseifner reduce-scatter + allgather (1.5*M wire, 4 RTT)
    const int arMode = getAllReduceMode(batchSize, nHosts, totalBlk);
    const bool stats = syncStatsEnabled();
    if (do4to1 && (arMode == 1 || arMode == 2)) {
        NnByte *workBuf = useQ4Wire ? myHostQ4Dst : myHostDst;
        NnByte *peerBuf = useQ4Wire ? pairLowQ4Buf.data() : pairLowRecvBuf.data();
        const NnSize blkBytes = useQ4Wire ? sizeof(NnBlockQ40) : sizeof(NnBlockQ80);
        NnUint logP = 0u;
        while ((1u << logP) < nHosts) logP++;

        if (prof && threadIndex == 0u) gSyncProf.rabenCalls++;
        unsigned long long bfWireNs = 0;
        const unsigned long long bfStartNs = (prof && threadIndex == 0u) ? syncNowNs() : 0u;
        auto exchangeFullDuplex = [&](NnUint sock, const NnByte *sPtr, NnSize sLen, NnByte *rPtr, NnSize rLen) {
            // Single-thread interleaved non-blocking send+recv avoids kernel lock_sock(sk) contention
            // while keeping the TCP link 100% full-duplex (send fills kernel sk_wmem, NIC transmits during recv).
            if (threadIndex != 0u) return;
            const unsigned long long t0 = (stats || prof) ? syncNowNs() : 0u;
            const int fd = sockets[sock];
            sentBytes[sock] += sLen;
            recvBytes[sock] += rLen;
            NnSize sRem = sLen, rRem = rLen;
            const char *sp = (const char *)sPtr;
            char *rp = (char *)rPtr;
            while (sRem > 0u) {
                ssize_t s = send(fd, sp, sRem, 0);
                if (s > 0) {
                    sp += s;
                    sRem -= (NnSize)s;
                } else if (s < 0 && isEagainError()) {
                    if (rRem > 0u) {
                        ssize_t r = recv(fd, rp, rRem, 0);
                        if (r > 0) { rp += r; rRem -= (NnSize)r; }
                        else if (r == 0) throw NnTransferSocketException(0, "Socket closed");
                        else if (!isEagainError()) throw NnTransferSocketException(SOCKET_LAST_ERRCODE, SOCKET_LAST_ERROR);
                    }
                } else if (s == 0) {
                    throw NnTransferSocketException(0, "Socket closed");
                } else {
                    throw NnTransferSocketException(SOCKET_LAST_ERRCODE, SOCKET_LAST_ERROR);
                }
            }
            const unsigned long long t1 = stats ? syncNowNs() : 0u;
            while (rRem > 0u) {
                ssize_t r = recv(fd, rp, rRem, 0);
                if (r > 0) {
                    rp += r;
                    rRem -= (NnSize)r;
                } else if (r < 0 && isEagainError()) {
                    continue;
                } else if (r == 0) {
                    throw NnTransferSocketException(0, "Socket closed");
                } else {
                    throw NnTransferSocketException(SOCKET_LAST_ERRCODE, SOCKET_LAST_ERROR);
                }
            }
            if (stats || prof) {
                const unsigned long long tDone = syncNowNs();
                if (prof) bfWireNs += (tDone - t0);
                if (stats) {
                    gSyncWaitNs[sock] += tDone - t0;
                    gSyncSendNs[sock] += t1 - t0;
                    gSyncCount[sock] += 1u;
                }
            }
        };

        if (arMode == 1) {
            // 2-step Butterfly (Recursive Doubling): log2(P) steps, 2*M bytes per NIC
            for (NnUint s = 0u; s < logP; s++) {
                const NnUint peer = pairMyHostIdx ^ (1u << s);
                const NnUint sock = pairHostSock[peer];
                exchangeFullDuplex(sock, workBuf, wireMsgBytes, peerBuf, wireMsgBytes);
                pairBarrier(nActive);
                if (s == 0u && threadIndex == 0u)
                    pairPhase1Ready.store(0u, std::memory_order_relaxed);
                if (kEnd > kStart) {
                    if (useQ4Wire) {
                        q40AddBlocks((NnBlockQ40 *)workBuf + kStart, (const NnBlockQ40 *)workBuf + kStart,
                            (const NnBlockQ40 *)peerBuf + kStart, kEnd - kStart);
                    } else {
                        q80AddBlocks((NnBlockQ80 *)workBuf + kStart, (const NnBlockQ80 *)workBuf + kStart,
                            (const NnBlockQ80 *)peerBuf + kStart, kEnd - kStart);
                    }
                }
                pairBarrier(nActive);
            }
        } else {
            // 4-step Butterfly (Rabenseifner Reduce-Scatter + AllGather): 1.5*M bytes per NIC
            NnUint chunkOff[17];
            for (NnUint i = 0u; i <= nHosts; i++)
                chunkOff[i] = (totalBlk * i) / nHosts;

            NnUint segS = 0u, segE = nHosts;
            for (NnUint mask = nHosts >> 1; mask >= 1u; mask >>= 1) {
                const NnUint mid = (segS + segE) >> 1;
                const NnUint peer = pairMyHostIdx ^ mask;
                const NnUint sock = pairHostSock[peer];
                const bool keepLow = (pairMyHostIdx & mask) == 0u;
                const NnUint keepS = keepLow ? segS : mid;
                const NnUint keepE = keepLow ? mid : segE;
                const NnUint sendS = keepLow ? mid : segS;
                const NnUint sendE = keepLow ? segE : mid;
                const NnUint keepOff = chunkOff[keepS], keepCnt = chunkOff[keepE] - keepOff;
                const NnUint sendOff = chunkOff[sendS], sendCnt = chunkOff[sendE] - sendOff;

                exchangeFullDuplex(sock, workBuf + (NnSize)sendOff * blkBytes, (NnSize)sendCnt * blkBytes,
                    peerBuf, (NnSize)keepCnt * blkBytes);
                pairBarrier(nActive);
                if (mask == (nHosts >> 1) && threadIndex == 0u)
                    pairPhase1Ready.store(0u, std::memory_order_relaxed);

                const NnUint rSlice = keepCnt / nActive;
                const NnUint rRest = keepCnt % nActive;
                const NnUint rStart = threadIndex * rSlice + (threadIndex < rRest ? threadIndex : rRest);
                const NnUint rCnt = rSlice + (threadIndex < rRest ? 1u : 0u);
                if (rCnt > 0u) {
                    if (useQ4Wire) {
                        q40AddBlocks((NnBlockQ40 *)workBuf + keepOff + rStart,
                            (const NnBlockQ40 *)workBuf + keepOff + rStart,
                            (const NnBlockQ40 *)peerBuf + rStart, rCnt);
                    } else {
                        q80AddBlocks((NnBlockQ80 *)workBuf + keepOff + rStart,
                            (const NnBlockQ80 *)workBuf + keepOff + rStart,
                            (const NnBlockQ80 *)peerBuf + rStart, rCnt);
                    }
                }
                pairBarrier(nActive);
                segS = keepS;
                segE = keepE;
            }

            for (NnUint mask = 1u; mask < nHosts; mask <<= 1) {
                const NnUint peer = pairMyHostIdx ^ mask;
                const NnUint sock = pairHostSock[peer];
                const NnUint myS = pairMyHostIdx & ~(mask - 1u);
                const NnUint myE = myS + mask;
                const NnUint prS = peer & ~(mask - 1u);
                const NnUint prE = prS + mask;
                const NnUint myOff = chunkOff[myS], myCnt = chunkOff[myE] - myOff;
                const NnUint prOff = chunkOff[prS], prCnt = chunkOff[prE] - prOff;

                exchangeFullDuplex(sock, workBuf + (NnSize)myOff * blkBytes, (NnSize)myCnt * blkBytes,
                    workBuf + (NnSize)prOff * blkBytes, (NnSize)prCnt * blkBytes);
                pairBarrier(nActive);
            }
        }

        NnByte *finalQ8Buf = workBuf;
        if (useQ4Wire) {
            if (kEnd > kStart)
                q40InvFwhtToQ80((NnBlockQ80 *)pairLowRecvBuf.data() + kStart, (const NnBlockQ40 *)workBuf + kStart, kEnd - kStart);
            pairBarrier(nActive);
            finalQ8Buf = pairLowRecvBuf.data();
        }
        if (threadIndex != 0u) return;
        if (prof) {
            pT2 = syncNowNs();
            const unsigned long long bfTot = pT2 - bfStartNs;
            gSyncProf.tcpWireNs += bfWireNs;
            gSyncProf.hostRedNs += (bfTot > bfWireNs ? bfTot - bfWireNs : 0u);
        }
        shmWrite(localShm, finalQ8Buf, msgBytes);
        for (NnUint b = 0u; b < batchSize; b++) {
            std::memcpy(&pipe[(NnSize)b * batchBytes + subOff], &finalQ8Buf[(NnSize)b * subBytes], subBytes);
            for (NnUint sl = 1u; sl < nNodes; sl++) {
                NnBlockQ80 *dstZ = (NnBlockQ80 *)&pipe[(NnSize)b * batchBytes + (NnSize)sl * sliceBytes + subOff];
                for (NnUint j = 0u; j < blockCount; j++) dstZ[j].d = 0;
            }
        }
        if (prof) gSyncProf.shmOutNs += (syncNowNs() - pT2);
        return;
    }

    // Phase 2: parallel TCP exchange across nActive NUMA-0 threads (1 socket per thread on 4 hosts!)
    if (prof && threadIndex == 0u) { gSyncProf.a2aCalls++; pT1 = syncNowNs(); }
    const NnByte *myHostSrc = useQ4Wire ? myHostQ4Dst : &pairHostBuf[(NnSize)pairMyHostIdx * msgBytes];
    for (NnUint r = threadIndex; r < nRemote; r += nActive) {
        const NnUint sock = pairRemoteSocks[r];
        const unsigned long long t0 = stats ? syncNowNs() : 0u;
        NnSocketIo sio{sock, myHostSrc, wireMsgBytes};
        writeMany(1u, &sio);
        const unsigned long long t1 = stats ? syncNowNs() : 0u;
        NnByte *rDst = useQ4Wire
            ? &pairHostQ4Buf[(NnSize)pairRemoteHostIdx[r] * msgQ4Bytes]
            : &pairHostBuf[(NnSize)pairRemoteHostIdx[r] * msgBytes];
        NnSocketIo rio{sock, rDst, wireMsgBytes};
        readMany(1u, &rio);
        if (stats) {
            gSyncWaitNs[sock] += syncNowNs() - t0;
            gSyncSendNs[sock] += t1 - t0;
            gSyncCount[sock] += 1u;
        }
    }

    if (do4to1) {
        if (nActive > 1u) {
            if (threadIndex != 0u) {
                pairPhase2Done.fetch_add(1u, std::memory_order_release);
                while (pairPhase3Ready.load(std::memory_order_acquire) == 0u)
                    shmRelax();
            } else {
                while (pairPhase2Done.load(std::memory_order_acquire) < nActive - 1u)
                    shmRelax();
                pairPhase1Ready.store(0u, std::memory_order_relaxed);
                pairPhase2Done.store(0u, std::memory_order_relaxed);
                pairPhase3Ready.store(1u, std::memory_order_release);
            }
        }
        if (prof && threadIndex == 0u) { pT2 = syncNowNs(); gSyncProf.tcpWireNs += (pT2 - pT1); pT1 = pT2; }
        for (NnUint k = kStart; k < kEnd; ) {
            const NnUint b = k / blockCount;
            const NnUint j = k % blockCount;
            const NnUint run = std::min(blockCount - j, kEnd - k);
            NnBlockQ80 *dst = (NnBlockQ80 *)&pairLowRecvBuf[(NnSize)b * subBytes] + j;
            if (useQ4Wire) {
                const NnBlockQ40 *hostPtrs4[16];
                for (NnUint h = 0u; h < nHosts; h++)
                    hostPtrs4[h] = (const NnBlockQ40 *)&pairHostQ4Buf[(NnSize)h * msgQ4Bytes + (NnSize)b * subQ4Bytes] + j;
                q40AddNInvFwhtToQ80(dst, hostPtrs4, nHosts, run);
            } else {
                const NnBlockQ80 *hostPtrs[16];
                for (NnUint h = 0u; h < nHosts; h++)
                    hostPtrs[h] = (const NnBlockQ80 *)&pairHostBuf[(NnSize)h * msgBytes + (NnSize)b * subBytes] + j;
                q80AddNBlocks(dst, hostPtrs, nHosts, run);
            }
            k += run;
        }
        if (nActive > 1u) {
            if (threadIndex != 0u) {
                pairAddDone.fetch_add(1u, std::memory_order_release);
                return;
            }
            while (pairAddDone.load(std::memory_order_acquire) < nActive - 1u)
                shmRelax();
            pairPhase3Ready.store(0u, std::memory_order_relaxed);
            pairAddDone.store(0u, std::memory_order_relaxed);
        }
        if (prof) { pT2 = syncNowNs(); gSyncProf.hostRedNs += (pT2 - pT1); }
        shmWrite(localShm, pairLowRecvBuf.data(), msgBytes);
        for (NnUint b = 0u; b < batchSize; b++) {
            std::memcpy(&pipe[(NnSize)b * batchBytes + subOff], &pairLowRecvBuf[(NnSize)b * subBytes], subBytes);
            for (NnUint sl = 1u; sl < nNodes; sl++) {
                NnBlockQ80 *dstZ = (NnBlockQ80 *)&pipe[(NnSize)b * batchBytes + (NnSize)sl * sliceBytes + subOff];
                for (NnUint j = 0u; j < blockCount; j++) dstZ[j].d = 0;
            }
        }
        if (prof) gSyncProf.shmOutNs += (syncNowNs() - pT2);
        return;
    }

    if (threadIndex != 0u) {
        pairPhase2Done.fetch_add(1u, std::memory_order_release);
        return;
    }

    while (pairPhase2Done.load(std::memory_order_acquire) < nActive - 1u)
        shmRelax();
    pairPhase1Ready.store(0u, std::memory_order_relaxed);
    pairPhase2Done.store(0u, std::memory_order_relaxed);

    // Phase 3 (exact 4-slice fallback): one-way SHM push to high socket + unpack into pipe
    shmWrite(localShm, pairHostBuf.data(), (NnSize)nHosts * msgBytes);
    for (NnUint h = 0u; h < nHosts; h++) {
        const NnUint lowSlice = pairHostLow[h];
        const NnUint highSlice = pairHostHigh[h];
        const NnByte *srcH = &pairHostBuf[(NnSize)h * msgBytes];
        for (NnUint b = 0u; b < batchSize; b++) {
            std::memcpy(&pipe[(NnSize)b * batchBytes + (NnSize)lowSlice * sliceBytes + subOff],
                srcH + (NnSize)b * subBytes, subBytes);
            NnBlockQ80 *dstHigh = (NnBlockQ80 *)&pipe[(NnSize)b * batchBytes + (NnSize)highSlice * sliceBytes + subOff];
            for (NnUint j = 0u; j < blockCount; j++) dstHigh[j].d = 0;
        }
    }
}

void NnNetwork::syncNodeSlicesPairedReduce(NnUint nodeIndex, NnUint nNodes, NnByte *pipe, NnSize batchBytes, NnUint batchSize,
    NnUint nThreads, NnUint threadIndex) {
    const NnSize sliceBytes = batchBytes / nNodes;
    const NnUint nb = (NnUint)(sliceBytes / sizeof(NnBlockQ80));
    syncNodeSlicesPairedReduceSub(nodeIndex, nNodes, pipe, batchBytes, batchSize, 0u, nb, nThreads, threadIndex);
}

void NnNetwork::ensureAsyncCommPool() {
    if (asyncCommInited) return;
    asyncCommNThreads = pairIsHigh ? 1u : std::max<NnUint>(1u, std::min<NnUint>(3u, (NnUint)pairRemoteSocks.size()));
    asyncCommThreads.reserve(asyncCommNThreads);
    for (NnUint tid = 0u; tid < asyncCommNThreads; tid++)
        asyncCommThreads.emplace_back(&NnNetwork::asyncCommWorker, this, tid);
    asyncCommInited = true;
}

void NnNetwork::asyncCommWorker(NnUint tid) {
    NnUint myGen = 0u;
    for (;;) {
        const NnUint nextGen = myGen + 1u;
        NnUint spins = 0u;
        while (asyncStartGen.load(std::memory_order_acquire) < nextGen && !asyncCommShutdown) {
            if (++spins < 65536u) {
                shmRelax();
            } else {
                std::unique_lock<std::mutex> lk(asyncMutex);
                asyncSleeping.fetch_add(1u, std::memory_order_seq_cst);
                asyncCv.wait(lk, [&]() {
                    return asyncStartGen.load(std::memory_order_seq_cst) >= nextGen || asyncCommShutdown;
                });
                asyncSleeping.fetch_sub(1u, std::memory_order_seq_cst);
                spins = 0u;
            }
        }
        if (asyncCommShutdown) break;
        myGen = nextGen;
        syncNodeSlicesPairedReduceSub(asyncJob.nodeIndex, asyncJob.nNodes, asyncJob.pipe,
            asyncJob.batchBytes, asyncJob.batchSize, asyncJob.blockStart, asyncJob.blockCount,
            asyncCommNThreads, tid);
        if (asyncDoneCount.fetch_add(1u, std::memory_order_acq_rel) + 1u == asyncCommNThreads) {
            asyncDoneCount.store(0u, std::memory_order_relaxed);
            asyncDoneGen.store(myGen, std::memory_order_release);
        }
    }
}

void NnNetwork::startAsyncPairedReduceSub(NnUint nodeIndex, NnUint nNodes, NnByte *pipe, NnSize batchBytes, NnUint batchSize,
    NnUint blockStart, NnUint blockCount) {
    if (!asyncCommInited) ensureAsyncCommPool();
    asyncJob = AsyncPairJob{ nodeIndex, nNodes, pipe, batchBytes, batchSize, blockStart, blockCount };
    const NnUint g = asyncStartGen.load(std::memory_order_relaxed) + 1u;
    asyncStartGen.store(g, std::memory_order_seq_cst);
    if (asyncSleeping.load(std::memory_order_seq_cst) > 0u) {
        std::lock_guard<std::mutex> lk(asyncMutex);
        asyncCv.notify_all();
    }
}

void NnNetwork::waitAsyncPairedReduceSub() {
    const NnUint target = asyncStartGen.load(std::memory_order_relaxed);
    while (asyncDoneGen.load(std::memory_order_acquire) < target)
        shmRelax();
}

static void syncNodeSlicesBatched(NnNetwork *network, NnUint nodeIndex, NnUint nNodes, NnByte *pipe, NnSize batchBytes,
    NnUint batchSize, NnUint nThreads, NnUint threadIndex) {
    const NnUint nSockets = network->nSockets;
    const NnUint nSocketsPerThread = nSockets / nThreads + (nSockets % nThreads > threadIndex ? 1 : 0);
    if (nSocketsPerThread == 0) return;
    const NnSize sliceBytes = batchBytes / nNodes;
    const NnSize msgBytes = sliceBytes * batchSize;
    static thread_local std::vector<NnByte> sendBuf, recvBuf;
    sendBuf.resize(msgBytes);
    recvBuf.resize(msgBytes * nSocketsPerThread);
    for (NnUint b = 0; b < batchSize; b++)
        std::memcpy(&sendBuf[b * sliceBytes], &pipe[b * batchBytes + sliceBytes * nodeIndex], sliceBytes);
    NnSocketIo iosStack[16];
    std::vector<NnSocketIo> iosHeap;
    NnSocketIo *ios = iosStack;
    if (nSocketsPerThread > 16u) { iosHeap.resize(nSocketsPerThread); ios = iosHeap.data(); }
    // Chunked interleaved send/recv (<= 64 KB per step) prevents TCP full-buffer deadlock at any MTU
    const NnSize chunk = 65536u;
    for (NnSize off = 0u; off < msgBytes; off += chunk) {
        const NnSize len = std::min(chunk, msgBytes - off);
        for (NnUint i = 0; i < nSocketsPerThread; i++) {
            ios[i].socketIndex = threadIndex + i * nThreads;
            ios[i].data = sendBuf.data() + off;
            ios[i].size = len;
        }
        network->writeMany(nSocketsPerThread, &ios[0]);
        for (NnUint i = 0; i < nSocketsPerThread; i++) {
            ios[i].socketIndex = threadIndex + i * nThreads;
            ios[i].data = &recvBuf[i * msgBytes + off];
            ios[i].size = len;
        }
        network->readMany(nSocketsPerThread, &ios[0]);
    }
    for (NnUint i = 0; i < nSocketsPerThread; i++) {
        const NnUint socketIndex = threadIndex + i * nThreads;
        const NnUint sliceIndex = socketIndex >= nodeIndex ? socketIndex + 1 : socketIndex;
        for (NnUint b = 0; b < batchSize; b++)
            std::memcpy(&pipe[b * batchBytes + sliceBytes * sliceIndex], &recvBuf[i * msgBytes + b * sliceBytes], sliceBytes);
    }
}

static void boardWaitPublished(NnNetwork *network, NnUint nNodes, NnUint me, std::uint64_t round) {
    NnShmBoard *board = network->board;
    unsigned long spins = 0;
    for (NnUint j = 0; j < nNodes; j++) {
        if (j == me) continue;
        const std::atomic<std::uint64_t> &counter = board->nodes[j].published;
        while (counter.load(std::memory_order_acquire) < round) {
            shmRelax();
            if ((++spins & 0xFFFFFu) == 0u) network->checkShmPeers();
        }
    }
}

// One sync step on the board; false if this step does not fit (every node decides the same from the same sizes).
static bool syncOnBoard(NnNetwork *network, NnNetExecution *execution, NnNetConfig *netConfig, NnNodeConfig *nodeConfig, NnSegmentConfig *segmentConfig) {
    const NnUint nNodes = netConfig->nNodes;
    const NnUint me = nodeConfig->nodeIndex;
    const NnUint batchSize = execution->batchSize;
    NnSize total = 0;
    for (NnUint i = 0; i < segmentConfig->nSyncs; i++) {
        NnPipeConfig *pipeConfig = &netConfig->pipes[segmentConfig->syncs[i].pipeIndex];
        total += getBytes(pipeConfig->size.floatType, pipeConfig->size.x) * batchSize;
    }
    if (total > NN_SHM_BOARD_BYTES)
        return false;
    NnShmBoard *board = network->board;
    const std::uint64_t round = ++network->boardRound;
    const bool compactLogits = logitsArgmaxEnabled();
    const NnUint topKLogits = compactLogits ? 0u : logitsTopKCount();

    // 2-slot lock-step board: entering round r requires every node to have published r-1 (which happens only
    // after reading slot (r-2)&1 == r&1), so slot r&1 is guaranteed free without a consumed barrier.
    NnByte *slotData = board->data[round & (NN_SHM_BOARD_SLOTS - 1u)];
    NnSize offset = 0;
    for (NnUint i = 0; i < segmentConfig->nSyncs; i++) {
        NnSyncConfig *syncConfig = &segmentConfig->syncs[i];
        NnPipeConfig *pipeConfig = &netConfig->pipes[syncConfig->pipeIndex];
        NnByte *pipe = execution->pipes[syncConfig->pipeIndex];
        const NnSize rowBytes = getBytes(pipeConfig->size.floatType, pipeConfig->size.x);
        const NnSize sliceBytes = rowBytes / nNodes;
        NnByte *shared = &slotData[offset];
        offset += rowBytes * batchSize;
        if (syncConfig->syncType == SYNC_WITH_ROOT) {
            if (me == 0u) std::memcpy(shared, pipe, rowBytes * batchSize);
        } else if (syncConfig->syncType == SYNC_FROM_NODE) {
            if (me == syncConfig->ownerNode) {
                const NnUint np = (syncConfig->nParts == 0u) ? 1u : syncConfig->nParts;
                const NnSize pb = rowBytes / np;
                const NnSize po = (NnSize)syncConfig->partIndex * pb;
                for (NnUint b = 0u; b < batchSize; b++)
                    std::memcpy(&shared[b * rowBytes + po], &pipe[b * rowBytes + po], pb);
            }
        } else if (syncConfig->syncType == SYNC_NODE_SLICES || syncConfig->syncType == SYNC_NODE_SLICES_REDUCE) {
            for (NnUint b = 0; b < batchSize; b++)
                std::memcpy(&shared[b * rowBytes + me * sliceBytes], &pipe[b * rowBytes + me * sliceBytes], sliceBytes);
        } else if (syncConfig->syncType == SYNC_NODE_SLICES_EXCEPT_ROOT) {
            if (me == 0u) continue;
            for (NnUint b = 0; b < batchSize; b++) {
                NnByte *mine = &pipe[b * rowBytes + me * sliceBytes];
                NnSize sendBytes = sliceBytes;
                if (compactLogits) {
                    packSliceArgmax((float *)mine, sliceBytes / sizeof(float), me);
                    sendBytes = 3u * sizeof(float);
                } else if (topKLogits > 0u) {
                    packSliceTopK((float *)mine, sliceBytes / sizeof(float), me, topKLogits);
                    sendBytes = 2u * topKLogits * sizeof(float);
                }
                std::memcpy(&shared[b * rowBytes + me * sliceBytes], mine, sendBytes);
            }
        } else {
            throw std::invalid_argument("Unknown sync type");
        }
    }
    board->nodes[me].published.store(round, std::memory_order_release);

    boardWaitPublished(network, nNodes, me, round);
    offset = 0;
    for (NnUint i = 0; i < segmentConfig->nSyncs; i++) {
        NnSyncConfig *syncConfig = &segmentConfig->syncs[i];
        NnPipeConfig *pipeConfig = &netConfig->pipes[syncConfig->pipeIndex];
        NnByte *pipe = execution->pipes[syncConfig->pipeIndex];
        const NnSize rowBytes = getBytes(pipeConfig->size.floatType, pipeConfig->size.x);
        const NnSize sliceBytes = rowBytes / nNodes;
        const NnByte *shared = &slotData[offset];
        offset += rowBytes * batchSize;
        if (syncConfig->syncType == SYNC_WITH_ROOT) {
            if (me != 0u) std::memcpy(pipe, shared, rowBytes * batchSize);
        } else if (syncConfig->syncType == SYNC_FROM_NODE) {
            if (me != syncConfig->ownerNode) {
                const NnUint np = (syncConfig->nParts == 0u) ? 1u : syncConfig->nParts;
                const NnSize pb = rowBytes / np;
                const NnSize po = (NnSize)syncConfig->partIndex * pb;
                for (NnUint b = 0u; b < batchSize; b++)
                    std::memcpy(&pipe[b * rowBytes + po], &shared[b * rowBytes + po], pb);
            }
        } else if (syncConfig->syncType == SYNC_NODE_SLICES || syncConfig->syncType == SYNC_NODE_SLICES_REDUCE) {
            const NnSize before = me * sliceBytes, after = (me + 1u) * sliceBytes;
            for (NnUint b = 0; b < batchSize; b++) {
                std::memcpy(&pipe[b * rowBytes], &shared[b * rowBytes], before);
                std::memcpy(&pipe[b * rowBytes + after], &shared[b * rowBytes + after], rowBytes - after);
            }
        } else if (me == 0u) {
            const NnSize recvBytes = compactLogits ? (3u * sizeof(float))
                : (topKLogits > 0u ? (2u * topKLogits * sizeof(float)) : sliceBytes);
            for (NnUint b = 0; b < batchSize; b++)
                for (NnUint j = 1; j < nNodes; j++)
                    std::memcpy(&pipe[b * rowBytes + j * sliceBytes], &shared[b * rowBytes + j * sliceBytes], recvBytes);
        }
    }
    return true;
}

NnNetworkNodeSynchronizer::NnNetworkNodeSynchronizer(NnNetwork *network, NnNetExecution *execution, NnNetConfig *netConfig, NnNodeConfig *nodeConfig) {
    this->network = network;
    this->execution = execution;
    this->netConfig = netConfig;
    this->nodeConfig = nodeConfig;
}

bool NnNetworkNodeSynchronizer::isSingleThreadSync() {
    return network->boardReady();
}

bool NnNetworkNodeSynchronizer::canSplitPairedReduce(NnUint segmentIndex, NnUint batchSize, NnUint &outTotalBlocks, NnUint &outHalf0Blocks) {
    static const bool enabled = [] {
        const char *v = std::getenv("DLLAMA_SPLIT_OVERLAP");
        return v != nullptr && v[0] == '1';
    }();
    if (!enabled) return false;
    NnSegmentConfig *segmentConfig = &nodeConfig->segments[segmentIndex];
    if (segmentConfig->nSyncs != 1u) return false;
    NnSyncConfig *syncConfig = &segmentConfig->syncs[0];
    if (syncConfig->syncType != SYNC_NODE_SLICES_REDUCE) return false;
    NnPipeConfig *pipeConfig = &netConfig->pipes[syncConfig->pipeIndex];
    if (!network->canPairedReduce(pipeConfig, netConfig->nNodes, batchSize)) return false;
    const NnUint sliceElems = pipeConfig->size.x / netConfig->nNodes;
    if (sliceElems % Q80_BLOCK_SIZE != 0u) return false;
    const NnUint nb = sliceElems / Q80_BLOCK_SIZE;
    if (nb < 64u) return false;
    static const NnUint ratioPct = [] {
        const char *v = std::getenv("DLLAMA_SPLIT_RATIO");
        int r = v != nullptr ? std::atoi(v) : 60;
        if (r < 25) r = 25;
        if (r > 75) r = 75;
        return (NnUint)r;
    }();
    NnUint half0 = ((nb * ratioPct / 100u) + 16u) & ~31u;
    if (half0 < 32u) half0 = 32u;
    if (half0 >= nb) half0 = nb - 32u;
    if (half0 == 0u || half0 >= nb) return false;
    outTotalBlocks = nb;
    outHalf0Blocks = half0;
    return true;
}

void NnNetworkNodeSynchronizer::startAsyncPairedReduceSub(NnUint segmentIndex, NnUint blockStart, NnUint blockCount) {
    NnSegmentConfig *segmentConfig = &nodeConfig->segments[segmentIndex];
    NnSyncConfig *syncConfig = &segmentConfig->syncs[0];
    NnByte *pipe = execution->pipes[syncConfig->pipeIndex];
    NnPipeConfig *pipeConfig = &netConfig->pipes[syncConfig->pipeIndex];
    const NnSize batchBytes = getBytes(pipeConfig->size.floatType, pipeConfig->size.x);
    network->startAsyncPairedReduceSub(nodeConfig->nodeIndex, netConfig->nNodes, pipe, batchBytes, execution->batchSize, blockStart, blockCount);
}

void NnNetworkNodeSynchronizer::waitAsyncPairedReduceSub() {
    network->waitAsyncPairedReduceSub();
}

void NnNetworkNodeSynchronizer::sync(NnUint segmentIndex, NnUint nThreads, NnUint threadIndex) {
    NnSegmentConfig *segmentConfig = &nodeConfig->segments[segmentIndex];
    if (network->boardReady()) {
        // thread 0 does the whole step; the decision is the same on every thread
        NnSize total = 0;
        for (NnUint i = 0; i < segmentConfig->nSyncs; i++) {
            NnPipeConfig *pipeConfig = &netConfig->pipes[segmentConfig->syncs[i].pipeIndex];
            total += getBytes(pipeConfig->size.floatType, pipeConfig->size.x) * execution->batchSize;
        }
        if (total <= NN_SHM_BOARD_BYTES) {
            if (threadIndex == 0u)
                syncOnBoard(network, execution, netConfig, nodeConfig, segmentConfig);
            return;
        }
    }
    const unsigned long long stepStart = (syncStatsEnabled() && threadIndex == 0u) ? syncNowNs() : 0u;
    struct StepEnd {
        unsigned long long start; NnNodeConfig *node; NnNetwork *net;
        ~StepEnd() {
            if (start == 0u) return;
            gSyncStepNs += syncNowNs() - start;
            const unsigned long long n = ++gSyncSteps;
            if (n % 3072u != 0u) return;
            char path[64];
            std::snprintf(path, sizeof(path), "/tmp/dlsync-node%u.log", node->nodeIndex);
            FILE *f = std::fopen(path, "a");
            if (f == nullptr) return;
            std::fprintf(f, "node %u: thread0 sync step avg %.1f us |", node->nodeIndex, gSyncStepNs.exchange(0) / 3072.0 / 1000.0);
            for (NnUint s = 0; s < net->nSockets && s < 64u; s++) {
                const unsigned long long c = gSyncCount[s].exchange(0);
                const unsigned long long w = gSyncWaitNs[s].exchange(0), snd = gSyncSendNs[s].exchange(0);
                const NnUint peer = s >= node->nodeIndex ? s + 1u : s;
                if (c > 0u) std::fprintf(f, " peer %u: wait %.1f us send %.1f us (n=%llu) |", peer, w / (double)c / 1000.0, snd / (double)c / 1000.0, c);
            }
            std::fprintf(f, "\n");
            std::fclose(f);
        }
    } stepEnd{stepStart, nodeConfig, network};

    for (NnUint syncIndex = 0; syncIndex < segmentConfig->nSyncs; syncIndex++) {
        NnSyncConfig *syncConfig = &segmentConfig->syncs[syncIndex];
        NnByte *pipe = execution->pipes[syncConfig->pipeIndex];
        NnPipeConfig *pipeConfig = &netConfig->pipes[syncConfig->pipeIndex];
        NnSize batchBytes = getBytes(pipeConfig->size.floatType, pipeConfig->size.x);
        static const bool perRow = [] { const char *v = std::getenv("DLLAMA_SYNC_PER_ROW"); return v != nullptr && v[0] == '1'; }();
        if (syncConfig->syncType == SYNC_FROM_NODE) {
            syncFromNode(network, nodeConfig->nodeIndex, netConfig->nNodes, syncConfig->ownerNode,
                pipe, batchBytes, execution->batchSize, syncConfig->partIndex, syncConfig->nParts, threadIndex);
            continue;
        }
        if (segmentConfig->nSyncs == 1u && syncConfig->syncType == SYNC_NODE_SLICES_REDUCE &&
            network->canPairedReduce(pipeConfig, netConfig->nNodes, execution->batchSize)) {
            network->syncNodeSlicesPairedReduce(nodeConfig->nodeIndex, netConfig->nNodes, pipe, batchBytes, execution->batchSize, nThreads, threadIndex);
            continue;
        }
        if ((syncConfig->syncType == SYNC_NODE_SLICES || syncConfig->syncType == SYNC_NODE_SLICES_REDUCE) &&
            execution->batchSize > 1u && !perRow) {
            syncNodeSlicesBatched(network, nodeConfig->nodeIndex, netConfig->nNodes, pipe, batchBytes,
                execution->batchSize, nThreads, threadIndex);
            continue;
        }
        if (syncConfig->syncType == SYNC_NODE_SLICES_EXCEPT_ROOT && execution->batchSize > 1u && !perRow &&
            (logitsArgmaxEnabled() || logitsTopKCount() > 0u)) {
            const bool isWorker = nodeConfig->nodeIndex != 0u;
            const NnUint nNodes = netConfig->nNodes;
            const NnSize sliceBytes = batchBytes / nNodes;
            const bool compactArgmax = logitsArgmaxEnabled();
            const NnUint topK = compactArgmax ? 0u : logitsTopKCount();
            const NnSize rowSendBytes = compactArgmax ? (3u * sizeof(float)) : (2u * topK * sizeof(float));
            const NnUint bs = execution->batchSize;
            const NnSize msgBytes = rowSendBytes * bs;
            const NnUint nSockets = isWorker ? 1u : network->nSockets;
            const NnUint nSocketsPerThread = nSockets / nThreads + (nSockets % nThreads > threadIndex ? 1u : 0u);
            if (nSocketsPerThread > 0u) {
                static thread_local std::vector<NnByte> cSendBuf, cRecvBuf;
                std::vector<NnSocketIo> ios(nSocketsPerThread);
                if (isWorker) {
                    cSendBuf.resize(msgBytes);
                    const NnSize nElems = sliceBytes / sizeof(float);
                    for (NnUint b = 0u; b < bs; b++) {
                        float *slice = (float *)&pipe[b * batchBytes + sliceBytes * nodeConfig->nodeIndex];
                        if (compactArgmax)
                            packSliceArgmax(slice, nElems, nodeConfig->nodeIndex);
                        else
                            packSliceTopK(slice, nElems, nodeConfig->nodeIndex, topK);
                        std::memcpy(&cSendBuf[b * rowSendBytes], slice, rowSendBytes);
                    }
                    ios[0].socketIndex = 0u;
                    ios[0].data = cSendBuf.data();
                    ios[0].size = msgBytes;
                    network->writeMany(1u, &ios[0]);
                } else {
                    cRecvBuf.resize(msgBytes * nSocketsPerThread);
                    for (NnUint i = 0u; i < nSocketsPerThread; i++) {
                        ios[i].socketIndex = threadIndex + i * nThreads;
                        ios[i].data = &cRecvBuf[i * msgBytes];
                        ios[i].size = msgBytes;
                    }
                    network->readMany(nSocketsPerThread, &ios[0]);
                    for (NnUint i = 0u; i < nSocketsPerThread; i++) {
                        const NnUint socketIndex = threadIndex + i * nThreads;
                        const NnUint sliceIndex = socketIndex + 1u;
                        for (NnUint b = 0u; b < bs; b++)
                            std::memcpy(&pipe[b * batchBytes + sliceBytes * sliceIndex],
                                &cRecvBuf[i * msgBytes + b * rowSendBytes], rowSendBytes);
                    }
                }
            }
            continue;
        }

        for (NnUint batchIndex = 0; batchIndex < execution->batchSize; batchIndex++) {
            NnByte *pipeBatch = &pipe[batchIndex * batchBytes];

            if (syncConfig->syncType == SYNC_WITH_ROOT) {
                syncWithRoot(network, nodeConfig->nodeIndex, pipeBatch, batchBytes, nThreads, threadIndex);
            } else if (syncConfig->syncType == SYNC_NODE_SLICES || syncConfig->syncType == SYNC_NODE_SLICES_REDUCE) {
                syncNodeSlices(false, network, nodeConfig->nodeIndex, netConfig->nNodes, pipeBatch, batchBytes, nThreads, threadIndex);
            } else if (syncConfig->syncType == SYNC_NODE_SLICES_EXCEPT_ROOT) {
                syncNodeSlices(true, network, nodeConfig->nodeIndex, netConfig->nNodes, pipeBatch, batchBytes, nThreads, threadIndex);
            } else {
                throw std::invalid_argument("Unknown sync type");
            }
        }
    }
}

static void writeString(NnNetwork *network, NnUint socketIndex, char *str) {
    NnUint bytes = std::strlen(str) + 1;
    network->write(socketIndex, &bytes, sizeof(NnUint));
    network->write(socketIndex, str, bytes);
}

static char *readString(NnNetwork *network, NnUint socketIndex) {
    NnUint bytes;
    network->read(socketIndex, &bytes, sizeof(NnUint));
    if (bytes == 0 || bytes > MAX_WIRE_STRING)
        throw std::runtime_error("readString: invalid string length");
    std::unique_ptr<char[]> str(new char[bytes]);
    network->read(socketIndex, str.get(), bytes);
    if (str[bytes - 1] != '\0')
        throw std::runtime_error("readString: unterminated string");
    return str.release();
}

NnRootConfigWriter::NnRootConfigWriter(NnNetwork *network) {
    this->network = network;
}

void NnRootConfigWriter::writeNet(NnUint socketIndex, NnNetConfig *config) {
    network->writeAck(socketIndex);
    network->write(socketIndex, &config->nBatches, sizeof(config->nBatches));
    network->write(socketIndex, &config->nNodes, sizeof(config->nNodes));
    network->write(socketIndex, &config->nPipes, sizeof(config->nPipes));
    for (NnUint pipeIndex = 0; pipeIndex < config->nPipes; pipeIndex++) {
        NnPipeConfig *pipeConfig = &config->pipes[pipeIndex];
        network->write(socketIndex, &pipeConfig->size, sizeof(pipeConfig->size));
        writeString(network, socketIndex, pipeConfig->name);
    }
    network->write(socketIndex, &config->nPreSyncs, sizeof(config->nPreSyncs));
    for (NnUint preSyncIndex = 0; preSyncIndex < config->nPreSyncs; preSyncIndex++) {
        NnPreSyncConfig *preSyncConfig = &config->preSyncs[preSyncIndex];
        network->write(socketIndex, &preSyncConfig->pipeIndex, sizeof(preSyncConfig->pipeIndex));
    }
    network->readAck(socketIndex);
}

void NnRootConfigWriter::writeNode(NnUint socketIndex, NnNodeConfig *config) {
    network->writeAck(socketIndex);
    network->write(socketIndex, &config->nodeIndex, sizeof(config->nodeIndex));
    network->write(socketIndex, &config->nBuffers, sizeof(config->nBuffers));
    network->write(socketIndex, &config->nSegments, sizeof(config->nSegments));
    network->write(socketIndex, &config->nMainSegments, sizeof(config->nMainSegments));
    network->write(socketIndex, &config->nProgram2StartSegment, sizeof(config->nProgram2StartSegment));
    network->write(socketIndex, &config->nYocoPrefillEndSegment, sizeof(config->nYocoPrefillEndSegment));

    for (NnUint bufferIndex = 0; bufferIndex < config->nBuffers; bufferIndex++) {
        NnBufferConfig *bufferConfig = &config->buffers[bufferIndex];
        network->write(socketIndex, &bufferConfig->size, sizeof(bufferConfig->size));
        network->write(socketIndex, &bufferConfig->initZero, sizeof(bufferConfig->initZero));
        writeString(network, socketIndex, bufferConfig->name);
    }

    for (NnUint segmentIndex = 0; segmentIndex < config->nSegments; segmentIndex++) {
        NnSegmentConfig *segmentConfig = &config->segments[segmentIndex];
        network->write(socketIndex, &segmentConfig->nSyncs, sizeof(segmentConfig->nSyncs));
        network->write(socketIndex, &segmentConfig->nOps, sizeof(segmentConfig->nOps));

        for (NnUint syncIndex = 0; syncIndex < segmentConfig->nSyncs; syncIndex++) {
            NnSyncConfig *syncConfig = &segmentConfig->syncs[syncIndex];
            network->write(socketIndex, &syncConfig->pipeIndex, sizeof(syncConfig->pipeIndex));
            network->write(socketIndex, &syncConfig->syncType, sizeof(syncConfig->syncType));
            network->write(socketIndex, &syncConfig->ownerNode, sizeof(syncConfig->ownerNode));
            network->write(socketIndex, &syncConfig->partIndex, sizeof(syncConfig->partIndex));
            network->write(socketIndex, &syncConfig->nParts, sizeof(syncConfig->nParts));
        }
        for (NnUint opIndex = 0; opIndex < segmentConfig->nOps; opIndex++) {
            NnOpConfig *opConfig = &segmentConfig->ops[opIndex];
            network->write(socketIndex, &opConfig->code, sizeof(opConfig->code));
            network->write(socketIndex, &opConfig->index, sizeof(opConfig->index));
            network->write(socketIndex, &opConfig->weightSize, sizeof(opConfig->weightSize));
            network->write(socketIndex, &opConfig->configSize, sizeof(opConfig->configSize));
            writeString(network, socketIndex, opConfig->name);
            network->write(socketIndex, &opConfig->input, sizeof(opConfig->input));
            network->write(socketIndex, &opConfig->output, sizeof(opConfig->output));
            if (opConfig->configSize > 0)
                network->write(socketIndex, opConfig->config, opConfig->configSize);
        }
    }
    network->readAck(socketIndex);
}

void NnRootConfigWriter::writeToWorkers(NnNetConfig *netConfig, NnNodeConfig *nodeConfigs) {
    for (NnUint nodeIndex = 1; nodeIndex < netConfig->nNodes; nodeIndex++) {
        NnUint socketIndex = nodeIndex - 1;
        writeNet(socketIndex, netConfig);
        writeNode(socketIndex, &nodeConfigs[nodeIndex]);
    }
}

NnWorkerConfigReader::NnWorkerConfigReader(NnNetwork *network) {
    this->network = network;
}

NnNetConfig NnWorkerConfigReader::readNet() {
    network->readAck(ROOT_SOCKET_INDEX);
    NnNetConfig config = {};
    std::unique_ptr<NnNetConfig, void(*)(NnNetConfig *)> configPtr(&config, releaseNetConfig);
    network->read(ROOT_SOCKET_INDEX, &config.nBatches, sizeof(config.nBatches));
    network->read(ROOT_SOCKET_INDEX, &config.nNodes, sizeof(config.nNodes));
    NnUint nPipes;
    network->read(ROOT_SOCKET_INDEX, &nPipes, sizeof(nPipes));
    if (nPipes > 0) {
        config.pipes = new NnPipeConfig[nPipes]();
        config.nPipes = nPipes;
    }
    for (NnUint pipeIndex = 0; pipeIndex < config.nPipes; pipeIndex++) {
        NnPipeConfig *pipeConfig = &config.pipes[pipeIndex];
        network->read(ROOT_SOCKET_INDEX, &pipeConfig->size, sizeof(pipeConfig->size));
        pipeConfig->name = readString(network, ROOT_SOCKET_INDEX);
    }
    NnUint nPreSyncs;
    network->read(ROOT_SOCKET_INDEX, &nPreSyncs, sizeof(nPreSyncs));
    if (nPreSyncs > 0) {
        config.preSyncs = new NnPreSyncConfig[nPreSyncs]();
        config.nPreSyncs = nPreSyncs;
    }
    for (NnUint preSyncIndex = 0; preSyncIndex < config.nPreSyncs; preSyncIndex++) {
        NnPreSyncConfig *preSyncConfig = &config.preSyncs[preSyncIndex];
        network->read(ROOT_SOCKET_INDEX, &preSyncConfig->pipeIndex, sizeof(preSyncConfig->pipeIndex));
    }
    network->writeAck(ROOT_SOCKET_INDEX);
    configPtr.release();
    return config;
}

NnNodeConfig NnWorkerConfigReader::readNode() {
    network->readAck(ROOT_SOCKET_INDEX);

    NnNodeConfig config = {};
    std::unique_ptr<NnNodeConfig, void(*)(NnNodeConfig *)> configPtr(&config, releaseNodeConfig);
    network->read(ROOT_SOCKET_INDEX, &config.nodeIndex, sizeof(config.nodeIndex));
    NnUint nBuffers;
    NnUint nSegments;
    network->read(ROOT_SOCKET_INDEX, &nBuffers, sizeof(nBuffers));
    network->read(ROOT_SOCKET_INDEX, &nSegments, sizeof(nSegments));
    network->read(ROOT_SOCKET_INDEX, &config.nMainSegments, sizeof(config.nMainSegments));
    network->read(ROOT_SOCKET_INDEX, &config.nProgram2StartSegment, sizeof(config.nProgram2StartSegment));
    network->read(ROOT_SOCKET_INDEX, &config.nYocoPrefillEndSegment, sizeof(config.nYocoPrefillEndSegment));

    if (nBuffers > 0) {
        config.buffers = new NnBufferConfig[nBuffers]();
        config.nBuffers = nBuffers;
    }
    if (nSegments > 0) {
        config.segments = new NnSegmentConfig[nSegments]();
        config.nSegments = nSegments;
    }

    for (NnUint bufferIndex = 0; bufferIndex < config.nBuffers; bufferIndex++) {
        NnBufferConfig *bufferConfig = &config.buffers[bufferIndex];
        network->read(ROOT_SOCKET_INDEX, &bufferConfig->size, sizeof(bufferConfig->size));
        network->read(ROOT_SOCKET_INDEX, &bufferConfig->initZero, sizeof(bufferConfig->initZero));
        bufferConfig->name = readString(network, ROOT_SOCKET_INDEX);
    }

    for (NnUint segmentIndex = 0; segmentIndex < config.nSegments; segmentIndex++) {
        NnSegmentConfig *segmentConfig = &config.segments[segmentIndex];
        NnUint nSyncs;
        NnUint nOps;
        network->read(ROOT_SOCKET_INDEX, &nSyncs, sizeof(nSyncs));
        network->read(ROOT_SOCKET_INDEX, &nOps, sizeof(nOps));

        if (nSyncs > 0) {
            segmentConfig->syncs = new NnSyncConfig[nSyncs]();
            segmentConfig->nSyncs = nSyncs;

            for (NnUint syncIndex = 0; syncIndex < segmentConfig->nSyncs; syncIndex++) {
                NnSyncConfig *syncConfig = &segmentConfig->syncs[syncIndex];
                network->read(ROOT_SOCKET_INDEX, &syncConfig->pipeIndex, sizeof(syncConfig->pipeIndex));
                network->read(ROOT_SOCKET_INDEX, &syncConfig->syncType, sizeof(syncConfig->syncType));
                network->read(ROOT_SOCKET_INDEX, &syncConfig->ownerNode, sizeof(syncConfig->ownerNode));
                network->read(ROOT_SOCKET_INDEX, &syncConfig->partIndex, sizeof(syncConfig->partIndex));
                network->read(ROOT_SOCKET_INDEX, &syncConfig->nParts, sizeof(syncConfig->nParts));
            }
        }

        if (nOps > 0) {
            segmentConfig->ops = new NnOpConfig[nOps]();
            segmentConfig->nOps = nOps;

            for (NnUint opIndex = 0; opIndex < segmentConfig->nOps; opIndex++) {
                NnOpConfig *opConfig = &segmentConfig->ops[opIndex];
                network->read(ROOT_SOCKET_INDEX, &opConfig->code, sizeof(opConfig->code));
                network->read(ROOT_SOCKET_INDEX, &opConfig->index, sizeof(opConfig->index));
                network->read(ROOT_SOCKET_INDEX, &opConfig->weightSize, sizeof(opConfig->weightSize));
                network->read(ROOT_SOCKET_INDEX, &opConfig->configSize, sizeof(opConfig->configSize));
                opConfig->name = readString(network, ROOT_SOCKET_INDEX);
                network->read(ROOT_SOCKET_INDEX, &opConfig->input, sizeof(opConfig->input));
                network->read(ROOT_SOCKET_INDEX, &opConfig->output, sizeof(opConfig->output));
                if (opConfig->configSize > 0) {
                    opConfig->config = new NnByte[opConfig->configSize];
                    network->read(ROOT_SOCKET_INDEX, opConfig->config, opConfig->configSize);
                }
            }
        }
    }
    network->writeAck(ROOT_SOCKET_INDEX);
    configPtr.release();
    return config;
}

NnRootWeightLoader::NnRootWeightLoader(NnExecutor *executor, NnNetwork *network, NnUint nNodes) {
    this->executor = executor;
    this->network = network;
    this->nNodes = nNodes;
    this->tempSize = 0;
}

NnRootWeightLoader::~NnRootWeightLoader() {
    if (tempSize > 0)
        delete[] temp;
}

static const NnUint WEIGHT_FLAG_RELAY_SHM = 0x80000000u;
static const NnUint WEIGHT_MARKER_FROM_SHM = 0x40000000u;

void NnRootWeightLoader::finish() {
    NnUint zeroSize = 0;
    for (NnUint socketIndex = 0; socketIndex < nNodes - 1; socketIndex++)
        network->write(socketIndex, &zeroSize, sizeof(zeroSize));
    waitAllAsyncRepacks();
    for (NnUint socketIndex = 0; socketIndex < nNodes - 1; socketIndex++)
        network->readAck(socketIndex);
    if (tempSize > 0) {
        delete[] temp;
        tempSize = 0;
    }
}

void NnRootWeightLoader::allocate(NnSize size) {
    if (tempSize < size) {
        if (tempSize > 0)
            delete[] temp;
        tempSize = size;
        temp = new NnByte[size];
    }
}

void NnRootWeightLoader::writeWeight(NnUint nodeIndex, const char *opName, NnUint opIndex, NnSize offset, NnSize nBytes, NnByte *weight) {
    NnUint nameSize = (NnUint)(std::strlen(opName) + 1);
    NnUint socketIndex = nodeIndex - 1;
    const NnSize hdrSize = sizeof(nameSize) + nameSize + sizeof(opIndex) + sizeof(offset) + sizeof(nBytes);
    NnByte hdr[512];
    if (hdrSize <= sizeof(hdr)) {
        NnSize p = 0u;
        std::memcpy(hdr + p, &nameSize, sizeof(nameSize)); p += sizeof(nameSize);
        std::memcpy(hdr + p, opName, nameSize); p += nameSize;
        std::memcpy(hdr + p, &opIndex, sizeof(opIndex)); p += sizeof(opIndex);
        std::memcpy(hdr + p, &offset, sizeof(offset)); p += sizeof(offset);
        std::memcpy(hdr + p, &nBytes, sizeof(nBytes)); p += sizeof(nBytes);
        network->write(socketIndex, hdr, p);
    } else {
        network->write(socketIndex, &nameSize, sizeof(nameSize));
        network->write(socketIndex, (void *)opName, nameSize);
        network->write(socketIndex, &opIndex, sizeof(opIndex));
        network->write(socketIndex, &offset, sizeof(offset));
        network->write(socketIndex, &nBytes, sizeof(nBytes));
    }
    network->write(socketIndex, weight, nBytes);
}

NnSize NnRootWeightLoader::loadRoot(const char *opName, NnUint opIndex, NnSize nBytes, NnByte *weight) {
    executor->loadWeight(opName, opIndex, 0u, nBytes, weight);
    return nBytes;
}

NnSize NnRootWeightLoader::loadAll(const char *opName, NnUint opIndex, NnSize nBytes, NnByte *weight) {
    // Once-per-host SHM broadcast deduplication: send replicated weights >= 256 KB only once over 10GbE
    // to each remote host's low socket, which relays over local SHM (~10 GB/s) to its paired high socket.
    if (nNodes > 1u && network != nullptr && network->pairedReduce && nBytes >= (256u << 10)) {
        const NnUint nHosts = (NnUint)network->pairHostLow.size();
        const NnUint marker = WEIGHT_MARKER_FROM_SHM;
        for (NnUint h = 0u; h < nHosts; h++) {
            const NnUint low = network->pairHostLow[h];
            const NnUint high = network->pairHostHigh[h];
            if (low != 0u)
                network->write(high - 1u, &marker, sizeof(marker));
        }
        std::vector<std::thread> threads;
        threads.reserve(nHosts + 1u);
        threads.emplace_back([=]() { executor->loadWeight(opName, opIndex, 0u, nBytes, weight); });
        threads.emplace_back([=]() { writeWeight(network->pairLocalNode, opName, opIndex, 0u, nBytes, weight); });
        const NnUint rawNameSize = (NnUint)(std::strlen(opName) + 1);
        const NnUint flaggedNameSize = rawNameSize | WEIGHT_FLAG_RELAY_SHM;
        for (NnUint h = 0u; h < nHosts; h++) {
            const NnUint low = network->pairHostLow[h];
            if (low == 0u) continue;
            threads.emplace_back([=]() {
                const NnUint sock = low - 1u;
                const NnSize hdrSize = sizeof(flaggedNameSize) + rawNameSize + sizeof(opIndex) + sizeof(NnSize) + sizeof(nBytes);
                NnByte hdr[512];
                const NnSize zeroOff = 0u;
                if (hdrSize <= sizeof(hdr)) {
                    NnSize p = 0u;
                    std::memcpy(hdr + p, &flaggedNameSize, sizeof(flaggedNameSize)); p += sizeof(flaggedNameSize);
                    std::memcpy(hdr + p, opName, rawNameSize); p += rawNameSize;
                    std::memcpy(hdr + p, &opIndex, sizeof(opIndex)); p += sizeof(opIndex);
                    std::memcpy(hdr + p, &zeroOff, sizeof(zeroOff)); p += sizeof(zeroOff);
                    std::memcpy(hdr + p, &nBytes, sizeof(nBytes)); p += sizeof(nBytes);
                    network->write(sock, hdr, p);
                } else {
                    network->write(sock, &flaggedNameSize, sizeof(flaggedNameSize));
                    network->write(sock, opName, rawNameSize);
                    network->write(sock, &opIndex, sizeof(opIndex));
                    network->write(sock, &zeroOff, sizeof(zeroOff));
                    network->write(sock, &nBytes, sizeof(nBytes));
                }
                network->write(sock, weight, nBytes);
            });
        }
        for (auto &t : threads) t.join();
        return nBytes;
    }
    if (nNodes > 1u && nBytes >= (512u << 10)) {
        std::vector<std::thread> threads;
        threads.reserve(nNodes);
        for (NnUint nodeIndex = 0u; nodeIndex < nNodes; nodeIndex++) {
            threads.emplace_back([=]() {
                if (nodeIndex == 0u)
                    executor->loadWeight(opName, opIndex, 0u, nBytes, weight);
                else
                    writeWeight(nodeIndex, opName, opIndex, 0u, nBytes, weight);
            });
        }
        for (auto &t : threads) t.join();
        return nBytes;
    }
    executor->loadWeight(opName, opIndex, 0u, nBytes, weight);

    if (nNodes > 1u) {
        for (NnUint nodeIndex = 1u; nodeIndex < nNodes; nodeIndex++)
            writeWeight(nodeIndex, opName, opIndex, 0u, nBytes, weight);
    }
    return nBytes;
}

NnSize NnRootWeightLoader::loadRowMatmulSlices(const char *opName, const NnUint opIndex, const NnUint expertIndex, NnRowMatmulSlice *slice, NnByte *weight) {
    const NnSize offset = (NnSize)expertIndex * slice->sliceSize.nBytes;
    if (nNodes == 1u) {
        executor->loadWeight(opName, opIndex, offset, slice->sliceSize.nBytes, weight);
    } else if (slice->sliceSize.nBytes >= (512u << 10)) {
        std::vector<std::thread> threads;
        threads.reserve(nNodes);
        for (NnUint nodeIndex = 0u; nodeIndex < nNodes; nodeIndex++) {
            threads.emplace_back([=]() {
                std::vector<NnByte> buf(slice->sliceSize.nBytes);
                splitRowMatmulWeight(slice, nodeIndex * slice->nNodes / nNodes, weight, buf.data());
                if (nodeIndex == 0u)
                    executor->loadWeight(opName, opIndex, offset, slice->sliceSize.nBytes, buf.data());
                else
                    writeWeight(nodeIndex, opName, opIndex, offset, slice->sliceSize.nBytes, buf.data());
            });
        }
        for (auto &t : threads) t.join();
    } else {
        allocate(slice->sliceSize.nBytes);
        for (NnUint nodeIndex = 0; nodeIndex < nNodes; nodeIndex++) {
            // a slice cut into fewer parts than nodes is shared by groups of nodes (KV heads)
            splitRowMatmulWeight(slice, nodeIndex * slice->nNodes / nNodes, weight, temp);
            if (nodeIndex == 0u)
                executor->loadWeight(opName, opIndex, offset, slice->sliceSize.nBytes, temp);
            else
                writeWeight(nodeIndex, opName, opIndex, offset, slice->sliceSize.nBytes, temp);
        }
    }
    return slice->size.nBytes;
}

NnSize NnRootWeightLoader::loadColMatmulSlices(const char *opName, const NnUint opIndex, const NnUint expertIndex, NnColMatmulSlice *slice, NnByte *weight) {
    const NnSize offset = (NnSize)expertIndex * slice->sliceSize.nBytes;
    if (nNodes == 1) {
        executor->loadWeight(opName, opIndex, offset, slice->sliceSize.nBytes, weight);
    } else if (slice->sliceSize.nBytes >= (512u << 10)) {
        std::vector<std::thread> threads;
        threads.reserve(nNodes);
        for (NnUint nodeIndex = 0u; nodeIndex < nNodes; nodeIndex++) {
            threads.emplace_back([=]() {
                std::vector<NnByte> buf(slice->sliceSize.nBytes);
                splitColMatmulWeight(slice, nodeIndex, weight, buf.data());
                if (nodeIndex == 0u)
                    executor->loadWeight(opName, opIndex, offset, slice->sliceSize.nBytes, buf.data());
                else
                    writeWeight(nodeIndex, opName, opIndex, offset, slice->sliceSize.nBytes, buf.data());
            });
        }
        for (auto &t : threads) t.join();
    } else {
        allocate(slice->sliceSize.nBytes);
        for (NnUint nodeIndex = 0; nodeIndex < nNodes; nodeIndex++) {
            splitColMatmulWeight(slice, nodeIndex, weight, temp);
            if (nodeIndex == 0)
                executor->loadWeight(opName, opIndex, offset, slice->sliceSize.nBytes, temp);
            else
                writeWeight(nodeIndex, opName, opIndex, offset, slice->sliceSize.nBytes, temp);
        }
    }
    return slice->size.nBytes;
}

NnSize NnRootWeightLoader::loadRowMatmulExpertBatch(const char *opName, const NnUint opIndex, const NnUint nExperts, NnRowMatmulSlice *slice, NnByte *weight) {
    const NnSize totalBytes = (NnSize)nExperts * slice->size.nBytes;
    const NnSize sliceBytes = slice->sliceSize.nBytes;
    if (nNodes == 1u) {
        executor->loadWeight(opName, opIndex, 0u, totalBytes, weight);
        return totalBytes;
    }
    const NnUint batchExperts = 64u;
    std::vector<std::thread> threads;
    threads.reserve(nNodes);
    for (NnUint nodeIndex = 0u; nodeIndex < nNodes; nodeIndex++) {
        threads.emplace_back([=]() {
            const NnUint sliceIdx = nodeIndex * slice->nNodes / nNodes;
            std::vector<NnByte> buf((NnSize)std::min(nExperts, batchExperts) * sliceBytes);
            for (NnUint e0 = 0u; e0 < nExperts; e0 += batchExperts) {
                const NnUint cnt = std::min(batchExperts, nExperts - e0);
                for (NnUint k = 0u; k < cnt; k++) {
                    NnByte *expSrc = weight + (NnSize)(e0 + k) * slice->size.nBytes;
                    splitRowMatmulWeight(slice, sliceIdx, expSrc, buf.data() + (NnSize)k * sliceBytes);
                }
                const NnSize off = (NnSize)e0 * sliceBytes;
                const NnSize bytes = (NnSize)cnt * sliceBytes;
                if (nodeIndex == 0u)
                    executor->loadWeight(opName, opIndex, off, bytes, buf.data());
                else
                    writeWeight(nodeIndex, opName, opIndex, off, bytes, buf.data());
            }
        });
    }
    for (auto &t : threads) t.join();
    return totalBytes;
}

NnSize NnRootWeightLoader::loadColMatmulExpertBatch(const char *opName, const NnUint opIndex, const NnUint nExperts, NnColMatmulSlice *slice, NnByte *weight) {
    const NnSize totalBytes = (NnSize)nExperts * slice->size.nBytes;
    const NnSize sliceBytes = slice->sliceSize.nBytes;
    if (nNodes == 1u) {
        executor->loadWeight(opName, opIndex, 0u, totalBytes, weight);
        return totalBytes;
    }
    const NnUint batchExperts = 64u;
    std::vector<std::thread> threads;
    threads.reserve(nNodes);
    for (NnUint nodeIndex = 0u; nodeIndex < nNodes; nodeIndex++) {
        threads.emplace_back([=]() {
            std::vector<NnByte> buf((NnSize)std::min(nExperts, batchExperts) * sliceBytes);
            for (NnUint e0 = 0u; e0 < nExperts; e0 += batchExperts) {
                const NnUint cnt = std::min(batchExperts, nExperts - e0);
                for (NnUint k = 0u; k < cnt; k++) {
                    NnByte *expSrc = weight + (NnSize)(e0 + k) * slice->size.nBytes;
                    splitColMatmulWeight(slice, nodeIndex, expSrc, buf.data() + (NnSize)k * sliceBytes);
                }
                const NnSize off = (NnSize)e0 * sliceBytes;
                const NnSize bytes = (NnSize)cnt * sliceBytes;
                if (nodeIndex == 0u)
                    executor->loadWeight(opName, opIndex, off, bytes, buf.data());
                else
                    writeWeight(nodeIndex, opName, opIndex, off, bytes, buf.data());
            }
        });
    }
    for (auto &t : threads) t.join();
    return totalBytes;
}

NnWorkerWeightReader::NnWorkerWeightReader(NnExecutor *executor, NnNetwork *network) {
    this->executor = executor;
    this->network = network;
    this->tempSize = 0;
}

NnWorkerWeightReader::~NnWorkerWeightReader() {
    if (tempSize > 0)
        delete[] temp;
}

void NnWorkerWeightReader::allocate(NnSize size) {
    if (tempSize < size) {
        if (tempSize > 0)
            delete[] temp;
        tempSize = size;
        temp = new NnByte[size];
    }
}

void NnWorkerWeightReader::read() {
    NnUint nameSize;
    NnUint opIndex;
    NnSize offset;
    NnSize nBytes;
    while (true) {
        network->read(ROOT_SOCKET_INDEX, &nameSize, sizeof(nameSize));
        if (nameSize == 0) {
            waitAllAsyncRepacks();
            network->writeAck(ROOT_SOCKET_INDEX);
            if (tempSize > 0) {
                delete[] temp;
                tempSize = 0;
            }
            break;
        }
        NnUint srcSock = ROOT_SOCKET_INDEX;
        bool relayToShm = false;
        if (nameSize == WEIGHT_MARKER_FROM_SHM) {
            srcSock = network->pairLocalSock;
            network->read(srcSock, &nameSize, sizeof(nameSize));
        } else if ((nameSize & WEIGHT_FLAG_RELAY_SHM) != 0u) {
            relayToShm = true;
            nameSize &= ~WEIGHT_FLAG_RELAY_SHM;
        }
        if (nameSize > MAX_WIRE_STRING)
            throw std::runtime_error("read: op name too long");
        std::unique_ptr<char[]> opNamePtr(new char[nameSize]);
        char *opName = opNamePtr.get();
        network->read(srcSock, opName, nameSize);
        if (opName[nameSize - 1] != '\0')
            throw std::runtime_error("read: unterminated op name");
        network->read(srcSock, &opIndex, sizeof(opIndex));
        network->read(srcSock, &offset, sizeof(offset));
        network->read(srcSock, &nBytes, sizeof(nBytes));
        allocate(nBytes);
        network->read(srcSock, temp, nBytes);
        if (relayToShm) {
            const NnUint peerSock = network->pairLocalSock;
            std::thread relay([&]() {
                network->write(peerSock, &nameSize, sizeof(nameSize));
                network->write(peerSock, opName, nameSize);
                network->write(peerSock, &opIndex, sizeof(opIndex));
                network->write(peerSock, &offset, sizeof(offset));
                network->write(peerSock, &nBytes, sizeof(nBytes));
                network->write(peerSock, temp, nBytes);
            });
            executor->loadWeight(opName, opIndex, offset, nBytes, temp);
            relay.join();
        } else {
            executor->loadWeight(opName, opIndex, offset, nBytes, temp);
        }
        printf("💿 Loaded %22s %3d, %12zu kB\n", opName, opIndex, nBytes / 1024);
    }
    printf("💿 Weights loaded\n");
}
