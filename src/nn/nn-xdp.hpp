#ifndef NN_XDP_HPP
#define NN_XDP_HPP

#include "nn-core.hpp"
#include <cstdint>
#include <cstring>
#include <vector>

#if defined(__linux__)

#include <cstdio>
#include <cstdlib>
#include <cerrno>
#include <chrono>
#include <string>
#include <algorithm>
#include <unistd.h>
#include <poll.h>
#include <ifaddrs.h>
#include <sys/syscall.h>
#include <sys/socket.h>
#include <sys/mman.h>
#include <sys/ioctl.h>
#include <sys/resource.h>
#include <net/if.h>
#include <netinet/in.h>
#include <arpa/inet.h>
#include <linux/bpf.h>
#include <linux/if_xdp.h>
#include <linux/if_link.h>
#include <linux/rtnetlink.h>
#include <linux/ethtool.h>
#include <linux/sockios.h>
#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#endif

struct NnXdpPeerMeta {
    uint32_t enabled;
    uint32_t ip;          // network byte order
    uint8_t mac[6];
    uint16_t maxPayload;
};

class NnXdpTransport {
public:
    static constexpr uint32_t MAX_HOSTS = 16u;
    static constexpr uint32_t MAX_FRAGS = 256u;
    static constexpr uint32_t MAGIC = 0x444C5850u; // "DLXP"
    static constexpr uint16_t FRAG_NACK = 0xFFFFu;
    static constexpr uint32_t FRAME_SIZE = 4096u;
    static constexpr uint32_t NUM_RX_FRAMES = 2048u;
    static constexpr uint32_t NUM_TX_FRAMES = 2048u;
    static constexpr uint32_t NUM_FRAMES = NUM_RX_FRAMES + NUM_TX_FRAMES;
    static constexpr uint32_t RING_SIZE = 2048u;
    static constexpr uint32_t RING_MASK = RING_SIZE - 1u;

    struct __attribute__((packed)) EthHdr {
        uint8_t dst[6];
        uint8_t src[6];
        uint16_t proto;
    };
    struct __attribute__((packed)) IpHdr {
        uint8_t vihl;
        uint8_t tos;
        uint16_t tot_len;
        uint16_t id;
        uint16_t frag_off;
        uint8_t ttl;
        uint8_t proto;
        uint16_t check;
        uint32_t saddr;
        uint32_t daddr;
    };
    struct __attribute__((packed)) UdpHdr {
        uint16_t sport;
        uint16_t dport;
        uint16_t len;
        uint16_t check;
    };
    struct __attribute__((packed)) DlxpHdr {
        uint32_t magic;
        uint32_t round;
        uint16_t srcHost;
        uint16_t fragIdx;
        uint16_t totalFrags;
        uint16_t payloadLen;
    };
    struct __attribute__((packed)) FullHdr {
        EthHdr eth;
        IpHdr ip;
        UdpHdr udp;
        DlxpHdr dl;
    };

    std::string ifname;
    uint16_t udpPort = 19998u;
    uint32_t queueId = 0u;
    uint16_t myHost = 0u;
    uint16_t nHosts = 0u;
    uint16_t maxPayload = 2880u;
    NnXdpPeerMeta peers[MAX_HOSTS];

    int ifindex = 0;
    int map_fd = -1;
    int prog_fd = -1;
    int link_fd = -1;
    int xsk_fd = -1;
    bool attached = false;
    uint8_t *umem = nullptr;
    size_t umem_sz = 0;

    void *fq_map = nullptr; size_t fq_sz = 0;
    uint32_t *fq_prod = nullptr, *fq_cons = nullptr, *fq_flags = nullptr; uint64_t *fq_ring = nullptr;
    uint32_t fq_cached_prod = 0;

    void *cq_map = nullptr; size_t cq_sz = 0;
    uint32_t *cq_prod = nullptr, *cq_cons = nullptr; uint64_t *cq_ring = nullptr;
    uint32_t cq_cached_cons = 0;

    void *rx_map = nullptr; size_t rx_sz = 0;
    uint32_t *rx_prod = nullptr, *rx_cons = nullptr; struct xdp_desc *rx_ring = nullptr;
    uint32_t rx_cached_cons = 0;

    void *tx_map = nullptr; size_t tx_sz = 0;
    uint32_t *tx_prod = nullptr, *tx_cons = nullptr, *tx_flags = nullptr; struct xdp_desc *tx_ring = nullptr;
    uint32_t tx_cached_prod = 0;

    uint64_t tx_free[NUM_TX_FRAMES];
    uint32_t tx_free_top = 0;

    // Double-buffered RX & TX history indexed by (round & 1)
    uint32_t curRound = 0u;
    std::vector<uint8_t> rxBuf[2][MAX_HOSTS];
    std::vector<uint8_t> txHist[2];
    uint32_t txHistBytes[2] = { 0u, 0u };
    uint32_t txHistRound[2] = { 0u, 0u };
    uint8_t seen[2][MAX_HOSTS][MAX_FRAGS];
    uint32_t seenCount[2] = { 0u, 0u };
    uint32_t peerSeenCount[2][MAX_HOSTS];
    uint64_t totalRetransmits = 0u;

    NnXdpTransport() {
        std::memset(peers, 0, sizeof(peers));
        std::memset(seen, 0, sizeof(seen));
        std::memset(peerSeenCount, 0, sizeof(peerSeenCount));
    }
    ~NnXdpTransport() { cleanup(); }

    static inline void cpuPause() {
#if defined(__x86_64__) || defined(__i386__)
        _mm_pause();
#endif
    }

    static int sysBpf(enum bpf_cmd cmd, union bpf_attr *attr, unsigned int size) {
        return (int)syscall(__NR_bpf, cmd, attr, size);
    }

    static uint16_t ipChecksum(const void *buf, size_t len) {
        const uint16_t *p = (const uint16_t *)buf;
        uint32_t sum = 0;
        for (size_t i = 0; i < len / 2; i++) sum += p[i];
        while (sum >> 16) sum = (sum & 0xFFFFu) + (sum >> 16);
        return (uint16_t)(~sum);
    }

    static int attachXdp(int ifidx, int pfd, uint32_t flags) {
        int nl = socket(AF_NETLINK, SOCK_RAW, NETLINK_ROUTE);
        if (nl < 0) return -errno;
        struct {
            struct nlmsghdr nh;
            struct ifinfomsg ifi;
            char attrbuf[128];
        } req{};
        req.nh.nlmsg_len = NLMSG_LENGTH(sizeof(req.ifi));
        req.nh.nlmsg_type = RTM_SETLINK;
        req.nh.nlmsg_flags = NLM_F_REQUEST | NLM_F_ACK;
        req.nh.nlmsg_seq = 1;
        req.ifi.ifi_family = AF_UNSPEC;
        req.ifi.ifi_index = ifidx;

        struct rtattr *rta_xdp = (struct rtattr *)((char *)&req + NLMSG_ALIGN(req.nh.nlmsg_len));
        rta_xdp->rta_type = IFLA_XDP | NLA_F_NESTED;
        char *p = (char *)RTA_DATA(rta_xdp);

        struct rtattr *a1 = (struct rtattr *)p;
        a1->rta_type = IFLA_XDP_FD;
        a1->rta_len = RTA_LENGTH(sizeof(int));
        std::memcpy(RTA_DATA(a1), &pfd, sizeof(int));
        p += RTA_ALIGN(a1->rta_len);

        struct rtattr *a2 = (struct rtattr *)p;
        a2->rta_type = IFLA_XDP_FLAGS;
        a2->rta_len = RTA_LENGTH(sizeof(uint32_t));
        std::memcpy(RTA_DATA(a2), &flags, sizeof(uint32_t));
        p += RTA_ALIGN(a2->rta_len);

        rta_xdp->rta_len = (unsigned short)(p - (char *)rta_xdp);
        req.nh.nlmsg_len = (unsigned int)(p - (char *)&req);

        if (send(nl, &req, req.nh.nlmsg_len, 0) < 0) { int e = errno; close(nl); return -e; }
        char resp[512];
        ssize_t n = recv(nl, resp, sizeof(resp), 0);
        close(nl);
        if (n < (ssize_t)sizeof(struct nlmsghdr)) return -EIO;
        struct nlmsghdr *nh = (struct nlmsghdr *)resp;
        if (nh->nlmsg_type == NLMSG_ERROR) {
            struct nlmsgerr *err = (struct nlmsgerr *)NLMSG_DATA(nh);
            return err->error;
        }
        return 0;
    }

    static bool detectLocalMeta(const char *envIface, int sampleTcpFd, std::string &outIfname, NnXdpPeerMeta &outMeta) {
        std::memset(&outMeta, 0, sizeof(outMeta));
        if (envIface == nullptr || envIface[0] == 0 || std::strcmp(envIface, "0") == 0)
            return false;

        uint32_t targetIp = 0u;
        bool autoMode = (std::strcmp(envIface, "auto") == 0 || std::strcmp(envIface, "1") == 0);
        if (autoMode && sampleTcpFd >= 0) {
            struct sockaddr_in sin{};
            socklen_t slen = sizeof(sin);
            if (getsockname(sampleTcpFd, (struct sockaddr *)&sin, &slen) == 0 && sin.sin_family == AF_INET)
                targetIp = sin.sin_addr.s_addr;
        }

        struct ifaddrs *ifas = nullptr;
        if (getifaddrs(&ifas) != 0) return false;
        std::string foundIf;
        uint32_t foundIp = 0u;
        for (struct ifaddrs *ifa = ifas; ifa != nullptr; ifa = ifa->ifa_next) {
            if (!ifa->ifa_addr || ifa->ifa_addr->sa_family != AF_INET) continue;
            uint32_t ip = ((struct sockaddr_in *)ifa->ifa_addr)->sin_addr.s_addr;
            if (autoMode) {
                if (targetIp != 0u && ip == targetIp) {
                    foundIf = ifa->ifa_name;
                    foundIp = ip;
                    break;
                }
            } else if (std::strcmp(ifa->ifa_name, envIface) == 0) {
                foundIf = ifa->ifa_name;
                foundIp = ip;
                break;
            }
        }
        freeifaddrs(ifas);
        if (foundIf.empty() || foundIp == 0u) return false;

        int fd = socket(AF_INET, SOCK_DGRAM, 0);
        if (fd < 0) return false;
        struct ifreq ifr{};
        std::strncpy(ifr.ifr_name, foundIf.c_str(), IFNAMSIZ - 1);
        if (ioctl(fd, SIOCGIFHWADDR, &ifr) != 0) { close(fd); return false; }
        std::memcpy(outMeta.mac, ifr.ifr_hwaddr.sa_data, 6);
        if (ioctl(fd, SIOCGIFMTU, &ifr) != 0) { close(fd); return false; }
        int mtu = ifr.ifr_mtu;
        close(fd);

        if (mtu < 512) return false;
        if (mtu > 3050) {
            printf("⚠️ AF_XDP skipped on %s: MTU %d > 3050 (ixgbe native XDP max is 3050); using TCP\n",
                foundIf.c_str(), mtu);
            fflush(stdout);
            return false;
        }
        uint32_t pay = ((uint32_t)(mtu - (int)sizeof(FullHdr)) / 64u) * 64u;
        if (pay > 3840u) pay = 3840u;
        if (pay < 256u) return false;

        outIfname = foundIf;
        outMeta.enabled = 1u;
        outMeta.ip = foundIp;
        outMeta.maxPayload = (uint16_t)pay;
        return true;
    }

    static void waitCarrier(const char *iface, int settleMs, int maxWaitMs) {
        if (settleMs > 0) usleep((useconds_t)settleMs * 1000u);
        char cpath[128];
        std::snprintf(cpath, sizeof(cpath), "/sys/class/net/%s/carrier", iface);
        int steps = maxWaitMs / 100;
        for (int w = 0; w < steps; w++) {
            FILE *cf = std::fopen(cpath, "r");
            int c = 0;
            if (cf) { if (std::fscanf(cf, "%d", &c) != 1) c = 0; std::fclose(cf); }
            if (c == 1) break;
            usleep(100000);
        }
    }

    bool init(const std::string &iface, uint16_t myH, uint16_t nH, const NnXdpPeerMeta *allPeers,
        uint16_t commonMaxPay, uint16_t port = 19998u, uint32_t qid = 0u) {
        ifname = iface;
        myHost = myH;
        nHosts = nH;
        maxPayload = commonMaxPay;
        udpPort = port;
        queueId = qid;
        for (uint16_t h = 0; h < nHosts; h++) peers[h] = allPeers[h];

        struct rlimit rlim = { RLIM_INFINITY, RLIM_INFINITY };
        setrlimit(RLIMIT_MEMLOCK, &rlim);

        ifindex = if_nametoindex(ifname.c_str());
        if (!ifindex) { perror("AF_XDP if_nametoindex"); return false; }

        union bpf_attr map_attr{};
        map_attr.map_type = BPF_MAP_TYPE_XSKMAP;
        map_attr.key_size = sizeof(uint32_t);
        map_attr.value_size = sizeof(uint32_t);
        map_attr.max_entries = 64;
        map_fd = sysBpf(BPF_MAP_CREATE, &map_attr, sizeof(map_attr));
        if (map_fd < 0) { perror("AF_XDP BPF_MAP_CREATE"); return false; }

        const int32_t eth_ip_be = (int32_t)htons(0x0800);
        const int32_t udp_port_be = (int32_t)htons(udpPort);
        struct bpf_insn insns[] = {
            { BPF_LDX | BPF_W | BPF_MEM, BPF_REG_2, BPF_REG_1, 0, 0 },
            { BPF_LDX | BPF_W | BPF_MEM, BPF_REG_3, BPF_REG_1, 4, 0 },
            { BPF_ALU64 | BPF_MOV | BPF_X, BPF_REG_4, BPF_REG_2, 0, 0 },
            { BPF_ALU64 | BPF_ADD | BPF_K, BPF_REG_4, 0, 0, 42 },
            { BPF_JMP | BPF_JGT | BPF_X, BPF_REG_4, BPF_REG_3, 12, 0 },
            { BPF_LDX | BPF_H | BPF_MEM, BPF_REG_5, BPF_REG_2, 12, 0 },
            { BPF_JMP | BPF_JNE | BPF_K, BPF_REG_5, 0, 10, eth_ip_be },
            { BPF_LDX | BPF_B | BPF_MEM, BPF_REG_5, BPF_REG_2, 23, 0 },
            { BPF_JMP | BPF_JNE | BPF_K, BPF_REG_5, 0, 8, 17 },
            { BPF_LDX | BPF_H | BPF_MEM, BPF_REG_5, BPF_REG_2, 36, 0 },
            { BPF_JMP | BPF_JNE | BPF_K, BPF_REG_5, 0, 6, udp_port_be },
            { BPF_LD | BPF_DW | BPF_IMM, BPF_REG_1, BPF_PSEUDO_MAP_FD, 0, map_fd },
            { 0, 0, 0, 0, 0 },
            { BPF_ALU64 | BPF_MOV | BPF_K, BPF_REG_2, 0, 0, (int32_t)queueId },
            { BPF_ALU64 | BPF_MOV | BPF_K, BPF_REG_3, 0, 0, XDP_PASS },
            { BPF_JMP | BPF_CALL, 0, 0, 0, BPF_FUNC_redirect_map },
            { BPF_JMP | BPF_EXIT, 0, 0, 0, 0 },
            { BPF_ALU64 | BPF_MOV | BPF_K, BPF_REG_0, 0, 0, XDP_PASS },
            { BPF_JMP | BPF_EXIT, 0, 0, 0, 0 },
        };

        char vlog[4096] = {};
        union bpf_attr prog_attr{};
        prog_attr.prog_type = BPF_PROG_TYPE_XDP;
        prog_attr.insn_cnt = (uint32_t)(sizeof(insns) / sizeof(insns[0]));
        prog_attr.insns = (uint64_t)(uintptr_t)insns;
        prog_attr.license = (uint64_t)(uintptr_t)"GPL";
        prog_attr.log_level = 1;
        prog_attr.log_size = sizeof(vlog);
        prog_attr.log_buf = (uint64_t)(uintptr_t)vlog;
        prog_fd = sysBpf(BPF_PROG_LOAD, &prog_attr, sizeof(prog_attr));
        if (prog_fd < 0) {
            fprintf(stderr, "AF_XDP BPF_PROG_LOAD failed (%s): %s\n", strerror(errno), vlog);
            return false;
        }

        union bpf_attr link_attr{};
        link_attr.link_create.prog_fd = (uint32_t)prog_fd;
        link_attr.link_create.target_ifindex = (uint32_t)ifindex;
        link_attr.link_create.attach_type = BPF_XDP;
        link_attr.link_create.flags = XDP_FLAGS_DRV_MODE;
        link_fd = sysBpf(BPF_LINK_CREATE, &link_attr, sizeof(link_attr));
        if (link_fd < 0) {
            fprintf(stderr, "AF_XDP BPF_LINK_CREATE DRV_MODE on %s failed: %s\n", ifname.c_str(), strerror(errno));
            return false;
        }
        attached = true;
        waitCarrier(ifname.c_str(), 800, 6000);

        xsk_fd = socket(AF_XDP, SOCK_RAW, 0);
        if (xsk_fd < 0) { perror("AF_XDP socket"); return false; }

        umem_sz = (size_t)NUM_FRAMES * FRAME_SIZE;
        umem = (uint8_t *)mmap(nullptr, umem_sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_POPULATE, -1, 0);
        if (umem == MAP_FAILED) { perror("AF_XDP mmap umem"); umem = nullptr; return false; }

        struct xdp_umem_reg mr{};
        mr.addr = (uint64_t)(uintptr_t)umem;
        mr.len = umem_sz;
        mr.chunk_size = FRAME_SIZE;
        mr.headroom = 0;
        if (setsockopt(xsk_fd, SOL_XDP, XDP_UMEM_REG, &mr, sizeof(mr)) < 0) { perror("AF_XDP UMEM_REG"); return false; }

        uint32_t qsz = RING_SIZE;
        if (setsockopt(xsk_fd, SOL_XDP, XDP_UMEM_FILL_RING, &qsz, sizeof(qsz)) < 0) return false;
        if (setsockopt(xsk_fd, SOL_XDP, XDP_UMEM_COMPLETION_RING, &qsz, sizeof(qsz)) < 0) return false;
        if (setsockopt(xsk_fd, SOL_XDP, XDP_RX_RING, &qsz, sizeof(qsz)) < 0) return false;
        if (setsockopt(xsk_fd, SOL_XDP, XDP_TX_RING, &qsz, sizeof(qsz)) < 0) return false;

        struct xdp_mmap_offsets off{};
        socklen_t optlen = sizeof(off);
        if (getsockopt(xsk_fd, SOL_XDP, XDP_MMAP_OFFSETS, &off, &optlen) < 0) return false;

        fq_sz = off.fr.desc + RING_SIZE * sizeof(uint64_t);
        fq_map = mmap(nullptr, fq_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, xsk_fd, XDP_UMEM_PGOFF_FILL_RING);
        cq_sz = off.cr.desc + RING_SIZE * sizeof(uint64_t);
        cq_map = mmap(nullptr, cq_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, xsk_fd, XDP_UMEM_PGOFF_COMPLETION_RING);
        rx_sz = off.rx.desc + RING_SIZE * sizeof(struct xdp_desc);
        rx_map = mmap(nullptr, rx_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, xsk_fd, XDP_PGOFF_RX_RING);
        tx_sz = off.tx.desc + RING_SIZE * sizeof(struct xdp_desc);
        tx_map = mmap(nullptr, tx_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, xsk_fd, XDP_PGOFF_TX_RING);
        if (fq_map == MAP_FAILED || cq_map == MAP_FAILED || rx_map == MAP_FAILED || tx_map == MAP_FAILED) return false;

        fq_prod  = (uint32_t *)((uint8_t *)fq_map + off.fr.producer);
        fq_cons  = (uint32_t *)((uint8_t *)fq_map + off.fr.consumer);
        fq_flags = (uint32_t *)((uint8_t *)fq_map + off.fr.flags);
        fq_ring  = (uint64_t *)((uint8_t *)fq_map + off.fr.desc);

        cq_prod = (uint32_t *)((uint8_t *)cq_map + off.cr.producer);
        cq_cons = (uint32_t *)((uint8_t *)cq_map + off.cr.consumer);
        cq_ring = (uint64_t *)((uint8_t *)cq_map + off.cr.desc);

        rx_prod = (uint32_t *)((uint8_t *)rx_map + off.rx.producer);
        rx_cons = (uint32_t *)((uint8_t *)rx_map + off.rx.consumer);
        rx_ring = (struct xdp_desc *)((uint8_t *)rx_map + off.rx.desc);

        tx_prod  = (uint32_t *)((uint8_t *)tx_map + off.tx.producer);
        tx_cons  = (uint32_t *)((uint8_t *)tx_map + off.tx.consumer);
        tx_flags = (uint32_t *)((uint8_t *)tx_map + off.tx.flags);
        tx_ring  = (struct xdp_desc *)((uint8_t *)tx_map + off.tx.desc);

        // Pre-populate RX fill ring BEFORE bind()
        for (uint32_t i = 0; i < 1536; i++) {
            fq_ring[fq_cached_prod & RING_MASK] = (uint64_t)i * FRAME_SIZE;
            fq_cached_prod++;
        }
        __atomic_store_n(fq_prod, fq_cached_prod, __ATOMIC_RELEASE);

        struct sockaddr_xdp sxdp{};
        sxdp.sxdp_family = PF_XDP;
        sxdp.sxdp_ifindex = ifindex;
        sxdp.sxdp_queue_id = queueId;
        sxdp.sxdp_flags = XDP_ZEROCOPY | XDP_USE_NEED_WAKEUP;
        if (bind(xsk_fd, (struct sockaddr *)&sxdp, sizeof(sxdp)) < 0) {
            perror("AF_XDP bind(XDP_ZEROCOPY)");
            return false;
        }

        // Enable direct NAPI busy polling from userspace
        int pref = 1, bp = 50, budget = 64;
        setsockopt(xsk_fd, SOL_SOCKET, SO_PREFER_BUSY_POLL, &pref, sizeof(pref));
        setsockopt(xsk_fd, SOL_SOCKET, SO_BUSY_POLL, &bp, sizeof(bp));
        setsockopt(xsk_fd, SOL_SOCKET, SO_BUSY_POLL_BUDGET, &budget, sizeof(budget));

        union bpf_attr upd{};
        upd.map_fd = map_fd;
        upd.key = (uint64_t)(uintptr_t)&queueId;
        upd.value = (uint64_t)(uintptr_t)&xsk_fd;
        upd.flags = 0;
        if (sysBpf(BPF_MAP_UPDATE_ELEM, &upd, sizeof(upd)) < 0) {
            perror("AF_XDP XSKMAP update");
            return false;
        }

        tx_free_top = 0;
        for (uint32_t i = 0; i < NUM_TX_FRAMES; i++)
            tx_free[tx_free_top++] = (uint64_t)(NUM_RX_FRAMES + i) * FRAME_SIZE;

        waitCarrier(ifname.c_str(), 400, 6000);

        // On ixgbe, attaching XDP / binding ZEROCOPY resets BOTH the RSS indirection table
        // and Flow Director ntuple rules. Re-program both right after bind() so normal Linux
        // TCP/NFS/Slurm traffic ONLY hashes to queues [0..queueId-1] while UDP:udpPort goes to queueId!
        if (queueId > 0u) {
            int efd = socket(AF_INET, SOCK_DGRAM, 0);
            if (efd >= 0) {
                struct ifreq ifr{};
                std::strncpy(ifr.ifr_name, ifname.c_str(), IFNAMSIZ - 1);

                // 1) Exclude queueId from RSS indirection table (ETHTOOL_GRXFHINDIR -> ETHTOOL_SRSSH)
                struct ethtool_rxfh gr{};
                gr.cmd = ETHTOOL_GRSSH;
                ifr.ifr_data = (char *)&gr;
                if (ioctl(efd, SIOCETHTOOL, &ifr) == 0 && gr.indir_size > 0u && gr.indir_size <= 512u) {
                    std::vector<uint8_t> rbuf(sizeof(struct ethtool_rxfh) + gr.indir_size * sizeof(uint32_t), 0u);
                    struct ethtool_rxfh *sr = (struct ethtool_rxfh *)rbuf.data();
                    sr->cmd = ETHTOOL_SRSSH;
                    sr->hfunc = gr.hfunc;
                    sr->indir_size = gr.indir_size;
                    sr->key_size = 0u;
                    for (uint32_t i = 0u; i < gr.indir_size; i++)
                        sr->rss_config[i] = i % queueId;
                    ifr.ifr_data = (char *)sr;
                    if (ioctl(efd, SIOCETHTOOL, &ifr) < 0) {
                        fprintf(stderr, "AF_XDP RSS exclude q=%u on %s failed: %s\n",
                            queueId, ifname.c_str(), strerror(errno));
                    }
                }

                // 2) Hardware Flow Director rule: UDP dst_ip + dst_port -> queueId
                struct ethtool_rxnfc cmd{};
                cmd.cmd = ETHTOOL_SRXCLSRLINS;
                cmd.fs.flow_type = UDP_V4_FLOW;
                cmd.fs.h_u.udp_ip4_spec.ip4dst = peers[myHost].ip;
                cmd.fs.m_u.udp_ip4_spec.ip4dst = 0xFFFFFFFFu;
                cmd.fs.h_u.udp_ip4_spec.pdst = htons(udpPort);
                cmd.fs.m_u.udp_ip4_spec.pdst = 0xFFFFu;
                cmd.fs.ring_cookie = queueId;
                cmd.fs.location = 1u;
                ifr.ifr_data = (char *)&cmd;
                if (ioctl(efd, SIOCETHTOOL, &ifr) < 0) {
                    fprintf(stderr, "AF_XDP Flow Director rule on %s q=%u failed: %s\n",
                        ifname.c_str(), queueId, strerror(errno));
                }
                close(efd);
            }
        }

        struct pollfd pfd{ xsk_fd, POLLIN, 0 };
        poll(&pfd, 1, 0);
        return true;
    }

    inline bool canHandle(NnSize msgBytes) const {
        return attached && msgBytes > 0u && msgBytes <= (NnSize)MAX_FRAGS * (NnSize)maxPayload;
    }

    inline void reclaimTx() {
        uint32_t prod = __atomic_load_n(cq_prod, __ATOMIC_ACQUIRE);
        while (cq_cached_cons != prod) {
            uint64_t addr = cq_ring[cq_cached_cons & RING_MASK];
            cq_cached_cons++;
            if (tx_free_top < NUM_TX_FRAMES)
                tx_free[tx_free_top++] = addr;
        }
        __atomic_store_n(cq_cons, cq_cached_cons, __ATOMIC_RELEASE);
    }

    inline uint64_t allocTxFrame() {
        while (tx_free_top == 0) {
            reclaimTx();
            if (tx_free_top == 0) {
                __atomic_store_n(tx_prod, tx_cached_prod, __ATOMIC_RELEASE);
                sendto(xsk_fd, nullptr, 0, MSG_DONTWAIT, nullptr, 0);
                cpuPause();
            }
        }
        return tx_free[--tx_free_top];
    }

    inline void queueTx(uint64_t addr, uint32_t len) {
        while (tx_cached_prod - __atomic_load_n(tx_cons, __ATOMIC_ACQUIRE) >= RING_SIZE - 16u) {
            __atomic_store_n(tx_prod, tx_cached_prod, __ATOMIC_RELEASE);
            sendto(xsk_fd, nullptr, 0, MSG_DONTWAIT, nullptr, 0);
            reclaimTx();
        }
        struct xdp_desc &d = tx_ring[tx_cached_prod & RING_MASK];
        d.addr = addr;
        d.len = len;
        d.options = 0;
        tx_cached_prod++;
    }

    inline void flushTx() {
        __atomic_store_n(tx_prod, tx_cached_prod, __ATOMIC_RELEASE);
        sendto(xsk_fd, nullptr, 0, MSG_DONTWAIT, nullptr, 0);
    }

    inline void buildPacket(uint8_t *frame, uint16_t dstHost, uint32_t round,
        uint16_t fragIdx, uint16_t totalFrags, const uint8_t *payload, uint16_t payLen) const {
        FullHdr *h = (FullHdr *)frame;
        std::memcpy(h->eth.dst, peers[dstHost].mac, 6);
        std::memcpy(h->eth.src, peers[myHost].mac, 6);
        h->eth.proto = htons(0x0800);

        const uint16_t udpLen = (uint16_t)(sizeof(UdpHdr) + sizeof(DlxpHdr) + payLen);
        const uint16_t ipLen = (uint16_t)(sizeof(IpHdr) + udpLen);
        h->ip.vihl = 0x45;
        h->ip.tos = 0;
        h->ip.tot_len = htons(ipLen);
        h->ip.id = htons((uint16_t)(round + fragIdx));
        h->ip.frag_off = htons(0x4000);
        h->ip.ttl = 64;
        h->ip.proto = 17;
        h->ip.check = 0;
        h->ip.saddr = peers[myHost].ip;
        h->ip.daddr = peers[dstHost].ip;
        h->ip.check = ipChecksum(&h->ip, sizeof(IpHdr));

        h->udp.sport = htons(udpPort);
        h->udp.dport = htons(udpPort);
        h->udp.len = htons(udpLen);
        h->udp.check = 0;

        h->dl.magic = MAGIC;
        h->dl.round = round;
        h->dl.srcHost = myHost;
        h->dl.fragIdx = fragIdx;
        h->dl.totalFrags = totalFrags;
        h->dl.payloadLen = payLen;

        if (payLen > 0u && payload != nullptr)
            std::memcpy(frame + sizeof(FullHdr), payload, payLen);
    }

    void sendBufferToPeer(uint16_t peer, uint32_t round, const uint8_t *src, uint32_t bytes) {
        const uint16_t nFrags = (uint16_t)((bytes + maxPayload - 1u) / maxPayload);
        for (uint16_t f = 0; f < nFrags; f++) {
            const uint32_t off = (uint32_t)f * maxPayload;
            const uint16_t len = (uint16_t)std::min<uint32_t>(maxPayload, bytes - off);
            uint64_t addr = allocTxFrame();
            buildPacket(umem + addr, peer, round, f, nFrags, src + off, len);
            queueTx(addr, (uint32_t)(sizeof(FullHdr) + len));
        }
        flushTx();
    }

    // Performs 1-step all-to-all exchange across all nHosts leaders.
    // Returns pointers to all nHosts buffers in outHostPtrs[0..nHosts-1] (valid until next call).
    bool exchangeAll2All(const uint8_t *mySrc, uint32_t msgBytes, const uint8_t **outHostPtrs, int timeoutMs = 0) {
        curRound++;
        const uint32_t r = curRound;
        const uint32_t curS = r & 1u;
        const uint32_t nxtS = (r + 1u) & 1u;
        const uint16_t nFrags = (uint16_t)((msgBytes + maxPayload - 1u) / maxPayload);
        const uint32_t need = (uint32_t)(nHosts - 1u) * nFrags;

        // Ensure RX buffers & TX history are sized
        if (txHist[curS].size() < msgBytes) txHist[curS].resize(msgBytes);
        std::memcpy(txHist[curS].data(), mySrc, msgBytes);
        txHistBytes[curS] = msgBytes;
        txHistRound[curS] = r;

        for (uint16_t h = 0; h < nHosts; h++) {
            if (h == myHost) continue;
            if (rxBuf[0][h].size() < msgBytes) rxBuf[0][h].resize(msgBytes);
            if (rxBuf[1][h].size() < msgBytes) rxBuf[1][h].resize(msgBytes);
        }

        // Send interleaved across peers per fragment to avoid switch microbursts
        for (uint16_t f = 0; f < nFrags; f++) {
            const uint32_t off = (uint32_t)f * maxPayload;
            const uint16_t len = (uint16_t)std::min<uint32_t>(maxPayload, msgBytes - off);
            for (uint16_t k = 1u; k < nHosts; k++) {
                uint16_t peer = (uint16_t)((myHost + k) % nHosts);
                uint64_t addr = allocTxFrame();
                buildPacket(umem + addr, peer, r, f, nFrags, mySrc + off, len);
                queueTx(addr, (uint32_t)(sizeof(FullHdr) + len));
            }
        }
        flushTx();

        auto startTime = std::chrono::steady_clock::now();
        auto lastProgress = startTime;

        while (seenCount[curS] < need) {
            reclaimTx();
            uint32_t prod = __atomic_load_n(rx_prod, __ATOMIC_ACQUIRE);
            uint32_t nRx = prod - rx_cached_cons;
            if (nRx > 0u) {
                for (uint32_t i = 0; i < nRx; i++) {
                    const struct xdp_desc &d = rx_ring[rx_cached_cons & RING_MASK];
                    rx_cached_cons++;
                    if (d.len >= sizeof(FullHdr)) {
                        const FullHdr *h = (const FullHdr *)(umem + d.addr);
                        if (h->dl.magic == MAGIC && h->dl.srcHost < nHosts && h->dl.srcHost != myHost) {
                            const uint16_t sh = h->dl.srcHost;
                            const uint16_t fi = h->dl.fragIdx;
                            if (h->dl.round == r) {
                                if (fi == FRAG_NACK) {
                                    sendBufferToPeer(sh, r, txHist[curS].data(), txHistBytes[curS]);
                                } else if (fi < nFrags && !seen[curS][sh][fi]) {
                                    const uint32_t off = (uint32_t)fi * maxPayload;
                                    if (off + h->dl.payloadLen <= rxBuf[curS][sh].size()) {
                                        std::memcpy(rxBuf[curS][sh].data() + off, umem + d.addr + sizeof(FullHdr), h->dl.payloadLen);
                                        seen[curS][sh][fi] = 1u;
                                        seenCount[curS]++;
                                        peerSeenCount[curS][sh]++;
                                        lastProgress = std::chrono::steady_clock::now();
                                    }
                                }
                            } else if (h->dl.round == r + 1u) {
                                if (fi < MAX_FRAGS && !seen[nxtS][sh][fi]) {
                                    const uint32_t off = (uint32_t)fi * maxPayload;
                                    if (off + h->dl.payloadLen > rxBuf[nxtS][sh].size())
                                        rxBuf[nxtS][sh].resize(off + h->dl.payloadLen);
                                    std::memcpy(rxBuf[nxtS][sh].data() + off, umem + d.addr + sizeof(FullHdr), h->dl.payloadLen);
                                    seen[nxtS][sh][fi] = 1u;
                                    seenCount[nxtS]++;
                                    peerSeenCount[nxtS][sh]++;
                                }
                            } else if (r > 1u && h->dl.round == r - 1u && (fi == FRAG_NACK || fi == 0u)) {
                                const uint32_t prvS = (r - 1u) & 1u;
                                if (txHistRound[prvS] == r - 1u && txHistBytes[prvS] > 0u)
                                    sendBufferToPeer(sh, r - 1u, txHist[prvS].data(), txHistBytes[prvS]);
                            }
                        }
                    }
                    fq_ring[fq_cached_prod & RING_MASK] = d.addr;
                    fq_cached_prod++;
                }
                __atomic_store_n(rx_cons, rx_cached_cons, __ATOMIC_RELEASE);
                __atomic_store_n(fq_prod, fq_cached_prod, __ATOMIC_RELEASE);
                if (__atomic_load_n(fq_flags, __ATOMIC_ACQUIRE) & XDP_RING_NEED_WAKEUP)
                    recvfrom(xsk_fd, nullptr, 0, MSG_DONTWAIT, nullptr, 0);
            } else {
                // Direct NAPI busy poll
                recvfrom(xsk_fd, nullptr, 0, MSG_DONTWAIT, nullptr, 0);
                auto now = std::chrono::steady_clock::now();
                auto us = std::chrono::duration_cast<std::chrono::microseconds>(now - lastProgress).count();
                if (us > 5000) {
                    totalRetransmits++;
                    for (uint16_t p = 0; p < nHosts; p++) {
                        if (p == myHost || peerSeenCount[curS][p] >= nFrags) continue;
                        // Send lightweight 1-packet NACK to peer p (peer responds with missing round r data once it arrives)
                        uint64_t na = allocTxFrame();
                        buildPacket(umem + na, p, r, FRAG_NACK, nFrags, nullptr, 0u);
                        queueTx(na, (uint32_t)sizeof(FullHdr));
                    }
                    flushTx();
                    lastProgress = now;
                }
                if (timeoutMs > 0) {
                    auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(now - startTime).count();
                    if (ms >= timeoutMs) return false;
                }
            }
        }

        for (uint16_t h = 0; h < nHosts; h++)
            outHostPtrs[h] = (h == myHost) ? mySrc : rxBuf[curS][h].data();

        // Reset current slot's seen tracking for reuse in round r + 2
        for (uint16_t h = 0; h < nHosts; h++) {
            if (h == myHost) continue;
            std::memset(seen[curS][h], 0, nFrags);
            peerSeenCount[curS][h] = 0u;
        }
        seenCount[curS] = 0u;
        return true;
    }

    void cleanup() {
        if (link_fd >= 0) { close(link_fd); link_fd = -1; }
        attached = false;
        if (xsk_fd >= 0) { close(xsk_fd); xsk_fd = -1; }
        if (prog_fd >= 0) { close(prog_fd); prog_fd = -1; }
        if (map_fd >= 0) { close(map_fd); map_fd = -1; }
        if (fq_map && fq_map != MAP_FAILED) { munmap(fq_map, fq_sz); fq_map = nullptr; }
        if (cq_map && cq_map != MAP_FAILED) { munmap(cq_map, cq_sz); cq_map = nullptr; }
        if (rx_map && rx_map != MAP_FAILED) { munmap(rx_map, rx_sz); rx_map = nullptr; }
        if (tx_map && tx_map != MAP_FAILED) { munmap(tx_map, tx_sz); tx_map = nullptr; }
        if (umem) { munmap(umem, umem_sz); umem = nullptr; }
    }
};

#else

class NnXdpTransport {
public:
    bool canHandle(NnSize) const { return false; }
};

#endif
#endif
