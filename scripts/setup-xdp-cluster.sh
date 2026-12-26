#!/bin/bash
set -euo pipefail
MODE="${1:-on}"
SRC_DIR=/home/nenad/llm/src/distributed-llama
SSH_OPTS="-n -i /root/.ssh/cluster -o BatchMode=yes -o StrictHostKeyChecking=no -o ConnectTimeout=5"

run_node() {
    local ip="$1"; shift
    if [ "$ip" = "local" ]; then
        sudo -n bash -c "$*" < /dev/null
    else
        sudo -n ssh $SSH_OPTS root@$ip "$*"
    fi
}

PIN_IRQS_CMD='python3 -c "import os; [open(f\"/proc/irq/{l.split()[0].rstrip(chr(58))}/smp_affinity_list\",\"w\").write(\"20\" if l.split()[-1].endswith(\"-15\") else \"20-21\") for l in open(\"/proc/interrupts\") if (\"ens3f0\" in l or \"cluster0\" in l) and os.path.exists(f\"/proc/irq/{l.split()[0].rstrip(chr(58))}/smp_affinity_list\")]" 2>/dev/null || true'

if [ "$MODE" = "off" ] || [ "$MODE" = "--off" ]; then
    echo "Restoring standard TCP config (MTU 9000, 63 queues, rx-usecs 1)..."
    for entry in "local:ens3f0:10.10.0.1" "192.168.88.111:cluster0:10.10.0.2" "192.168.88.121:cluster0:10.10.0.3" "192.168.88.131:cluster0:10.10.0.4"; do
        IFS=: read ip dev cip <<< "$entry"
        run_node "$ip" "ip link set $dev xdp off 2>/dev/null || true; \
            for r in \$(ethtool -n $dev 2>/dev/null | awk '/Filter:/{print \$2}'); do ethtool -N $dev delete \$r 2>/dev/null || true; done; \
            ethtool -K $dev ntuple off 2>/dev/null || true; \
            ethtool -X $dev default 2>/dev/null || true; \
            ethtool -L $dev combined 63 2>/dev/null || true; \
            ethtool -C $dev rx-usecs 1 2>/dev/null || true; \
            ip link set $dev mtu 9000; \
            $PIN_IRQS_CMD"
    done
    echo "Done."
    exit 0
fi

echo "Installing dllama & dllama-api to /usr/local/bin with AF_XDP capabilities..."
for bin in dllama dllama-api; do
    sudo -n cp "$SRC_DIR/$bin" "/usr/local/bin/$bin"
    sudo -n chmod 755 "/usr/local/bin/$bin"
    sudo -n setcap cap_net_raw,cap_net_admin,cap_bpf,cap_perfmon,cap_ipc_lock=ep "/usr/local/bin/$bin"
done
for ip in 192.168.88.111 192.168.88.121 192.168.88.131; do
    sudo -n scp -q -i /root/.ssh/cluster -o BatchMode=yes -o StrictHostKeyChecking=no "$SRC_DIR/dllama" root@$ip:/usr/local/bin/dllama
    sudo -n ssh $SSH_OPTS root@$ip "chmod 755 /usr/local/bin/dllama && setcap cap_net_raw,cap_net_admin,cap_bpf,cap_perfmon,cap_ipc_lock=ep /usr/local/bin/dllama"
done

echo "Configuring ixgbe: queues 0..14 for Linux TCP/NFS, dedicated queue 15 for AF_XDP UDP:19998 (MTU 3000, rx-usecs 0, IRQs pinned to 20-21)..."
for entry in "local:ens3f0:10.10.0.1" "192.168.88.111:cluster0:10.10.0.2" "192.168.88.121:cluster0:10.10.0.3" "192.168.88.131:cluster0:10.10.0.4"; do
    IFS=: read ip dev cip <<< "$entry"
    run_node "$ip" "ip link set $dev xdp off 2>/dev/null || true; \
        for r in \$(ethtool -n $dev 2>/dev/null | awk '/Filter:/{print \$2}'); do ethtool -N $dev delete \$r 2>/dev/null || true; done; \
        ip link set $dev mtu 3000 && \
        ethtool -L $dev combined 16 && \
        ethtool -X $dev equal 15 && \
        ethtool -K $dev ntuple on && \
        ethtool -N $dev flow-type udp4 dst-ip $cip dst-port 19998 action 15 >/dev/null && \
        ethtool -A $dev rx off tx off 2>/dev/null || true; \
        ethtool -C $dev rx-usecs 0 2>/dev/null || true; \
        $PIN_IRQS_CMD"
done
sleep 3
echo "Mounting /dev/hugepages1g (1 GB hugetlbfs) and sizing /dev/shm for persistent weight & Engram cache..."
for entry in "local:160G" "192.168.88.111:96G" "192.168.88.121:180G" "192.168.88.131:96G"; do
    IFS=: read ip sz <<< "$entry"
    run_node "$ip" "mkdir -p /dev/hugepages1g && (mountpoint -q /dev/hugepages1g || mount -t hugetlbfs -o pagesize=1G,mode=1777 none /dev/hugepages1g) && mount -o remount,size=$sz /dev/shm"
done
echo "AF_XDP dedicated-queue-15 setup complete. Launch with: DLLAMA_XDP_IFACE=auto bash scripts/launch-dsv41-cluster.sh"
