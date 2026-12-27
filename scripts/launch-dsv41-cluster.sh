#!/bin/bash
set -euo pipefail
D=/home/nenad/llm/src/distributed-llama
BIN_DIR="$D"
export DLLAMA_XDP_IFACE="${DLLAMA_XDP_IFACE:-auto}"
if [ "${DLLAMA_XDP_IFACE}" != "0" ] && [ -x /usr/local/bin/dllama ]; then
  BIN_DIR=/usr/local/bin
  export DLLAMA_XDP_QUEUE="${DLLAMA_XDP_QUEUE:-15}"
fi
M=/home/nenad/llm/models
J=$(squeue -h -n llm-dl -o %i | head -1)
echo "Using Slurm job $J"

for h in hpc-a hpc-b hpc-c hpc-d; do
  srun --overlap --jobid=$J -w $h bash -c "pkill -x dllama 2>/dev/null || true; pkill -x dllama-api 2>/dev/null || true" < /dev/null
done
sleep 2

echo "auto" > /tmp/dspark_conf.txt
echo "8" > /tmp/suffix_max.txt
echo "force2" > /tmp/tree_mode.txt
echo "1.0 6" > /tmp/moe_topp.txt
echo "140" > /tmp/yoco_keep.txt
echo "14" > /tmp/moe_spec_budget.txt
echo "4" > /tmp/dsa_refresh.txt
echo "1" > /tmp/sync_q4.txt
export DLLAMA_ENGRAM_RAM=1,4,5,1,4,5
export DLLAMA_ROUTER_Q80=1
export DLLAMA_DENSE_Q4=q40_wqa
export DLLAMA_DSPARK_Q4=1
export DLLAMA_TOPK_LOGITS=64
export DLLAMA_HUGEPAGE_1GB=1
export DLLAMA_WEIGHT_CACHE="${DLLAMA_WEIGHT_CACHE:-1}"
export DLLAMA_KV_CACHE_SLOTS=8
export DLLAMA_DSA_MODEL=$M/dllama_dsa_dsv41_q80.m
export DLLAMA_DSPARK_MODEL=$M/dllama_dspark_dsv41_mxfp4_q80.m
export DLLAMA_ABLITERATE_EDIT="${DLLAMA_ABLITERATE_EDIT:-$M/dsv41_openuncensored_edit/edit.safetensors}"
export DLLAMA_DSPARK_CONF_FILE=/tmp/dspark_conf.txt
export DLLAMA_MOE_TOPP_FILE=/tmp/moe_topp.txt
export DLLAMA_YOCO_KEEP_FILE=/tmp/yoco_keep.txt
export DLLAMA_MOE_SPEC_BUDGET_FILE=/tmp/moe_spec_budget.txt
export DLLAMA_DSA_REFRESH_FILE=/tmp/dsa_refresh.txt
export DLLAMA_SYNC_Q4_FILE=/tmp/sync_q4.txt

ip(){ case $1 in a) echo 10.10.0.1;; b) echo 10.10.0.2;; c) echo 10.10.0.3;; d) echo 10.10.0.4;; esac; }
WORKERS="a:1:20 b:0:20 b:1:20 c:0:20 c:1:20 d:0:20 d:1:20"
W=""
P=9990
rm -f /tmp/dsv41_w_*.log /tmp/dsv41_api.log

for w in $WORKERS; do
  IFS=: read h m t <<< "$w"
  P=$((P+1))
  if [ "$m" = "0" ]; then PIN="0-19"; else PIN="22-41"; fi
  nohup srun --overlap --jobid=$J -w hpc-$h --export=ALL,DLLAMA_PIN=$PIN \
    sh -c 'renice -n -10 -p $$ >/dev/null 2>&1 || true; exec "$@"' _ \
    numactl --physcpubind=$PIN --membind=$m \
    $BIN_DIR/dllama worker --port $P --nthreads $t \
    > /tmp/dsv41_w_${h}_${m}.log 2>&1 < /dev/null &
  W="$W $(ip $h):$P"
done

sleep 3
echo "Started 7 workers:$W"
nohup srun --overlap --jobid=$J -w hpc-a --export=ALL,DLLAMA_PIN=0-19 \
  sh -c 'renice -n -10 -p $$ >/dev/null 2>&1 || true; exec "$@"' _ \
  numactl --physcpubind=0-19 --membind=0 \
  $BIN_DIR/dllama-api \
  --model $M/dllama_model_dsv41_flash_mxfp4_q80.m \
  --tokenizer $M/dllama_tokenizer_dsv41.t \
  --buffer-float-type q80 \
  --nthreads 20 \
  --max-seq-len 262144 \
  --temperature 1.0 --topp 0.95 \
  --spec-draft 5 \
  --host 0.0.0.0 --port 9999 \
  --workers $W \
  > /tmp/dsv41_api.log 2>&1 < /dev/null &
echo "Started full 40L DSA+DSpark dllama-api root PID $!"
