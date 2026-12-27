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
MODEL_PATH="${DLLAMA_QWEN35_MODEL:-$M/dllama_model_qwen35_397b_uncensored_q40_q80.m}"
TOK_PATH="${DLLAMA_QWEN35_TOKENIZER:-$M/dllama_tokenizer_qwen35_397b.t}"
if [ ! -f "$MODEL_PATH" ]; then
  echo "ERROR: Converted Qwen3.5-397B model not found at $MODEL_PATH"
  echo "Convert first with:"
  echo "  ~/llm/venv-convert/bin/python3 $D/converter/convert-model-qwen35-moe-gguf.py \\"
  echo "    $M/Qwen3.5-397B-A17B-Uncensored-GGUF/Qwen3.5-397B-A17B-Opus-4.6-Reasoning-Uncensored-Q8_0.gguf \\"
  echo "    $MODEL_PATH"
  exit 1
fi

J=$(squeue -h -n llm-dl -o %i | head -1)
echo "Using Slurm job $J"

for h in hpc-a hpc-b hpc-c hpc-d; do
  srun --overlap --jobid=$J -w $h bash -c "pkill -x dllama 2>/dev/null || true; pkill -x dllama-api 2>/dev/null || true" < /dev/null
done
sleep 2

echo "1" > /tmp/sync_q4.txt
export DLLAMA_TOPK_LOGITS=64
export DLLAMA_HUGEPAGE_1GB=1
export DLLAMA_WEIGHT_CACHE="${DLLAMA_WEIGHT_CACHE:-1}"
export DLLAMA_SYNC_Q4_FILE=/tmp/sync_q4.txt

ip(){ case $1 in a) echo 10.10.0.1;; b) echo 10.10.0.2;; c) echo 10.10.0.3;; d) echo 10.10.0.4;; esac; }
WORKERS="a:1:20 b:0:20 b:1:20 c:0:20 c:1:20 d:0:20 d:1:20"
W=""
P=9990
rm -f /tmp/qwen35_w_*.log /tmp/qwen35_api.log

for w in $WORKERS; do
  IFS=: read h m t <<< "$w"
  P=$((P+1))
  if [ "$m" = "0" ]; then PIN="0-19"; else PIN="22-41"; fi
  nohup srun --overlap --jobid=$J -w hpc-$h --export=ALL,DLLAMA_PIN=$PIN \
    sh -c 'renice -n -10 -p $$ >/dev/null 2>&1 || true; exec "$@"' _ \
    numactl --physcpubind=$PIN --membind=$m \
    $BIN_DIR/dllama worker --port $P --nthreads $t \
    > /tmp/qwen35_w_${h}_${m}.log 2>&1 < /dev/null &
  W="$W $(ip $h):$P"
done

sleep 3
echo "Started 7 workers:$W"
nohup srun --overlap --jobid=$J -w hpc-a --export=ALL,DLLAMA_PIN=0-19 \
  sh -c 'renice -n -10 -p $$ >/dev/null 2>&1 || true; exec "$@"' _ \
  numactl --physcpubind=0-19 --membind=0 \
  $BIN_DIR/dllama-api \
  --model "$MODEL_PATH" \
  --tokenizer "$TOK_PATH" \
  --buffer-float-type q80 \
  --nthreads 20 \
  --max-seq-len 131072 \
  --temperature 0.95 --topp 1.0 --minp 0.05 --presence-penalty 0.30 \
  --chat-template chatml-thinking \
  --host 0.0.0.0 --port 9999 \
  --workers $W \
  > /tmp/qwen35_api.log 2>&1 < /dev/null &
echo "Started Qwen3.5-397B-A17B dllama-api root PID $!"
