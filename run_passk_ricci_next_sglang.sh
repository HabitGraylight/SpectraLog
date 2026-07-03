#!/bin/bash
set -euo pipefail
set -x

cd /root/specralog
export PYTHONPATH="/root/specralog/.pydeps/hfhub_only:/root/specralog${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-5}
export NO_PROXY=127.0.0.1,localhost
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY

mkdir -p outputs/passk_eval outputs/eval_models

run_passk() {
  local run_tag="$1"
  local port="$2"
  local ckpt_dir="outputs/${run_tag}/global_step_384/actor"
  local model_dir="outputs/eval_models/${run_tag}_step384"
  local out="outputs/passk_eval/${run_tag}_step384_test_k128_sglang.jsonl"
  local server_log="outputs/passk_eval/sglang_${run_tag}_server.log"

  if [ ! -f "$model_dir/config.json" ]; then
    python -m verl.model_merger merge \
      --backend fsdp \
      --local_dir "$ckpt_dir" \
      --target_dir "$model_dir" \
      --trust-remote-code
  fi

  python -m sglang.launch_server \
    --model-path "$model_dir" \
    --tokenizer-path "$model_dir" \
    --host 127.0.0.1 \
    --port "$port" \
    --tp-size 1 \
    --trust-remote-code \
    --dtype bfloat16 \
    --context-length 1536 \
    --mem-fraction-static 0.88 \
    --max-running-requests 32 \
    --max-total-tokens 90000 \
    --disable-radix-cache \
    > "$server_log" 2>&1 &
  SERVER_PID=$!

  cleanup() {
    kill "$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
  }
  trap cleanup EXIT

  python - <<PY2
import requests, time, sys
url = 'http://127.0.0.1:' + str($port) + '/v1/models'
for _ in range(180):
    try:
        r = requests.get(url, timeout=5)
        if r.status_code == 200:
            print('server ready')
            sys.exit(0)
    except Exception:
        pass
    time.sleep(5)
print('server not ready', file=sys.stderr)
sys.exit(1)
PY2

  python tools/eval_gsm8k_passk_sglang.py \
    --base-url "http://127.0.0.1:$port" \
    --model "$model_dir" \
    --output "$out" \
    --max-k 128 \
    --n 8 \
    --concurrency 4 \
    --max-tokens 1024 \
    --temperature 1.0 \
    --top-p 1.0

  cleanup
  trap - EXIT
}

run_passk r2_ricci_bad_off_penalty_384_seed123 31021
run_passk r2_ricci_policy_scheduler_384_seed123 31022

