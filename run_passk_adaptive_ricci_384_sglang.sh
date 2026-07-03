#!/bin/bash
set -euo pipefail
set -x
cd /root/specralog
export PYTHONPATH="/root/specralog/.pydeps/hfhub_only:/root/specralog${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-5}
export NO_PROXY=127.0.0.1,localhost
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY

MODEL_DIR="outputs/eval_models/r2_extra_adaptive_ricci_384_step384"
CKPT_DIR="outputs/r2_extra_adaptive_ricci_384_seed123/global_step_384/actor"
OUT="outputs/passk_eval/r2_extra_adaptive_ricci_384_step384_test_k128_sglang.jsonl"
PORT=${PORT:-31008}

if [ ! -f "$MODEL_DIR/config.json" ]; then
  python -m verl.model_merger merge \
    --backend fsdp \
    --local_dir "$CKPT_DIR" \
    --target_dir "$MODEL_DIR" \
    --trust-remote-code
fi

python -m sglang.launch_server \
  --model-path "$MODEL_DIR" \
  --tokenizer-path "$MODEL_DIR" \
  --host 127.0.0.1 \
  --port "$PORT" \
  --tp-size 1 \
  --trust-remote-code \
  --dtype bfloat16 \
  --context-length 1536 \
  --mem-fraction-static 0.88 \
  --max-running-requests 32 \
  --max-total-tokens 90000 \
  --disable-radix-cache \
  > outputs/passk_eval/sglang_adaptive_ricci_384_server.log 2>&1 &
SERVER_PID=$!
trap 'kill $SERVER_PID 2>/dev/null || true' EXIT

python - <<PY2
import requests, time, sys
url = 'http://127.0.0.1:' + str($PORT) + '/v1/models'
for i in range(180):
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
  --base-url "http://127.0.0.1:$PORT" \
  --model "$MODEL_DIR" \
  --output "$OUT" \
  --max-k 128 \
  --n 8 \
  --concurrency 4 \
  --max-tokens 1024 \
  --temperature 1.0 \
  --top-p 1.0
