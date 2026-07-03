#!/usr/bin/env python3
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import re
import time
from pathlib import Path
from typing import Any

import pandas as pd
import requests
from tqdm import tqdm
from transformers import AutoTokenizer

from verl.utils.reward_score import gsm8k

K_VALUES = [1, 4, 16, 32, 64, 128]


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base-url', required=True)
    ap.add_argument('--model', required=True)
    ap.add_argument('--data', default='/root/data/gsm8k/test.parquet')
    ap.add_argument('--output', required=True)
    ap.add_argument('--max-samples', type=int, default=0)
    ap.add_argument('--max-k', type=int, default=128)
    ap.add_argument('--n', type=int, default=16)
    ap.add_argument('--concurrency', type=int, default=32)
    ap.add_argument('--max-tokens', type=int, default=1024)
    ap.add_argument('--temperature', type=float, default=1.0)
    ap.add_argument('--top-p', type=float, default=1.0)
    ap.add_argument('--timeout', type=int, default=600)
    return ap.parse_args()


def extract_messages(prompt_value: Any) -> list[dict[str, str]]:
    if hasattr(prompt_value, 'tolist'):
        prompt_value = prompt_value.tolist()
    return [{'role': str(x['role']), 'content': str(x['content'])} for x in prompt_value]


def ground_truth(row: Any) -> str:
    rm = row['reward_model']
    if isinstance(rm, dict) and 'ground_truth' in rm:
        return str(rm['ground_truth'])
    extra = row.get('extra_info', {})
    if isinstance(extra, dict) and 'answer' in extra:
        m = re.search(r'####\s*([-+]?\d+(?:\.\d+)?)', str(extra['answer']))
        if m:
            return m.group(1)
    return str(rm)


def load_done(path: Path) -> set[int]:
    done = set()
    if path.exists():
        for line in path.read_text().splitlines():
            try:
                obj = json.loads(line)
                done.add(int(obj['index']))
            except Exception:
                pass
    return done


def compute_summary(path: Path, k_values: list[int]) -> dict[str, Any]:
    total = 0
    hits = {k: 0 for k in k_values}
    total_correct = 0
    total_samples = 0
    if not path.exists():
        return {'total': 0, 'pass_at_k': {str(k): 0.0 for k in k_values}, 'hits': {str(k): 0 for k in k_values}}
    with path.open() as f:
        for line in f:
            obj = json.loads(line)
            correct = list(obj.get('correct', []))
            if len(correct) == 0:
                continue
            total += 1
            total_correct += int(sum(correct))
            total_samples += len(correct)
            for k in k_values:
                kk = min(k, len(correct))
                if any(correct[:kk]):
                    hits[k] += 1
    return {
        'total': total,
        'pass_at_k': {str(k): hits[k] / total if total else 0.0 for k in k_values},
        'hits': {str(k): hits[k] for k in k_values},
        'sample_accuracy': total_correct / total_samples if total_samples else 0.0,
        'total_generations': total_samples,
    }


def request_chunk(base_url: str, prompt: str, n: int, args) -> list[str]:
    payload = {
        'model': args.model,
        'prompt': prompt,
        'n': n,
        'max_tokens': args.max_tokens,
        'temperature': args.temperature,
        'top_p': args.top_p,
        'stream': False,
    }
    url = base_url.rstrip('/') + '/v1/completions'
    for attempt in range(4):
        try:
            r = requests.post(url, json=payload, timeout=args.timeout)
            r.raise_for_status()
            data = r.json()
            return [c.get('text', '') for c in data.get('choices', [])]
        except Exception:
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)
    raise RuntimeError('unreachable')


def main():
    args = parse_args()
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    summary_path = out.with_suffix('.summary.json')
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=False)
    df = pd.read_parquet(args.data)
    if args.max_samples and args.max_samples > 0:
        df = df.iloc[:args.max_samples].copy()
    done = load_done(out)
    rows = []
    for idx, row in df.iterrows():
        idx = int(idx)
        if idx in done:
            continue
        prompt = tokenizer.apply_chat_template(extract_messages(row['prompt']), tokenize=False, add_generation_prompt=True)
        rows.append((idx, prompt, ground_truth(row)))
    k_values = sorted(set([k for k in K_VALUES if k <= args.max_k] + [args.max_k]))

    def eval_one(item):
        idx, prompt, gt = item
        texts = []
        while len(texts) < args.max_k:
            texts.extend(request_chunk(args.base_url, prompt, min(args.n, args.max_k - len(texts)), args))
        texts = texts[:args.max_k]
        correct = [float(gsm8k.compute_score(t, gt, method='flexible', format_score=0.0, score=1.0)) > 0.5 for t in texts]
        return {'index': idx, 'ground_truth': gt, 'correct': correct, 'num_correct': int(sum(correct))}

    with out.open('a', buffering=1) as fout:
        with cf.ThreadPoolExecutor(max_workers=args.concurrency) as ex:
            futures = {ex.submit(eval_one, item): item[0] for item in rows}
            for fut in tqdm(cf.as_completed(futures), total=len(futures), desc='prompts'):
                obj = fut.result()
                fout.write(json.dumps(obj, ensure_ascii=False) + '\n')
                summary = compute_summary(out, k_values)
                summary.update({
                    'base_url': args.base_url,
                    'model': args.model,
                    'max_k': args.max_k,
                    'n': args.n,
                    'concurrency': args.concurrency,
                    'max_tokens': args.max_tokens,
                    'temperature': args.temperature,
                    'top_p': args.top_p,
                })
                summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps(compute_summary(out, k_values), indent=2))


if __name__ == '__main__':
    main()
