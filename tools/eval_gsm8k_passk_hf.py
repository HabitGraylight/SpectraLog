#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from verl.utils.reward_score import gsm8k

K_VALUES = [1, 4, 16, 32, 64, 128]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True)
    parser.add_argument('--data', default='/root/data/gsm8k/test.parquet')
    parser.add_argument('--output', required=True)
    parser.add_argument('--max-samples', type=int, default=0, help='0 means full dataset')
    parser.add_argument('--max-k', type=int, default=128)
    parser.add_argument('--batch-size', type=int, default=8, help='number of prompts per generation batch')
    parser.add_argument('--samples-per-prompt', type=int, default=8, help='num_return_sequences per prompt chunk')
    parser.add_argument('--max-new-tokens', type=int, default=1024)
    parser.add_argument('--temperature', type=float, default=1.0)
    parser.add_argument('--top-p', type=float, default=1.0)
    parser.add_argument('--seed', type=int, default=123)
    parser.add_argument('--dtype', default='bfloat16', choices=['float16', 'bfloat16', 'float32'])
    parser.add_argument('--store-text', action='store_true')
    return parser.parse_args()


def extract_messages(prompt_value: Any) -> list[dict[str, str]]:
    if hasattr(prompt_value, 'tolist'):
        prompt_value = prompt_value.tolist()
    messages = []
    for item in prompt_value:
        if isinstance(item, dict):
            messages.append({'role': str(item['role']), 'content': str(item['content'])})
        else:
            messages.append({'role': str(item.get('role')), 'content': str(item.get('content'))})
    return messages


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
    if not path.exists():
        return done
    with path.open() as f:
        for line in f:
            try:
                obj = json.loads(line)
            except Exception:
                continue
            if 'index' in obj:
                done.add(int(obj['index']))
    return done


def compute_summary(path: Path, k_values: list[int]) -> dict[str, Any]:
    total = 0
    hits = {k: 0 for k in k_values}
    with path.open() as f:
        for line in f:
            obj = json.loads(line)
            correct = list(obj.get('correct', []))
            if not correct:
                continue
            total += 1
            for k in k_values:
                kk = min(k, len(correct))
                if any(correct[:kk]):
                    hits[k] += 1
    return {
        'total': total,
        'pass_at_k': {str(k): (hits[k] / total if total else 0.0) for k in k_values},
        'hits': {str(k): hits[k] for k in k_values},
    }


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cuda.matmul.allow_tf32 = True

    dtype = {'float16': torch.float16, 'bfloat16': torch.bfloat16, 'float32': torch.float32}[args.dtype]
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    summary_path = output.with_suffix('.summary.json')

    df = pd.read_parquet(args.data)
    if args.max_samples and args.max_samples > 0:
        df = df.iloc[:args.max_samples].copy()

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = 'left'
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=dtype,
        device_map='auto',
        trust_remote_code=False,
    )
    model.eval()

    done = load_done(output)
    rows = [(int(i), row) for i, row in df.iterrows() if int(i) not in done]
    k_values = [k for k in K_VALUES if k <= args.max_k]
    if args.max_k not in k_values:
        k_values.append(args.max_k)
    k_values = sorted(set(k_values))

    with output.open('a', buffering=1) as fout:
        for start in tqdm(range(0, len(rows), args.batch_size), desc='prompts'):
            chunk = rows[start:start + args.batch_size]
            prompts = []
            gts = []
            indices = []
            for idx, row in chunk:
                messages = extract_messages(row['prompt'])
                text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                prompts.append(text)
                gts.append(ground_truth(row))
                indices.append(idx)

            correct_lists = [[] for _ in chunk]
            text_lists = [[] for _ in chunk]
            generated = 0
            while generated < args.max_k:
                nret = min(args.samples_per_prompt, args.max_k - generated)
                enc = tokenizer(prompts, return_tensors='pt', padding=True, truncation=True, max_length=512).to(model.device)
                with torch.inference_mode():
                    out = model.generate(
                        **enc,
                        do_sample=True,
                        temperature=args.temperature,
                        top_p=args.top_p,
                        num_return_sequences=nret,
                        max_new_tokens=args.max_new_tokens,
                        pad_token_id=tokenizer.pad_token_id,
                        eos_token_id=tokenizer.eos_token_id,
                    )
                prompt_len = enc['input_ids'].shape[1]
                decoded = tokenizer.batch_decode(out[:, prompt_len:], skip_special_tokens=True)
                for prompt_i in range(len(chunk)):
                    for j in range(nret):
                        text = decoded[prompt_i * nret + j]
                        score = gsm8k.compute_score(text, gts[prompt_i], method='flexible', format_score=0.0, score=1.0)
                        correct_lists[prompt_i].append(float(score) > 0.5)
                        if args.store_text:
                            text_lists[prompt_i].append(text)
                generated += nret

            for local_i, idx in enumerate(indices):
                obj = {
                    'index': idx,
                    'ground_truth': gts[local_i],
                    'correct': correct_lists[local_i],
                    'num_correct': int(sum(correct_lists[local_i])),
                }
                if args.store_text:
                    obj['responses'] = text_lists[local_i]
                fout.write(json.dumps(obj, ensure_ascii=False) + '\n')

            summary = compute_summary(output, k_values)
            summary.update({
                'model': args.model,
                'data': args.data,
                'max_k': args.max_k,
                'temperature': args.temperature,
                'top_p': args.top_p,
                'max_new_tokens': args.max_new_tokens,
                'batch_size': args.batch_size,
                'samples_per_prompt': args.samples_per_prompt,
            })
            summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + '\n')

    print(json.dumps(compute_summary(output, k_values), indent=2))


if __name__ == '__main__':
    main()
