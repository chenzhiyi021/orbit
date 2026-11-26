"""Count the four cognitive behaviors of Gandhi et al. (2025) in sampled rollouts.

Prompts: tools/cognitive_behaviors/prompts/*_v0.txt, taken verbatim from
https://github.com/kanishkg/cognitive-behaviors (pretraining_analysis/prompts, Apache-2.0).
As in the paper's math pipeline: one user message per behavior, chat template, temperature 0,
max 1024 new tokens, count parsed from <count>N</count>; default judge Qwen2.5-32B-Instruct.

Difference from the paper: the paper truncated documents to 3072 tokens. Our responses are
up to 32k tokens and the verification we care about often sits at the end, so each response
is split into chunks of --chunk-tokens and the counts are summed over chunks.

Resumable: lines already in OUT are skipped.

Usage:
  python tools/cognitive_behaviors/judge.py SAMPLES.jsonl OUT.jsonl \
      --model /mnt/L202500431/models/Qwen2.5-32B-Instruct --tp 2 [--backend sglang|vllm]
"""
import argparse
import collections
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
BEHAVIORS = ["verification", "backtracking", "subgoal_setting", "backward_chaining"]
COUNT = re.compile(r"<count>\s*(\d+)\s*</count>")


def load_prompts():
    return {b: open(os.path.join(HERE, "prompts", f"{b}_v0.txt"), encoding="utf-8").read() for b in BEHAVIORS}


def parse(text):
    m = COUNT.findall(text)
    return int(m[-1]) if m else None


class Judge:
    def __init__(self, args):
        self.backend = args.backend
        if args.backend == "sglang":
            import sglang as sgl
            self.llm = sgl.Engine(model_path=args.model, tp_size=args.tp, context_length=args.context_len,
                                  mem_fraction_static=args.mem_fraction)
        else:
            from vllm import LLM
            self.llm = LLM(model=args.model, tensor_parallel_size=args.tp, max_model_len=args.context_len,
                           gpu_memory_utilization=args.mem_fraction, enable_prefix_caching=True)
        self.max_new = args.max_new_tokens

    def generate(self, prompts):
        if self.backend == "sglang":
            outs = self.llm.generate(prompts, {"temperature": 0, "max_new_tokens": self.max_new})
            return [o["text"] for o in outs]
        from vllm import SamplingParams
        outs = self.llm.generate(prompts, SamplingParams(temperature=0, max_tokens=self.max_new))
        return [o.outputs[0].text for o in outs]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("samples")
    ap.add_argument("out")
    ap.add_argument("--model", default="/mnt/L202500431/models/Qwen2.5-32B-Instruct")
    ap.add_argument("--backend", default="sglang", choices=["sglang", "vllm"])
    ap.add_argument("--tp", type=int, default=2)
    ap.add_argument("--chunk-tokens", type=int, default=6000)
    ap.add_argument("--context-len", type=int, default=8192)
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--mem-fraction", type=float, default=0.85)
    ap.add_argument("--batch", type=int, default=64, help="responses per generate call (x chunks x 4 prompts)")
    ap.add_argument("--limit", type=int, default=0, help="only judge the first N samples (smoke test)")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    args = ap.parse_args()

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model)
    prompts = load_prompts()
    samples = [json.loads(l) for l in open(args.samples, encoding="utf-8")]
    key = lambda s: f"{s['run']}|{s['task']}|{s['step']}|{s['example_id']}|{s.get('_i', 0)}"
    seen = collections.Counter()
    for s in samples:  # disambiguate repeated (run, task, step, example) samples
        k = f"{s['run']}|{s['task']}|{s['step']}|{s['example_id']}"
        s["_i"] = seen[k]
        seen[k] += 1
    if args.limit:
        samples = samples[: args.limit]
    if args.num_shards > 1:  # data parallel: run one process per GPU group, then cat the outputs
        samples = samples[args.shard:: args.num_shards]
    done = set()
    if os.path.exists(args.out):
        done = {json.loads(l)["key"] for l in open(args.out, encoding="utf-8")}
    todo = [s for s in samples if key(s) not in done]
    print(f"{len(samples)} samples, {len(done)} done, {len(todo)} to judge", flush=True)
    judge = Judge(args)

    with open(args.out, "a", encoding="utf-8") as fo:
        for b0 in range(0, len(todo), args.batch):
            batch = todo[b0: b0 + args.batch]
            jobs = []  # (sample index in batch, chunk index, behavior, prompt)
            for i, s in enumerate(batch):
                ids = tok(s["response"], add_special_tokens=False)["input_ids"]
                chunks = [tok.decode(ids[c: c + args.chunk_tokens]) for c in range(0, max(1, len(ids)), args.chunk_tokens)]
                for ci, ch in enumerate(chunks):
                    for b in BEHAVIORS:
                        msg = prompts[b].replace("{response}", ch)
                        p = tok.apply_chat_template([{"role": "user", "content": msg}], tokenize=False, add_generation_prompt=True)
                        jobs.append((i, ci, b, p))
            texts = judge.generate([j[3] for j in jobs])
            per = [{b: [] for b in BEHAVIORS} for _ in batch]
            raw = [{b: [] for b in BEHAVIORS} for _ in batch]
            for (i, ci, b, _), t in zip(jobs, texts):
                per[i][b].append(parse(t))
                raw[i][b].append(t)
            for i, s in enumerate(batch):
                rec = {k: s[k] for k in ("run", "step", "task", "example_id", "correct", "output_tokens", "truncated")}
                rec["key"] = key(s)
                rec["n_chunks"] = len(per[i][BEHAVIORS[0]])
                for b in BEHAVIORS:
                    vals = per[i][b]
                    rec[b] = sum(v for v in vals if v is not None)
                    rec[b + "_parse_fail"] = sum(v is None for v in vals)
                rec["raw"] = raw[i]
                fo.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fo.flush()
            print(f"judged {min(b0 + args.batch, len(todo))}/{len(todo)}", flush=True)


if __name__ == "__main__":
    main()
