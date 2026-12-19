"""Truncation and strict re-grading for thinking-mode evals written by run_evalchemy_math_eval.py.

completions.jsonl keeps only the response text (no finish_reason / token count), so truncation is
recovered from the text:
  unclosed   : no </think> in the output (thinking never finished)
  hit_cap    : re-tokenized output length >= --max-tokens - --margin (generation stopped at the cap)
It also re-grades every response two ways with Evalchemy's own helpers (lm_eval hendrycks_math):
  whole      : last \\boxed{} anywhere in the output (what the runner's evalchemy grader does)
  strict     : last \\boxed{} after </think>, unclosed = wrong (the T2.1 / Meeting 1214 rule)

Usage (server):
  python tools/cognitive_behaviors/thinking_trunc.py \
      --completions eval_results/<run>/<iter>/math_38k/math500/completions.jsonl \
      --tokenizer /mnt/L202500431/models/qwen3-1.7b --max-tokens 38912 \
      --evalchemy-root /mnt/L202500431/third_party/evalchemy --task math500
"""
import argparse
import json
import re
import statistics as st
from pathlib import Path

DATA = {
    "aime24": ("eval/chat_benchmarks/AIME24/data/aime24.json", "expected_answer"),
    "aime25": ("eval/chat_benchmarks/AIME25/data/aime25.json", "answer"),
    "amc23": ("eval/chat_benchmarks/AMC23/data/amc23.json", "answer"),
    "math500": ("eval/chat_benchmarks/MATH500/data/math500.jsonl", "answer"),
}


def load_gold(root, task):
    rel, ans_key = DATA[task]
    rows = [json.loads(l) for l in open(Path(root) / rel, encoding="utf-8") if l.strip()]
    # same id rule as run_evalchemy_math_eval.load_math_examples
    return {str(r.get("id", r.get("unique_id", i))): str(r[ans_key]) for i, r in enumerate(rows)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--completions", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--max-tokens", type=int, required=True, help="MAX_TOKENS_PER_CALL used for the eval")
    ap.add_argument("--margin", type=int, default=16, help="re-tokenization slack when testing the cap")
    ap.add_argument("--evalchemy-root", default="", help="for gold answers; skip re-grading if empty")
    ap.add_argument("--task", default="math500")
    args = ap.parse_args()

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    rows = [json.loads(l) for l in open(args.completions, encoding="utf-8") if l.strip()]
    ok = [r for r in rows if r.get("status") == "ok"]
    print(f"rows={len(rows)} ok={len(ok)} error={len(rows) - len(ok)}")

    grade = None
    if args.evalchemy_root:
        from lm_eval.tasks.hendrycks_math.utils import is_equiv, last_boxed_only_string, remove_boxed
        gold = load_gold(args.evalchemy_root, args.task)

        def extract(text):
            b = last_boxed_only_string(text)
            if b is None:
                return ""
            try:
                return remove_boxed(b)
            except Exception:
                return ""

        def grade(key, text):
            m = re.match(rf"{args.task}/(.+)/(\d+)$", key)
            g = gold.get(m.group(1)) if m else None
            return g is not None and bool(text) and is_equiv(extract(text), g)

    lens, recs = [], []
    texts = [r["output"] or "" for r in ok]
    enc = tok(texts, add_special_tokens=False)["input_ids"]
    for r, ids in zip(ok, enc):
        o = r["output"] or ""
        closed = "</think>" in o
        after = o.split("</think>", 1)[1] if closed else ""
        rec = dict(n=len(ids), closed=closed, hit=len(ids) >= args.max_tokens - args.margin,
                   box_after=bool(after) and "\\boxed" in after)
        if grade:
            rec["whole"] = grade(r["key"], o)
            rec["strict"] = closed and grade(r["key"], after)
        recs.append(rec)
        lens.append(len(ids))

    n = len(recs)
    pct = lambda c: f"{c} ({c / n:.2%})"
    unclosed = sum(not x["closed"] for x in recs)
    hit = sum(x["hit"] for x in recs)
    print(f"unclosed (no </think>)          : {pct(unclosed)}")
    print(f"hit the {args.max_tokens}-token cap         : {pct(hit)}")
    print(f"  unclosed AND hit cap           : {pct(sum((not x['closed']) and x['hit'] for x in recs))}")
    print(f"  unclosed but stopped early     : {pct(sum((not x['closed']) and not x['hit'] for x in recs))}")
    print(f"closed but no \\boxed after </think>: {pct(sum(x['closed'] and not x['box_after'] for x in recs))}")
    q = sorted(lens)
    print(f"tokens: mean={st.mean(lens):.0f} p50={q[n // 2]} p90={q[int(n * .9)]} max={q[-1]}; "
          f"mean among closed={st.mean([x['n'] for x in recs if x['closed']] or [0]):.0f}")
    if grade:
        w = sum(x["whole"] for x in recs) / n
        s = sum(x["strict"] for x in recs) / n
        diff = sum(x["whole"] != x["strict"] for x in recs)
        print(f"acc whole-output (evalchemy rule): {w:.4f}")
        print(f"acc strict after </think> (1214) : {s:.4f}   responses graded differently: {pct(diff)}")


if __name__ == "__main__":
    main()
