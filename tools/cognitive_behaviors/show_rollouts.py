"""Print a few raw eval rollouts of one run (default: the base model = R01 step 0) as markdown.

Reads <RUN>_*.zip (evaluation/step-N/<task>/shard-*.jsonl) and EVAL_QUESTIONS.jsonl from --rollouts.
Picks responses by --pick (right / wrong / long / truncated / random), prints question, gold answer,
correctness, token count, truncation flag, and the response (head + tail if longer than --max-chars).

Usage (server):
  python tools/cognitive_behaviors/show_rollouts.py \
      --rollouts /mnt/L202500431/hyy_rollouts/PEFT-Rollouts-20261123 \
      --task aime24 --n 4 --pick right,wrong,truncated,random --out base_rollouts.md
"""
import argparse
import glob
import json
import os
import random
import re
import sys
import zipfile


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rollouts", required=True, help="dir with <RUN>_*.zip and EVAL_QUESTIONS.jsonl")
    ap.add_argument("--run", default="R01", help="run id = zip name prefix (R01 step 0 is the base model)")
    ap.add_argument("--step", type=int, default=0)
    ap.add_argument("--task", default="aime24", help="aime24 | math500 | ...")
    ap.add_argument("--n", type=int, default=4, help="responses per --pick category")
    ap.add_argument("--pick", default="right,wrong,truncated,random")
    ap.add_argument("--max-chars", type=int, default=6000, help="show head+tail when a response is longer")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="", help="also write the markdown here")
    args = ap.parse_args()

    q = {}
    for l in open(os.path.join(args.rollouts, "EVAL_QUESTIONS.jsonl"), encoding="utf-8"):
        d = json.loads(l)
        q[(d["task"], str(d["example_id"]))] = d

    zips = sorted(glob.glob(os.path.join(args.rollouts, f"{args.run}_*.zip")))
    if not zips:
        sys.exit(f"no {args.run}_*.zip in {args.rollouts}")
    rows = []
    for zp in zips:
        z = zipfile.ZipFile(zp)
        for n in z.namelist():
            m = re.match(r"evaluation/step-(\d+)/(\w+)/shard-\d+\.jsonl$", n)
            if not m or int(m.group(1)) != args.step or m.group(2) != args.task:
                continue
            for l in z.open(n):
                rows.append(json.loads(l))
    if not rows:
        sys.exit(f"no rows for run={args.run} step={args.step} task={args.task}")

    rng = random.Random(args.seed)
    pools = {
        "right": [r for r in rows if int(r["correct"]) and not r.get("truncated")],
        "wrong": [r for r in rows if not int(r["correct"]) and not r.get("truncated")],
        "truncated": [r for r in rows if r.get("truncated")],
        "long": sorted(rows, key=lambda r: -r["output_tokens"])[: 10 * args.n],
        "random": rows,
    }
    out = [f"# {args.run} step {args.step} {args.task}: {len(rows)} responses, "
           f"acc {sum(int(r['correct']) for r in rows) / len(rows):.3f}, "
           f"mean tokens {sum(r['output_tokens'] for r in rows) / len(rows):.0f}, "
           f"truncated {sum(bool(r.get('truncated')) for r in rows) / len(rows):.3f}\n"]
    for cat in args.pick.split(","):
        pool = pools.get(cat, [])
        out.append(f"\n## {cat}  (pool {len(pool)})\n")
        for r in rng.sample(pool, min(args.n, len(pool))):
            meta = q.get((args.task, str(r["example_id"])), {})
            question = next((meta[k] for k in ("question", "problem", "prompt") if k in meta), "(question text not in EVAL_QUESTIONS)")
            t = r["response"] or ""
            if len(t) > args.max_chars:
                h = args.max_chars // 2
                t = t[:h] + f"\n\n...[{len(t) - args.max_chars} chars omitted]...\n\n" + t[-h:]
            out.append(f"### example {r['example_id']} rep {r.get('repetition', 0)} | gold {meta.get('answer')} | "
                       f"correct {int(r['correct'])} | tokens {r['output_tokens']} | truncated {bool(r.get('truncated'))}\n")
            out.append(f"**Question:** {question}\n")
            out.append(f"**Response:**\n\n{t}\n")
    text = "\n".join(out)
    print(text)
    if args.out:
        open(args.out, "w", encoding="utf-8").write(text)


if __name__ == "__main__":
    main()
