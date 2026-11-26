"""Sample eval responses from PEFT rollout zips for cognitive-behavior judging.

Each zip is named <RUN>_<desc>.zip and contains evaluation/step-<N>/<task>/shard-*.jsonl
with fields: example_id, correct, output_tokens, truncated, prediction, response.

Default sampling (per run, per kept step):
  aime24 : --aime-per-problem responses for every problem (30 problems)
  math500: --n-math problems, one response each (same problem ids at every step)

Usage:
  python tools/cognitive_behaviors/sample_rollouts.py OUT.jsonl ZIP [ZIP ...] \
      [--runs P01,T9,...] [--step-every 20] [--seed 0]
"""
import argparse
import collections
import json
import os
import random
import re
import zipfile

DEFAULT_RUNS = "P01,T9,R05,OPD-low,OPD-std,OPD-high,R11,E02,T7,E10,R01"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("zips", nargs="+")
    ap.add_argument("--runs", default=DEFAULT_RUNS, help="R01 is only used for its step-0 (base) eval")
    ap.add_argument("--step-every", type=int, default=20)
    ap.add_argument("--aime-per-problem", type=int, default=1)
    ap.add_argument("--n-math", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    runs = set(args.runs.split(","))
    rng = random.Random(args.seed)
    math_ids = None
    n_out = collections.Counter()
    with open(args.out, "w", encoding="utf-8") as fo:
        for zp in sorted(args.zips):
            rid = os.path.basename(zp).split("_")[0]
            if rid not in runs:
                continue
            z = zipfile.ZipFile(zp)
            files = collections.defaultdict(list)
            for n in z.namelist():
                m = re.match(r"evaluation/step-(\d+)/(\w+)/shard-\d+\.jsonl$", n)
                if m:
                    files[(int(m.group(1)), m.group(2))].append(n)
            for (step, task), names in sorted(files.items()):
                if rid == "R01" and step != 0:
                    continue  # base model only
                if step % args.step_every != 0 and not (rid == "R05" and step == 0):
                    continue
                recs = [json.loads(l) for n in names for l in z.open(n)]
                by_prob = collections.defaultdict(list)
                for r in recs:
                    by_prob[str(r["example_id"])].append(r)
                if task == "aime24":
                    picked = []
                    for pid in sorted(by_prob):
                        picked += rng.sample(by_prob[pid], min(args.aime_per_problem, len(by_prob[pid])))
                else:
                    if math_ids is None:
                        math_ids = sorted(rng.sample(sorted(by_prob), args.n_math))
                    picked = [rng.choice(by_prob[pid]) for pid in math_ids if pid in by_prob]
                for r in picked:
                    fo.write(json.dumps(dict(
                        run="base" if rid == "R01" else rid, step=step, task=task,
                        example_id=str(r["example_id"]), correct=int(r["correct"]),
                        output_tokens=r["output_tokens"], truncated=bool(r.get("truncated")),
                        response=r["response"]), ensure_ascii=False) + "\n")
                    n_out[(rid, task)] += 1
            print(f"{rid}: " + ", ".join(f"{t}={n_out[(rid, t)]}" for t in ("aime24", "math500")), flush=True)
    print("total", sum(n_out.values()))


if __name__ == "__main__":
    main()
