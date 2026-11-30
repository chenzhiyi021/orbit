"""Rule-based (keyword) proxies for the four behaviors of Gandhi et al. (2025), split by base-difficulty bucket.

Cheap stand-in for judge.py: regex counts on every late-window eval response (OPD steps 60-100, others
120-200; base = R01 step 0). Buckets come from base_buckets.py (base_buckets_problems.csv).
NOTE: "subgoal" mostly catches markdown step headers ("Step 1", "### Step") i.e. formatting style.

Per (task, bucket, run): n_prob, n, acc, tok, and for each behavior: per-1k-token rate and share of
responses with >=1 hit, also split into correct / wrong responses.

Usage:
  python tools/cognitive_behaviors/keyword_behaviors.py --rollouts DIR [DIR ...] \
      --buckets reports/base_buckets/base_buckets_problems_allsamples.csv --out OUT_DIR [--jobs 8]
"""
import argparse
import collections
import concurrent.futures as cf
import csv
import glob
import json
import os
import re
import sys
import zipfile

PAT = {
    "verify": r"\b(let me (double[- ])?check|let'?s (double[- ])?check|let me verify|let'?s verify|verif(y|ying|ication)"
              r"|double[- ]check|check(ing)? (the|this|our|my) (answer|result|calculation|work)|plug(ging)? (it|this|back)"
              r"|substitut\w+ back|sanity check)\b",
    "backtrack": r"(\bwait\b|that('?s| is) (not|in)correct|this (approach|method) (won'?t|doesn'?t|does not|is not)"
                 r"|let me (try|think) (again|another|a different)|let'?s try (another|a different)|i made a mistake"
                 r"|that was wrong|scratch that|on second thought|let me re-?(examine|consider|think|do))",
    "subgoal": r"(\bstep \d\b|### step|\bfirst,? (we|let'?s|i) (need|will|find|compute)|\bnext,? (we|let'?s) (need|find|compute)"
               r"|we need to (find|compute|determine) .{0,40}(first|then)|break (this|it|the problem) (down|into))",
    "backward": r"(work(ing)? backwards?|reason(ing)? backwards?|to (get|obtain|reach|find) .{0,60}, we (need|must)"
                r"|in order (for|to) .{0,60}, we (need|must)|starting from the (answer|goal|target))",
}
B = list(PAT)
ORDER = ["base", "P01", "P02", "T9", "R01", "R05", "OPD-low", "OPD-std", "OPD-high",
         "R11", "R12", "E02", "T7", "E10", "R04", "R06"]


def late(run, step):
    return 60 <= step <= 100 if run.startswith("OPD") else 120 <= step <= 200


def work(zp):
    pats = {k: re.compile(v, re.I) for k, v in PAT.items()}
    run = os.path.basename(zp).split("_")[0]
    z = zipfile.ZipFile(zp)
    out = []
    for n in z.namelist():
        m = re.match(r"evaluation/step-(\d+)/(\w+)/shard-\d+\.jsonl$", n)
        if not m:
            continue
        step, task = int(m.group(1)), m.group(2)
        is_base = run == "R01" and step == 0
        if not (is_base or late(run, step)):
            continue
        for line in z.open(n):
            r = json.loads(line)
            t = r["response"] or ""
            out.append(("base" if is_base else run, task, str(r["example_id"]), int(r["correct"]),
                        r["output_tokens"], tuple(len(pats[k].findall(t)) for k in B)))
    print(f"done {run}: {len(out)}", file=sys.stderr, flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rollouts", nargs="+", required=True)
    ap.add_argument("--buckets", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", type=int, default=8)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    bucket = {(r["task"], r["example_id"]): r["bucket"] for r in csv.DictReader(open(args.buckets, encoding="utf-8"))}
    zips = sorted(z for d in args.rollouts for z in glob.glob(os.path.join(d, "*.zip")))
    recs = []
    with cf.ProcessPoolExecutor(args.jobs) as ex:
        for res in ex.map(work, zips):
            recs += res
    g = collections.defaultdict(list)
    for run, task, ex_id, ok, tok, cnt in recs:
        b = bucket.get((task, ex_id))
        if b:
            g[(task, b, run)].append((ok, tok, cnt, ex_id))

    def rate(rows, i):
        T = sum(r[1] for r in rows)
        return 1000 * sum(r[2][i] for r in rows) / T if T else float("nan")

    table = []
    for task in ("aime24", "math500"):
        for b in ("all", "some", "none"):
            print(f"\n== {task} | base {b}   rate per 1k tokens (all / correct / wrong) ; share>=1")
            print(f"{'run':9s} {'nprob':>5s} {'n':>6s} {'acc':>5s} {'tok':>6s} " + " ".join(f"{k:>26s}" for k in B))
            runs = [r for r in ORDER if (task, b, r) in g] + sorted({k[2] for k in g if k[:2] == (task, b)} - set(ORDER))
            for run in runs:
                rows = g[(task, b, run)]
                right = [r for r in rows if r[0]]
                wrong = [r for r in rows if not r[0]]
                d = dict(task=task, bucket=b, run=run, n_prob=len({r[3] for r in rows}), n=len(rows),
                         acc=sum(r[0] for r in rows) / len(rows), tok=sum(r[1] for r in rows) / len(rows))
                for i, k in enumerate(B):
                    d[k] = rate(rows, i)
                    d[k + "_right"] = rate(right, i)
                    d[k + "_wrong"] = rate(wrong, i)
                    d[k + "_any"] = sum(r[2][i] > 0 for r in rows) / len(rows)
                table.append(d)
                f = lambda v: "   -" if v != v else f"{v:4.2f}"
                print(f"{run:9s} {d['n_prob']:5d} {d['n']:6d} {d['acc']:5.2f} {d['tok']:6.0f} " +
                      " ".join(f"{f(d[k])}/{f(d[k + '_right'])}/{f(d[k + '_wrong'])};{d[k + '_any']:4.2f}" for k in B))
    with open(os.path.join(args.out, "keyword_behaviors_by_bucket.csv"), "w", newline="", encoding="utf-8") as fo:
        w = csv.DictWriter(fo, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    print("\nwrote", args.out)


if __name__ == "__main__":
    main()
