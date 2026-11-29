"""Split eval problems by how the base model does on them, then compare runs per bucket.

Base = R01 step 0 (native LoRA with B=0, so step 0 is exactly the base model).
Each problem has k base samples (aime24: 16, math500: 10), indexed by `repetition`.
To avoid regression to the mean, even repetitions define the bucket and odd repetitions
give the base reference score (--all-samples: use every base sample for both):

  all  : every even-index base sample correct
  some : some but not all correct
  none : no even-index base sample correct

Per (task, run, bucket), late window (OPD steps 60-100, others 120-200), it reports:
  n_prob, n_resp, acc, pass_k (unbiased pass@k per problem x step with k = number of base
  reference samples, i.e. 8 for aime24 and 5 for math500, so runs and base are on one scale), tok (mean output tokens), trunc, first_right (token position of the
  first declared correct answer, correct responses only), after_right (tokens written after
  it), after_frac (after_right / response length), flip (a correct answer was declared but
  the final answer is wrong, share of all responses).
The "base" row uses the odd-index base samples only.

Declared answers / token positions are as in first_correct_answer.py. Matching defaults to a
fast normalized string match against the gold answer and, for responses the eval graded
correct, against their own final prediction; --math-equal uses orbit's math_equal instead
(needs ray; slower).

Usage:
  python tools/cognitive_behaviors/base_buckets.py --rollouts DIR [DIR ...] --out OUT_DIR [--jobs 8]
DIR may be given several times (zips are picked up from all of them; EVAL_QUESTIONS.jsonl is
not needed).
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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from first_correct_answer import declared  # noqa: E402

BASE_RUN = "R01"
ORDER = ["base", "P01", "P02", "T9", "R01", "R05", "OPD-low", "OPD-std", "OPD-high",
         "R11", "R12", "E02", "T7", "E10", "R04", "R06"]
BUCKETS = ["all", "some", "none"]


def norm(s):
    s = re.sub(r"\s|\\[,!;]|\\left|\\right|\$|\\text\{\s*\}", "", str(s))
    s = s.replace("dfrac", "frac").replace("tfrac", "frac").replace("^\\circ", "").replace("^{\\circ}", "")
    s = re.sub(r"\\text\{([^{}]*)\}", r"\1", s)
    return s.rstrip(".")


def late(run, step):
    return 60 <= step <= 100 if run.startswith("OPD") else 120 <= step <= 200


def work(zp, use_math_equal, gold_map):
    run = os.path.basename(zp).split("_")[0]
    eq = None
    if use_math_equal:
        sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
        from orbit.rollout.rm_hub.math_alignment import math_equal
        cache = {}

        def eq(a, b):
            k = (a, b)
            if k not in cache:
                try:
                    cache[k] = bool(math_equal(a, b))
                except Exception:
                    cache[k] = False
            return cache[k]
    z = zipfile.ZipFile(zp)
    out = []  # (task, step, example_id, rep, correct, ntok, trunc, first_pos_tok, any_hit)
    for n in z.namelist():
        m = re.match(r"evaluation/step-(\d+)/(\w+)/shard-\d+\.jsonl$", n)
        if not m:
            continue
        step, task = int(m.group(1)), m.group(2)
        is_base = run == BASE_RUN and step == 0
        if not (is_base or late(run, step)):
            continue
        for line in z.open(n):
            r = json.loads(line)
            t = r["response"] or ""
            L = max(1, len(t))
            ntok = r["output_tokens"]
            ok = int(r["correct"])
            gold = gold_map.get((task, str(r["example_id"])))
            targets = set()
            if gold is not None:
                targets.add(norm(gold))
            pred = r.get("prediction")
            if ok and pred:
                targets.add(norm(pred))
            pos = None
            for p, v in declared(t):
                hit = norm(v) in targets
                if not hit and eq is not None and gold is not None:
                    hit = eq(v, gold)
                if hit:
                    pos = p
                    break
            out.append((task, "base" if is_base else run, step, str(r["example_id"]), int(r.get("repetition", 0)),
                        ok, ntok, int(bool(r.get("truncated"))), None if pos is None else pos / L * ntok,
                        None if pos is None else pos / L))
    print(f"done {run}: {len(out)} responses", file=sys.stderr, flush=True)
    return out


def pass_at_k(n, c, k):
    """unbiased pass@k from n samples with c correct (Chen et al. 2021)"""
    if n - c < k:
        return 1.0
    p = 1.0
    for i in range(n - c + 1, n + 1):
        p *= 1 - k / i
    return 1 - p


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rollouts", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--runs", default="", help="comma list; R01 is always read for the base")
    ap.add_argument("--math-equal", action="store_true")
    ap.add_argument("--all-samples", action="store_true",
                    help="bucket by all base samples and use the same samples as the base row (no split)")
    ap.add_argument("--cache", default="", help="pickle of parsed responses; reused if it exists")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    zips = sorted(z for d in args.rollouts for z in glob.glob(os.path.join(d, "*.zip")))
    if args.runs:
        keep = set(args.runs.split(",")) | {BASE_RUN}
        zips = [z for z in zips if os.path.basename(z).split("_")[0] in keep]
    if not any(os.path.basename(z).startswith(BASE_RUN + "_") for z in zips):
        sys.exit(f"{BASE_RUN}_*.zip (base eval at step 0) not found")

    gold = {}
    for d in args.rollouts:
        q = os.path.join(d, "EVAL_QUESTIONS.jsonl")
        if os.path.exists(q):
            for l in open(q, encoding="utf-8"):
                j = json.loads(l)
                gold[(j["task"], str(j["example_id"]))] = str(j["answer"])

    if not gold:
        print("[warn] EVAL_QUESTIONS.jsonl not found: correct responses are matched against their own "
              "prediction only and flip is not computed", file=sys.stderr)
    import pickle
    if args.cache and os.path.exists(args.cache):
        recs = pickle.load(open(args.cache, "rb"))
        print(f"loaded {len(recs)} responses from {args.cache}", file=sys.stderr)
    else:
        recs = []
        with cf.ProcessPoolExecutor(args.jobs) as ex:
            for res in ex.map(work, zips, [args.math_equal] * len(zips), [gold] * len(zips)):
                recs += res
        if args.cache:
            pickle.dump(recs, open(args.cache, "wb"))
    in_def = (lambda rep: True) if args.all_samples else (lambda rep: rep % 2 == 0)
    tag = "all" if args.all_samples else "even-index"
    ref = "same base samples as the bucket definition" if args.all_samples else "odd-index base samples"

    # buckets from even-index base samples
    base = collections.defaultdict(list)
    for t, run, step, ex_id, rep, ok, *_ in recs:
        if run == "base" and in_def(rep):
            base[(t, ex_id)].append(ok)
    bucket = {k: ("all" if all(v) else "none" if not any(v) else "some") for k, v in base.items()}
    for t in ("aime24", "math500"):
        c = collections.Counter(b for (tt, _), b in bucket.items() if tt == t)
        print(f"{t}: " + ", ".join(f"{b}={c[b]}" for b in BUCKETS) +
              f"  (from {len(next(v for (tt, _), v in base.items() if tt == t))} {tag} base samples per problem)")

    kref = {t: min(len(v) for (tt, _), v in base.items() if tt == t) for t in ("aime24", "math500")}
    groups = collections.defaultdict(list)
    for r in recs:
        t, run, step, ex_id, rep = r[:5]
        if run == "base" and not args.all_samples and rep % 2 == 0:
            continue
        b = bucket.get((t, ex_id))
        if b:
            groups[(t, run, b)].append(r)

    table = []
    cols = ["n_prob", "n_resp", "acc", "pass_k", "tok", "trunc", "first_right", "after_right", "after_frac", "flip"]
    for t in ("aime24", "math500"):
        runs = [x for x in ORDER if any((t, x, b) in groups for b in BUCKETS)]
        runs += sorted({k[1] for k in groups if k[0] == t} - set(runs))
        for b in BUCKETS:
            print(f"\n== {t} | base {b}  (late window; base row = {ref}; pass_k with k={kref[t]})")
            print(f"{'run':9s} " + " ".join(f"{c:>11s}" for c in cols))
            for run in runs:
                g = groups.get((t, run, b))
                if not g:
                    continue
                per = collections.defaultdict(list)
                for r in g:
                    per[(r[2], r[3])].append(r[5])
                right = [r for r in g if r[5]]
                d = dict(task=t, bucket=b, run=run,
                         n_prob=len({r[3] for r in g}), n_resp=len(g),
                         acc=mean(r[5] for r in g),
                         pass_k=mean(pass_at_k(len(v), sum(v), min(kref[t], len(v))) for v in per.values()),
                         tok=mean(r[6] for r in g), trunc=mean(r[7] for r in g),
                         first_right=mean(r[8] for r in right),
                         after_right=mean(r[6] - r[8] for r in right if r[8] is not None),
                         after_frac=mean(1 - r[9] for r in right if r[9] is not None),
                         flip=mean(int(r[8] is not None and not r[5]) for r in g))
                table.append(d)
                print(f"{run:9s} " + " ".join(f"{d[c]:11.0f}" if c.startswith("n_") or abs(d[c]) >= 10 else f"{d[c]:11.3f}" for c in cols))
    with open(os.path.join(args.out, "base_buckets_late.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    with open(os.path.join(args.out, "base_buckets_problems.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["task", "example_id", "bucket", "base_even_acc"])
        for (t, ex_id), v in sorted(base.items()):
            w.writerow([t, ex_id, bucket[(t, ex_id)], sum(v) / len(v)])
    print("\nwrote", args.out)


if __name__ == "__main__":
    main()
