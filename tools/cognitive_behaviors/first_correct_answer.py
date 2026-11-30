"""Where does the correct answer first appear in eval rollouts?

For every eval response in PEFT rollout zips (evaluation/step-N/<task>/shard-*.jsonl), against the
gold answer in EVAL_QUESTIONS.jsonl:

  strict : first *declared* answer (\\boxed{...} / \\fbox{...} / "answer is X" / "final answer: X")
           that equals the gold answer under orbit's math_equal (the same equality the RL reward uses)
  loose  : first standalone occurrence of the gold value in the text (only for integer golds, e.g.
           every AIME answer); not preceded/followed by a digit, '.' or ','

Positions are reported in tokens. Default: char position scaled by output_tokens / len(response).
With --tokenizer, the prefix up to the position is tokenized exactly (slower).

Per (run, task, step) it writes:
  n, acc (eval grader), final_agree (our grader on the last declared answer vs eval `correct`),
  tok_mean, strict_hit (share with a correct declared answer anywhere), strict_tok (mean first
  position among hits), strict_frac (position / response length), strict_tok_right (among
  final-correct), after_tok_right (tokens after the first correct declaration, final-correct only),
  flip (correct declared then final wrong, share of all), loose_hit / loose_tok / loose_tok_right /
  loose_never_wrong (wrong answers where the gold value never appears).

Usage (server):
  python tools/cognitive_behaviors/first_correct_answer.py \
      --rollouts /mnt/L202500431/hyy_rollouts/PEFT-Rollouts-20261123 --out OUT_DIR [--jobs 8]  (one process per zip x eval step x task) \
      [--runs R11,E02,...] [--tokenizer /mnt/L202500431/models/qwen3-1.7b]
"""
import argparse
import bisect
import csv
import glob
import json
import os
import re
import statistics as st
import subprocess
import sys
import zipfile

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DECL = re.compile(r"(?:\\boxed|\\fbox)\s*\{|(?:final answer|the answer is|answer is)\s*[:：]?\s*", re.I)


SYM_TIMEOUT = 1.0  # seconds per symbolic comparison


def _inprocess_symbolic(ma):
    """orbit's math_equal forks a fresh process (5 s timeout) for every symbolic comparison, so that a
    hang cannot block the RL event loop. Offline, with ~10^5 candidate answers per eval step and many
    workers, those forks dominate the runtime. Run the same _symbolic_equal_impl in-process under
    SIGALRM instead (same comparison logic, 1 s timeout)."""
    import signal
    if not hasattr(signal, "SIGALRM") or not hasattr(ma, "_symbolic_equal_impl"):
        return

    class _Timeout(Exception):
        pass

    armed = [False]

    def _raise(signum, frame):
        # a timer that expires right as the comparison finishes can be delivered a few bytecodes
        # later (e.g. inside an unrelated __del__); only raise while a comparison is running
        if armed[0]:
            raise _Timeout()

    signal.signal(signal.SIGALRM, _raise)

    def fast(a, b):
        armed[0] = True
        signal.setitimer(signal.ITIMER_REAL, SYM_TIMEOUT)
        try:
            return bool(ma._symbolic_equal_impl(a, b))
        except Exception:  # includes _Timeout
            return False
        finally:
            armed[0] = False
            signal.setitimer(signal.ITIMER_REAL, 0)

    ma._symbolic_equal = fast


def get_equal():
    sys.path.insert(0, REPO)
    try:
        import orbit.rollout.rm_hub.math_alignment as ma
        _inprocess_symbolic(ma)
        return ma.math_equal, ma.strip_string
    except Exception as e:  # fallback: exact match after light normalization
        print(f"[warn] orbit math_equal unavailable ({e}); using string fallback", file=sys.stderr)
        norm = lambda s: re.sub(r"\s|\\[,!;]|\\left|\\right|\$", "", str(s)).replace("dfrac", "frac").rstrip(".")
        return (lambda a, b: norm(a) == norm(b)), norm


def braced(text, i):
    """text[i-1] == '{' ; return content up to the matching brace."""
    depth, j = 1, i
    while j < len(text) and depth:
        depth += {"{": 1, "}": -1}.get(text[j], 0)
        j += 1
    return text[i: j - 1] if depth == 0 else None


def declared(text):
    out = []
    for m in DECL.finditer(text):
        if m.group(0).endswith("{"):
            v = braced(text, m.end())
        else:
            tail = text[m.end(): m.end() + 80]
            b = re.match(r"\$*\s*\\boxed\s*\{", tail)
            if b:  # "the answer is \boxed{..}" is picked up by the boxed match itself
                continue
            v = re.split(r"\$\s*(?:\.|$)|\n|\.\s|\.$", tail.lstrip("$ "))[0].strip(" $.*")
            # prose after "the answer is" (e.g. "the answer is not obvious here") is not an answer
            if len(v) > 40 or len(re.findall(r"(?<![\\a-zA-Z])[a-zA-Z]{3,}", v)) >= 2:
                continue
        if v:
            out.append((m.start(), v))
    return out


class Grader:
    def __init__(self):
        self.eq, self.strip = get_equal()
        self.cache = {}

    def __call__(self, cand, gold):
        k = (self.strip(cand), gold)
        if k not in self.cache:
            try:
                self.cache[k] = bool(self.eq(cand, gold))
            except Exception:
                self.cache[k] = False
        return self.cache[k]


def mean(xs):
    xs = [x for x in xs if x is not None]
    return st.mean(xs) if xs else float("nan")


def one_zip(zp, gold, tok_path, only=None):
    run = os.path.basename(zp).split("_")[0]
    grade = Grader()
    tok = None
    if tok_path:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(tok_path)
    z = zipfile.ZipFile(zp)
    groups = {}
    for n in z.namelist():
        m = re.match(r"evaluation/step-(\d+)/(\w+)/shard-\d+\.jsonl$", n)
        if m:
            groups.setdefault((int(m.group(1)), m.group(2)), []).append(n)
    rows = []
    for (step, task), names in sorted(groups.items()):
        if only is not None and (step, task) != only:
            continue
        acc = []
        for n in names:
            for line in z.open(n):
                r = json.loads(line)
                g = gold[(task, str(r["example_id"]))]
                t = r["response"] or ""
                L = max(1, len(t))
                ntok = r["output_tokens"]

                def to_tok(pos):
                    if pos is None:
                        return None
                    if tok is not None:
                        return len(tok(t[:pos], add_special_tokens=False)["input_ids"])
                    return pos / L * ntok

                decl = declared(t)
                hits = [p for p, v in decl if grade(v, g)]
                sp = hits[0] if hits else None
                final_ok = grade(decl[-1][1], g) if decl else False
                lp = None
                if re.fullmatch(r"-?\d+", g.strip()):
                    m2 = re.search(r"(?<![\d.,])" + re.escape(g.strip()) + r"(?![\d,]|\.\d)", t)
                    lp = m2.start() if m2 else None
                ok = int(r["correct"])
                acc.append(dict(ok=ok, agree=int(final_ok == bool(ok)), ntok=ntok, sp=to_tok(sp),
                                sfrac=None if sp is None else sp / L, lp=to_tok(lp), loose=lp is not None,
                                intg=bool(re.fullmatch(r"-?\d+", g.strip()))))
        right = [a for a in acc if a["ok"]]
        wrong = [a for a in acc if not a["ok"]]
        intg = [a for a in acc if a["intg"]]
        rows.append(dict(
            run=run, task=task, step=step, n=len(acc),
            acc=mean(a["ok"] for a in acc), final_agree=mean(a["agree"] for a in acc),
            tok_mean=mean(a["ntok"] for a in acc),
            strict_hit=mean(a["sp"] is not None for a in acc),
            strict_tok=mean(a["sp"] for a in acc),
            strict_frac=mean(a["sfrac"] for a in acc),
            strict_tok_right=mean(a["sp"] for a in right),
            after_tok_right=mean(a["ntok"] - a["sp"] for a in right if a["sp"] is not None),
            flip=mean(a["sp"] is not None and not a["ok"] for a in acc),
            loose_hit=mean(a["loose"] for a in intg) if intg else float("nan"),
            loose_tok=mean(a["lp"] for a in intg),
            loose_tok_right=mean(a["lp"] for a in right if a["intg"]),
            loose_never_wrong=mean(not a["loose"] for a in wrong if a["intg"]) if any(a["intg"] for a in wrong) else float("nan"),
        ))
        print(f"{run} {task} step {step}: n={len(acc)} strict_tok={rows[-1]['strict_tok']:.0f}", file=sys.stderr, flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rollouts", required=True, help="dir with <RUN>_*.zip and EVAL_QUESTIONS.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--runs", default="", help="comma list; default all zips")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--tokenizer", default="")
    ap.add_argument("--_single", default="", help=argparse.SUPPRESS)
    ap.add_argument("--_group", default="", help=argparse.SUPPRESS)  # "step:task" 
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    gold = {}
    for l in open(os.path.join(args.rollouts, "EVAL_QUESTIONS.jsonl"), encoding="utf-8"):
        q = json.loads(l)
        gold[(q["task"], str(q["example_id"]))] = str(q["answer"])

    if args._single:  # worker: one zip -> part csv
        only, suffix = None, ""
        if args._group:
            st_, tk = args._group.split(":")
            only, suffix = (int(st_), tk), f"__{int(st_):04d}_{tk}"
        rows = one_zip(args._single, gold, args.tokenizer, only)
        os.makedirs(os.path.join(args.out, "parts"), exist_ok=True)
        part = os.path.join(args.out, "parts", os.path.basename(args._single) + suffix + ".csv")
        with open(part + ".tmp", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        os.replace(part + ".tmp", part)
        return

    zips = sorted(glob.glob(os.path.join(args.rollouts, "*.zip")))
    if args.runs:
        keep = set(args.runs.split(","))
        zips = [z for z in zips if os.path.basename(z).split("_")[0] in keep]
    os.makedirs(os.path.join(args.out, "parts"), exist_ok=True)
    # one job per (zip, eval step, task); a whole-zip part from an older run counts as done
    todo = []
    for z in zips:
        base = os.path.join(args.out, "parts", os.path.basename(z))
        if os.path.exists(base + ".csv"):
            continue
        keys = set()
        for n in zipfile.ZipFile(z).namelist():
            m = re.match(r"evaluation/step-(\d+)/(\w+)/shard-\d+\.jsonl$", n)
            if m:
                keys.add((int(m.group(1)), m.group(2)))
        for step, task in sorted(keys):
            if not os.path.exists(f"{base}__{step:04d}_{task}.csv"):
                todo.append((z, f"{step}:{task}"))
    print(f"{len(zips)} zips, {len(todo)} (zip, step, task) jobs to process", flush=True)
    # separate processes (not a Pool) because math_equal spawns its own child processes
    procs = []
    for z, grp in todo:
        while len([p for p in procs if p.poll() is None]) >= args.jobs:
            procs[[p.poll() is None for p in procs].index(True)].wait()
        cmd = [sys.executable, os.path.abspath(__file__), "--rollouts", args.rollouts, "--out", args.out,
               "--_single", z, "--_group", grp]
        if args.tokenizer:
            cmd += ["--tokenizer", args.tokenizer]
        procs.append(subprocess.Popen(cmd))
    bad = [p.args[-3:] for p in procs if p.wait() != 0]
    if bad:
        print("failed:", bad, file=sys.stderr)

    rows = []
    for part in sorted(glob.glob(os.path.join(args.out, "parts", "*.csv"))):
        rows += list(csv.DictReader(open(part, encoding="utf-8")))
    for r in rows:
        for k, v in r.items():
            if k not in ("run", "task"):
                r[k] = float(v)
    with open(os.path.join(args.out, "first_correct_by_step.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    # late window: OPD steps 60-100, everything else 120-200 (n-weighted)
    cols = ["acc", "final_agree", "tok_mean", "strict_hit", "strict_tok", "strict_frac", "strict_tok_right",
            "after_tok_right", "flip", "loose_hit", "loose_tok", "loose_tok_right", "loose_never_wrong"]
    late = []
    for task in ("aime24", "math500"):
        print(f"\n== {task}  late window (OPD 60-100, others 120-200)")
        print(f"{'run':9s} " + " ".join(f"{c:>16s}" for c in cols))
        for run in sorted({r["run"] for r in rows}):
            lo, hi = (60, 100) if run.startswith("OPD") else (120, 200)
            g = [r for r in rows if r["run"] == run and r["task"] == task and lo <= r["step"] <= hi]
            if not g:
                continue
            d = dict(task=task, run=run, steps=len(g))
            for c in cols:
                vals = [(r[c], r["n"]) for r in g if r[c] == r[c]]
                d[c] = sum(v * n for v, n in vals) / sum(n for _, n in vals) if vals else float("nan")
            late.append(d)
            print(f"{run:9s} " + " ".join(f"{d[c]:16.3f}" if d[c] < 10 else f"{d[c]:16.0f}" for c in cols))
    with open(os.path.join(args.out, "first_correct_late.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(late[0]))
        w.writeheader()
        w.writerows(late)
    print("\nwrote", args.out)


if __name__ == "__main__":
    main()
