"""Summarize judge.py output: late-window table + per-step behavior curves.

Usage: python tools/cognitive_behaviors/summarize.py JUDGED.jsonl OUT_DIR
Writes OUT_DIR/behaviors_late.csv, behaviors_by_step.csv, behaviors_<task>.png
"""
import collections
import csv
import json
import os
import statistics as st
import sys

BEHAVIORS = ["verification", "backtracking", "subgoal_setting", "backward_chaining"]
ZH = {"verification": "验证", "backtracking": "回溯", "subgoal_setting": "设子目标", "backward_chaining": "倒推"}
STYLE = {  # run: (label, color, linestyle, marker)
    "OPD-low": ("OPD lr 1.6e-4", "#2a78d6", "--", "o"), "OPD-std": ("OPD lr 3.2e-4", "#eb6834", "--", "o"),
    "OPD-high": ("OPD lr 6.4e-4", "#1baf7a", "--", "o"),
    "R11": ("复用 R11：OPD10 U 固定", "#eda100", "-", "o"), "E02": ("复用 E02：OPD10 U 双侧训", "#e87ba4", "-", "o"),
    "T7": ("复用 T7：同 E02，seed43", "#008300", "-", "o"), "E10": ("复用 E10：OPD20 U 固定", "#6250d6", "-", "o"),
    "P01": ("原生 LoRA RL P01", "#52514e", "-.", "s"), "T9": ("原生 LoRA RL T9", "#898781", "-.", "s"),
    "R05": ("先 OPD 后 RL R05（lr 4e-4）", "#e34948", (0, (1, 1.2)), "^"),
}
ORDER = ["P01", "T9", "R05", "OPD-low", "OPD-std", "OPD-high", "R11", "E02", "T7", "E10"]


def late(run, step):
    return 60 <= step <= 100 if run.startswith("OPD") else 120 <= step <= 200


def mean(xs):
    xs = list(xs)
    return st.mean(xs) if xs else float("nan")


def main():
    src, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    rows = [json.loads(l) for l in open(src, encoding="utf-8")]
    fails = sum(r[b + "_parse_fail"] for r in rows for b in BEHAVIORS)
    print(f"{len(rows)} judged responses, {fails} unparsed judge outputs (counted as 0)")

    # late-window table
    table = []
    for task in ("aime24", "math500"):
        base = [r for r in rows if r["run"] == "base" and r["task"] == task]
        groups = [("base", base)] + [(run, [r for r in rows if r["run"] == run and r["task"] == task and late(run, r["step"])]) for run in ORDER]
        print(f"\n== {task} (late window; per response / per 1k tokens)")
        print(f"{'run':9s} {'n':>4s} {'acc':>5s} {'tok':>6s} " + " ".join(f"{ZH[b]:>12s}" for b in BEHAVIORS))
        for run, g in groups:
            if not g:
                continue
            tok = sum(r["output_tokens"] for r in g)
            row = dict(task=task, run=run, n=len(g), acc=mean(r["correct"] for r in g), tok=tok / len(g))
            for b in BEHAVIORS:
                row[b] = mean(r[b] for r in g)
                row[b + "_per1k"] = 1000 * sum(r[b] for r in g) / max(1, tok)
                row[b + "_any"] = mean(r[b] > 0 for r in g)
                row[b + "_right"] = mean(r[b] for r in g if r["correct"])
                row[b + "_wrong"] = mean(r[b] for r in g if not r["correct"])
            table.append(row)
            print(f"{run:9s} {len(g):4d} {row['acc']:5.2f} {row['tok']:6.0f} " +
                  " ".join(f"{row[b]:5.2f}/{row[b + '_per1k']:5.2f}" for b in BEHAVIORS))
    with open(os.path.join(out, "behaviors_late.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)

    # per-step curves
    by = collections.defaultdict(list)
    for r in rows:
        by[(r["task"], r["run"], r["step"])].append(r)
    steps = []
    for (task, run, step), g in sorted(by.items()):
        d = dict(task=task, run=run, step=step, n=len(g), acc=mean(r["correct"] for r in g),
                 tok=mean(r["output_tokens"] for r in g))
        for b in BEHAVIORS:
            d[b] = mean(r[b] for r in g)
        steps.append(d)
    with open(os.path.join(out, "behaviors_by_step.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(steps[0]))
        w.writeheader()
        w.writerows(steps)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    for task in ("aime24", "math500"):
        fig, axes = plt.subplots(2, 2, figsize=(12, 8.4), dpi=150)
        base = {b: mean(r[b] for r in rows if r["run"] == "base" and r["task"] == task) for b in BEHAVIORS}
        for ax, b in zip(axes.flat, BEHAVIORS):
            for run in ORDER:
                pts = sorted((d["step"], d[b]) for d in steps if d["task"] == task and d["run"] == run)
                if not pts:
                    continue
                if pts[0][0] != 0 and base[b] == base[b]:
                    pts = [(0, base[b])] + pts
                label, c, ls, mk = STYLE[run]
                ax.plot([p[0] for p in pts], [p[1] for p in pts], color=c, ls=ls, marker=mk, ms=3.5,
                        lw=1.6 if ls == "--" else 1.9, label=label, markeredgecolor="white", markeredgewidth=0.7)
            ax.set_title(f"{ZH[b]}（{b}）", fontsize=11)
            ax.set_xticks(range(0, 201, 40))
            ax.grid(axis="y", color="#e6e6e6", lw=0.8)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            ax.set_ylabel("每条回答的平均次数")
        h, l = axes.flat[0].get_legend_handles_labels()
        fig.legend(h, l, loc="lower center", ncol=4, frameon=False, fontsize=8)
        fig.suptitle(f"四种推理行为随训练步变化 · {task}（Gandhi et al. 2025 的判别 prompt）", fontsize=12)
        fig.tight_layout(rect=(0, 0.08, 1, 0.96))
        fig.savefig(os.path.join(out, f"behaviors_{task}.png"))
    print("\nwrote", out)


if __name__ == "__main__":
    main()
