"""Build reports/RESULTS.md, reports/benchmark_matrix.csv and reports/figures/*.png
from results/results.jsonl and the per-stage JSON reports.

    python scripts/generate_report.py
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from experiments.tracking import load_records

FIG = os.path.join("reports", "figures")
TASK_ORDER = ["custom_cls", "seg_unet", "det_centernet", "fan_kp"]
TASK_TITLE = {"custom_cls": "Custom CNN classifier (ShapeNet)", "seg_unet": "Semantic segmentation (UNet-small)",
              "det_centernet": "Object detection (CenterNet-small)", "fan_kp": "Facial alignment (FAN hourglass)"}
# Reference categorical palette, fixed order (dataviz skill references/palette.md)
BACKEND_COLOR = {"pytorch": "#257de0", "torchscript": "#f47230", "onnxruntime": "#00b894", "openvino": "#f2a600"}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#bbbbbb", "axes.labelcolor": TEXT, "xtick.color": TEXT2,
                     "ytick.color": TEXT2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 130,
                     "legend.frameon": False})


def fmt(v, nd=2):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "—"
    if isinstance(v, (int, np.integer)):
        return f"{v:,}"
    return f"{v:.{nd}f}"


def human(n):
    if n is None or (isinstance(n, float) and np.isnan(n)):
        return "—"
    for u, d in (("G", 1e9), ("M", 1e6), ("K", 1e3)):
        if n >= d:
            return f"{n / d:.2f}{u}"
    return str(int(n))


def load():
    df = pd.DataFrame(load_records())
    df["label"] = df["exp_id"] + " " + df["exp_name"] + " / " + df["variant"]
    return df


def baseline(df, task):
    return df[(df.task == task) & (df.exp_id == "EXP-001")].iloc[0]


def delta(row, base):
    d = row["accuracy"] - base["accuracy"]
    return d


def matrix_table(df, task):
    b = baseline(df, task)
    sub = df[df.task == task].sort_values(["exp_id", "variant"])
    hib = bool(b["higher_is_better"])
    lines = [f"| Exp | Variant | Backend | Prec | Params | MACs | Size MB | Mem MB | p50 ms | p99 ms | FPS b1 | FPS b8 "
             f"| {b['primary_metric']} {'↑' if hib else '↓'} | Δ | Speed-up |",
             "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for _, r in sub.iterrows():
        lines.append(
            f"| {r.exp_id} | {r.exp_name} / {r.variant} | {r.backend} | {r.precision} | {human(r.get('params'))} "
            f"| {human(r.get('macs'))} | {fmt(r.size_mb)} | {fmt(r.memory_mb, 1)} | {r.latency_ms:.3f} "
            f"| {r.latency_p99_ms:.3f} | {r.fps:,.0f} | {r.throughput_b8_fps:,.0f} | {r.accuracy:.2f} "
            f"| {delta(r, b):+.2f} | {b.latency_ms / r.latency_ms:.2f}× |")
    return "\n".join(lines)


def acceptable(r, b, tol):
    d = r["accuracy"] - b["accuracy"]
    return d >= -tol if b["higher_is_better"] else d <= tol


TOL = {"custom_cls": 1.0, "seg_unet": 1.0, "det_centernet": 1.0, "fan_kp": 0.25}


def best_config(df, task):
    b = baseline(df, task)
    sub = df[(df.task == task) & (df.exp_id != "EXP-006")]
    ok = sub[[acceptable(r, b, TOL[task]) for _, r in sub.iterrows()]]
    return b, ok.sort_values("latency_ms").iloc[0], ok.sort_values("throughput_b8_fps", ascending=False).iloc[0]


# ------------------------------------------------------------------ figures
def fig_tradeoff(df):
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for ax, task in zip(axes.ravel(), TASK_ORDER):
        sub = df[(df.task == task) & (df.exp_id != "EXP-006")]
        b = baseline(df, task)
        # collapsed models (70% pruning) are shown in the pruning figure instead
        sub = sub[(sub.accuracy >= b.accuracy - 15) if b.higher_is_better else (sub.accuracy <= b.accuracy * 3)]
        for be, c in BACKEND_COLOR.items():
            s = sub[sub.backend == be]
            if len(s):
                ax.scatter(s.latency_ms, s.accuracy, s=38, color=c, edgecolor="white", linewidth=1.5,
                           label=be, zorder=3)
        ax.axhline(b.accuracy, color=TEXT2, lw=0.8, ls="--", zorder=1)
        ax.text(ax.get_xlim()[1] if False else sub.latency_ms.max(), b.accuracy, " FP32 baseline",
                va="bottom", ha="right", color=TEXT2, fontsize=7.5)
        _, fast, _ = best_config(df, task)
        ax.annotate(f"best within tolerance:\n{fast.exp_name} / {fast.variant}", (fast.latency_ms, fast.accuracy),
                    xytext=(12, -28 if b.higher_is_better else 18), textcoords="offset points", fontsize=7.5,
                    color=TEXT, arrowprops=dict(arrowstyle="-", color=TEXT2, lw=0.7))
        ax.set_xscale("log")
        ax.set_title(TASK_TITLE[task], fontsize=10, color=TEXT, loc="left")
        ax.set_xlabel("Latency p50, batch 1 (ms, log scale)")
        ax.set_ylabel(f"{b.primary_metric} ({'higher' if b.higher_is_better else 'lower'} is better)")
    axes[0, 0].legend(loc="lower right", fontsize=8)
    fig.suptitle("Accuracy vs latency — model / backend / precision variants (CPU, 2 threads; "
                 "collapsed 70%-pruned models omitted, see pruning curves)",
                 x=0.01, ha="left", fontsize=11, color=TEXT)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "accuracy_vs_latency.png"))
    plt.close(fig)


def fig_macs_latency(df):
    exps = ["EXP-001", "EXP-016", "EXP-017", "EXP-018", "EXP-019", "EXP-020", "EXP-015"]
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.4))
    for ax, task in zip(axes, TASK_ORDER):
        for be, base_variant in (("pytorch", "pytorch_fp32"), ("onnxruntime", "ort_fp32")):
            s = df[(df.task == task) & df.exp_id.isin(exps) & (df.backend == be)]
            if task and be == "onnxruntime":
                s = pd.concat([s, df[(df.task == task) & (df.exp_id == "EXP-005")]])
            s = s.sort_values("macs")
            ax.scatter(s.macs / 1e6, s.latency_ms, s=34, color=BACKEND_COLOR[be], edgecolor="white", lw=1.5,
                       label=be, zorder=3)
            for _, r in s.iterrows():
                if r.exp_id == "EXP-015":
                    ax.annotate("50% sparse", (r.macs / 1e6, r.latency_ms), xytext=(4, 4),
                                textcoords="offset points", fontsize=7, color=TEXT2)
        ax.set_title(task, fontsize=9.5, loc="left", color=TEXT)
        ax.set_xlabel("MMACs (dense count)")
        ax.set_ylim(bottom=0)
    axes[0].set_ylabel("Latency p50 (ms)")
    axes[0].legend(fontsize=8)
    fig.suptitle("FLOPs do not map 1:1 to latency — structured-pruned & narrow models vs dense baseline",
                 x=0.01, ha="left", fontsize=10.5, color=TEXT)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "macs_vs_latency.png"))
    plt.close(fig)


def fig_pruning(df):
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.3))
    for ax, task in zip(axes, TASK_ORDER):
        b = baseline(df, task)
        rows = [(0, b.accuracy, b.accuracy)]
        for e, r in (("EXP-016", 10), ("EXP-017", 30), ("EXP-018", 50), ("EXP-019", 70)):
            s = df[(df.task == task) & (df.exp_id == e) & (df.backend == "pytorch")]
            if len(s):
                rows.append((r, s.iloc[0].accuracy, s.iloc[0].acc_before_ft))
        x, after, before = zip(*rows)
        ax.plot(x, before, color="#f47230", lw=2, marker="o", ms=5, label="before fine-tune")
        ax.plot(x, after, color="#257de0", lw=2, marker="o", ms=5, label="after short fine-tune")
        lr = [(0, b.accuracy)]
        for r in (50, 70):
            s = df[(df.task == task) & (df.exp_id == "EXP-027") & (df.backend == "pytorch") &
                   (df.exp_name == f"structured_prune_{r}_long_ft")]
            if len(s):
                lr.append((r, s.iloc[0].accuracy))
        if len(lr) > 1:
            lx, ly = zip(*lr)
            ax.plot(lx, ly, color="#00b894", lw=2, marker="o", ms=5, ls="--", label="after full-length fine-tune")
        if not b.higher_is_better:
            ax.set_yscale("log")
        ax.set_title(task, fontsize=9.5, loc="left", color=TEXT)
        ax.set_xlabel("channels removed per layer (%)")
        ax.set_ylabel(b.primary_metric)
    axes[0].legend(fontsize=8)
    fig.suptitle("Structured pruning tolerance — recovery from short fine-tuning", x=0.01, ha="left",
                 fontsize=10.5, color=TEXT)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "pruning_curves.png"))
    plt.close(fig)


def fig_e2e():
    data = [json.load(open(f"reports/end_to_end/{t}.json")) for t in TASK_ORDER
            if os.path.exists(f"reports/end_to_end/{t}.json")]
    stages = ["capture", "preprocess", "inference", "postprocess"]
    colors = ["#257de0", "#f47230", "#00b894", "#f2a600"]
    fig, axes = plt.subplots(1, len(data), figsize=(13, 3.6), sharey=False)
    for ax, d in zip(np.atleast_1d(axes), data):
        labels = [p["label"].split(":")[0].replace(" + ", "\n+ ") for p in d["pipelines"]]
        left = np.zeros(len(labels))
        for st, c in zip(stages, colors):
            v = np.array([p["stages_ms"][st] for p in d["pipelines"]])
            ax.barh(labels, v, left=left, color=c, edgecolor="white", linewidth=1.5, label=st, height=0.6)
            left += v
        for i, p in enumerate(d["pipelines"]):
            ax.text(left[i], i, f" {p['end_to_end_ms']:.2f} ms", va="center", fontsize=7.5, color=TEXT)
        ax.set_xlim(0, left.max() * 1.35)
        ax.invert_yaxis()
        ax.set_title(d["task"], fontsize=9.5, loc="left", color=TEXT)
        ax.set_xlabel("ms per 640×480 frame")
        ax.tick_params(axis="y", labelsize=7)
    np.atleast_1d(axes)[0].legend(fontsize=7.5, loc="lower right")
    fig.suptitle("End-to-end latency breakdown per frame", x=0.01, ha="left", fontsize=10.5, color=TEXT)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "end_to_end_breakdown.png"))
    plt.close(fig)


def fig_sensitivity():
    fig, axes = plt.subplots(1, 4, figsize=(13, 4))
    for ax, task in zip(axes, TASK_ORDER):
        p = f"reports/sensitivity/{task}.json"
        if not os.path.exists(p):
            continue
        d = json.load(open(p))
        rows = d["layers"][:8]
        hib = task != "fan_kp"
        harm = [(-r["delta"] if hib else r["delta"]) for r in rows]
        ax.barh([r["layer"] for r in rows], harm, color="#257de0", height=0.6)
        ax.invert_yaxis()
        ax.axvline(0, color=TEXT2, lw=0.7)
        ax.set_title(f"{task}  (all-INT8 sim: {d['all_int8_sim']:.2f} vs FP32 {d['fp32']:.2f})", fontsize=8.5,
                     loc="left", color=TEXT)
        ax.set_xlabel(f"{d['metric']} degradation from quantizing ONE layer")
        ax.tick_params(axis="y", labelsize=7)
    fig.suptitle("INT8 per-layer sensitivity (8 most sensitive layers; positive = worse)", x=0.01, ha="left",
                 fontsize=10.5, color=TEXT)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "int8_sensitivity.png"))
    plt.close(fig)


# ------------------------------------------------------------------ markdown
def section_tables(df, task):
    out = []
    b = baseline(df, task)
    pm = b.primary_metric
    s = df[df.task == task]

    def get(e, v=None, be=None):
        q = s[s.exp_id == e]
        if v:
            q = q[q.variant == v]
        if be:
            q = q[q.backend == be]
        return q.iloc[0] if len(q) else None

    # pruning
    out.append(f"**Pruning** ({pm}; latency p50 ms)\n")
    out.append("| Experiment | Params | MACs | Sparsity | Size gz MB | before FT | after FT | PyTorch ms | ORT ms |")
    out.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    out.append(f"| Baseline | {human(b.params)} | {human(b.macs)} | 0% | {fmt(b.size_gzip_mb)} | — | {b.accuracy:.2f} "
               f"| {b.latency_ms:.3f} | {get('EXP-005').latency_ms:.3f} |")
    for e, name in (("EXP-015", "Unstructured 50%"), ("EXP-016", "Structured 10%"), ("EXP-017", "Structured 30%"),
                    ("EXP-018", "Structured 50%"), ("EXP-019", "Structured 70%"),
                    ("EXP-027a", "Structured 50%, full-length FT"), ("EXP-027b", "Structured 70%, full-length FT")):
        if e.startswith("EXP-027"):
            nm = "structured_prune_50_long_ft" if e.endswith("a") else "structured_prune_70_long_ft"
            q = s[(s.exp_id == "EXP-027") & (s.exp_name == nm)]
            p = q[q.backend == "pytorch"].iloc[0] if len(q) else None
            o = q[q.backend == "onnxruntime"].iloc[0] if len(q) else None
            if p is None:
                continue
            p = p.copy(); p["acc_before_ft"] = get("EXP-018" if e.endswith("a") else "EXP-019", be="pytorch").acc_before_ft
        else:
            p, o = get(e, be="pytorch"), get(e, be="onnxruntime")
        if p is None:
            continue
        sp = 1 - p.nonzero_params / p.params
        out.append(f"| {name} | {human(p.params)} | {human(p.macs)} | {sp * 100:.0f}% | {fmt(p.size_gzip_mb)} "
                   f"| {p.acc_before_ft:.2f} | {p.accuracy:.2f} | {p.latency_ms:.3f} | {o.latency_ms:.3f} |")
    # quantization
    out.append(f"\n**Quantization** (FP32 ORT = {get('EXP-005').accuracy:.2f} {pm}, {get('EXP-005').latency_ms:.3f} ms)\n")
    out.append("| Method | Backend | {0} | Δ vs FP32 | p50 ms | FPS b8 | Size MB | cos vs FP32 |".format(pm))
    out.append("|---|---|---:|---:|---:|---:|---:|---:|")
    for e, v, name in (("EXP-007", None, "FP16 (ORT CPU)"), ("EXP-009", None, "FP16-compressed IR (OpenVINO)"),
                       ("EXP-010", None, "PTQ INT8 MinMax"), ("EXP-011", None, "PTQ INT8 Entropy"),
                       ("EXP-012", None, "PTQ INT8 Percentile 99.99"), ("EXP-013", None, "PTQ INT8 NNCF"),
                       ("EXP-014", "ort_int8_qat", "QAT → INT8"), ("EXP-014", "openvino_int8_qat", "QAT → INT8 NNCF")):
        r = get(e, v)
        if r is None:
            continue
        cos = r.validation_vs_fp32["cosine"] if isinstance(r.validation_vs_fp32, dict) else None
        out.append(f"| {name} | {r.backend} | {r.accuracy:.2f} | {delta(r, b):+.2f} | {r.latency_ms:.3f} "
                   f"| {r.throughput_b8_fps:,.0f} | {fmt(r.size_mb)} | {fmt(cos, 5)} |")
    q = get("EXP-014", "ort_int8_qat")
    if q is not None:
        out.append(f"\nFake-quant (simulated INT8) {pm} in PyTorch: before QAT {q.fakequant_acc_before_qat:.2f} → "
                   f"after QAT {q.fakequant_acc_after_qat:.2f}.")
    # KD
    out.append(f"\n**Architecture + distillation** (0.5× width student)\n")
    out.append(f"| Model | Params | MACs | {pm} | PyTorch ms | ORT ms |")
    out.append("|---|---:|---:|---:|---:|---:|")
    out.append(f"| Teacher (1.0×) | {human(b.params)} | {human(b.macs)} | {b.accuracy:.2f} | {b.latency_ms:.3f} "
               f"| {get('EXP-005').latency_ms:.3f} |")
    for e, name in (("EXP-020", "Student, labels only"), ("EXP-021", "Student + KD")):
        p, o = get(e, be="pytorch"), get(e, be="onnxruntime")
        if p is not None:
            out.append(f"| {name} | {human(p.params)} | {human(p.macs)} | {p.accuracy:.2f} | {p.latency_ms:.3f} "
                       f"| {o.latency_ms:.3f} |")
    # graph
    g = json.load(open(f"reports/graphs/{task}.json"))
    out.append("\n**Graph optimization**\n")
    out.append("| Graph | Nodes | Op histogram |")
    out.append("|---|---:|---|")
    for k, v in g.items():
        out.append(f"| {k} | {v['nodes']} | " + ", ".join(f"{o}×{n}" for o, n in sorted(v["ops"].items(),
                                                                                      key=lambda x: -x[1])) + " |")
    out.append("\n| ORT graph optimization level | p50 ms | FPS b8 |")
    out.append("|---|---:|---:|")
    for lvl in ("disabled", "basic", "extended", "all"):
        r = get("EXP-006", f"ort_fp32_opt_{lvl}")
        out.append(f"| {lvl} | {r.latency_ms:.3f} | {r.throughput_b8_fps:,.0f} |")
    # e2e
    e2e = json.load(open(f"reports/end_to_end/{task}.json"))
    out.append("\n**End-to-end (640×480 camera frame → result)**\n")
    out.append("| Pipeline | Capture | Preprocess | Inference | Postprocess | Total ms | FPS |")
    out.append("|---|---:|---:|---:|---:|---:|---:|")
    for p in e2e["pipelines"]:
        st = p["stages_ms"]
        out.append(f"| {p['label']} | {st['capture']:.3f} | {st['preprocess']:.3f} | {st['inference']:.3f} "
                   f"| {st['postprocess']:.3f} | {p['end_to_end_ms']:.3f} | {p['fps']:.0f} |")
    pv = e2e["preprocess_variants"]
    out.append("\nPre-processing variants: " + "; ".join(
        f"`{k}` {v['ms']:.3f} ms (max |Δ| vs naive {v['max_abs_diff_vs_naive']:.3f})" for k, v in pv.items()))
    sens = json.load(open(f"reports/sensitivity/{task}.json"))
    top = sens["layers"][:3]
    out.append(f"\n**INT8 sensitivity:** simulated all-layer INT8 {sens['all_int8_sim']:.2f} vs FP32 {sens['fp32']:.2f}. "
               "Most sensitive single layers: " + ", ".join(f"`{r['layer']}` ({r['delta']:+.2f})" for r in top) + ".")
    return "\n".join(out)


def main():
    os.makedirs(FIG, exist_ok=True)
    df = load()
    tasks = [t for t in TASK_ORDER if t in set(df.task)]
    cols = ["exp_id", "exp_name", "task", "variant", "backend", "precision", "params", "macs", "size_mb",
            "memory_mb", "latency_ms", "latency_p99_ms", "fps", "throughput_b8_fps", "primary_metric", "accuracy"]
    df.sort_values(["task", "exp_id", "variant"])[cols].to_csv("reports/benchmark_matrix.csv", index=False)
    fig_tradeoff(df); fig_macs_latency(df); fig_pruning(df); fig_e2e(); fig_sensitivity()

    env = df.iloc[0]
    md = ["# Results — AI Model Optimization & Edge Deployment Framework", "",
          f"Generated from `results/results.jsonl` ({len(df)} records, git `{env.git_commit}`).", "",
          f"**Hardware:** {env.hardware['cpu']}, {env.hardware['logical_cores']} logical cores, "
          f"{env.hardware['threads_used']} inference threads, no GPU.  ",
          "**Software:** " + ", ".join(f"{k} {v}" for k, v in env.software.items()) + "  ",
          "**Data:** procedurally generated, seeded datasets (`datasets/synthetic.py`, " + env.dataset_version + ").  ",
          "**Latency:** median of ≥200 runs after 30 warm-ups, batch 1, 64×64 input; FPS b8 = throughput at batch 8. "
          "Memory = RSS increase for load + first inference in a fresh process.", "",
          "> TensorRT / Jetson Orin rows (EXP-025, EXP-026) are **not** in this report: no NVIDIA GPU was available. "
          "The engine builder, INT8 calibrator, TensorRT runtime backend and Jetson scripts are implemented in "
          "`conversion/tensorrt/`, `runtimes/backends.py` and `deployment/jetson/` and must be run on the device.", "",
          "## Headline: fastest configuration within the accuracy budget", "",
          "Accuracy budget: ≤1.0 point drop (top-1 / mIoU / mAP50:95) or ≤0.25 NME increase vs the FP32 PyTorch baseline.", "",
          "| Task | Baseline (PyTorch FP32) | Fastest acceptable (batch 1) | Latency | Speed-up | Metric | Highest b8 throughput |",
          "|---|---|---|---:|---:|---:|---|"]
    for t in tasks:
        b, fast, thr = best_config(df, t)
        md.append(f"| {t} | {b.latency_ms:.3f} ms, {b.primary_metric} {b.accuracy:.2f} | {fast.exp_name} / {fast.variant} "
                  f"| {fast.latency_ms:.3f} ms | **{b.latency_ms / fast.latency_ms:.1f}×** | {fast.accuracy:.2f} "
                  f"({delta(fast, b):+.2f}) | {thr.exp_name} / {thr.variant}: {thr.throughput_b8_fps:,.0f} FPS "
                  f"({thr.throughput_b8_fps / b.throughput_b8_fps:.1f}×) |")
    md += ["", "![accuracy vs latency](figures/accuracy_vs_latency.png)", "",
           "![MACs vs latency](figures/macs_vs_latency.png)", "",
           "![pruning](figures/pruning_curves.png)", "",
           "![end to end](figures/end_to_end_breakdown.png)", "",
           "![int8 sensitivity](figures/int8_sensitivity.png)", ""]
    for t in tasks:
        md += [f"## {TASK_TITLE[t]} — `{t}`", "", section_tables(df, t), "",
               "<details><summary>Full benchmark matrix</summary>", "", matrix_table(df, t), "", "</details>", ""]
    open("reports/RESULTS.md", "w").write("\n".join(md))
    print("wrote reports/RESULTS.md")


if __name__ == "__main__":
    main()
