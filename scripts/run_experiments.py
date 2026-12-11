"""Run the full optimization study for one task (or all):

    python scripts/run_experiments.py --task seg_unet
    python scripts/run_experiments.py --task all
    AMO_QUICK=1 python scripts/run_experiments.py --task custom_cls   # smoke test

Implements the standard lifecycle (spec section 30): load/train -> validate -> profile ->
benchmark -> optimize -> fine-tune -> validate accuracy -> export -> validate export ->
compile -> benchmark -> record. Every variant is evaluated with the SAME accuracy
code and SAME latency harness, and logged to results/results.jsonl.
"""
import argparse
import copy
import gzip
import json
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import numpy as np
import torch

torch.set_num_threads(int(os.environ.get("AMO_THREADS", "2")))

from tasks import registry
from common.train import train, to_numpy_predictor
from runtimes.backends import OptimizedModel
from benchmarking.bench import measure_latency, file_size_mb
from conversion import export as cx
from optimization.fusion.conv_bn import fuse_model
from optimization.pruning import prune as pr
from optimization.quantization import fake_quant as fq
from optimization.quantization import backend_ptq as bq
from optimization.graph import onnx_graph as og
from profiling import complexity as cplx
from preprocessing.preprocess import VARIANTS as PRE
from postprocessing import postprocess as pp
from datasets import synthetic
from experiments.tracking import log_record, file_hash

os.environ.setdefault("NNCF_DISABLE_TELEMETRY", "1")
QUICK = os.environ.get("AMO_QUICK") == "1"
ART = os.path.join(ROOT, "artifacts")


class Runner:
    def __init__(self, task_name):
        self.task = registry.get(task_name)
        if QUICK:
            self.task.n_train, self.task.n_val, self.task.epochs = 512, 128, 1
        self.dir = os.path.join(ART, task_name)
        os.makedirs(self.dir, exist_ok=True)
        os.makedirs(os.path.join(ROOT, "logs"), exist_ok=True)
        self.logf = open(os.path.join(ROOT, "logs", f"{task_name}.log"), "a")
        self.S = self.task.input_size
        self.ref_fn = None

    # ------------------------------------------------------------------ utils
    def log(self, msg):
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        print(line, flush=True)
        self.logf.write(line + "\n"); self.logf.flush()

    def p(self, name):
        return os.path.join(self.dir, name)

    def ft_epochs(self):
        return 1 if QUICK else max(2, self.task.epochs // 4)

    def train_or_load(self, name, build, epochs, lr, **kw):
        path = self.p(name + ".pt")
        if os.path.exists(path):
            self.log(f"load {name}")
            meta = json.load(open(self.p(name + ".json"))) if os.path.exists(self.p(name + ".json")) else {}
            return torch.load(path, weights_only=False), meta
        m = build() if callable(build) else build
        self.log(f"train {name} ({epochs} epochs)")
        meta = train(m, self.task, epochs, lr, log=self.log, tag=f"/{name}", **kw)
        torch.save(m, path)
        json.dump(meta, open(self.p(name + ".json"), "w"))
        return m, meta

    def save_module(self, m, name):
        path = self.p(name + ".pt")
        torch.save(m, path)
        return path

    def memory(self, backend, path, precision):
        try:
            out = subprocess.run([sys.executable, "benchmarking/memory_probe.py", backend, path, precision,
                                  str(self.S), "1"], capture_output=True, text=True, timeout=300, cwd=ROOT,
                                 env={**os.environ, "PYTHONWARNINGS": "ignore"})
            return json.loads(out.stdout.strip().splitlines()[-1])["mem_mb"]
        except Exception as e:  # noqa
            self.log(f"   memory probe failed: {e}")
            return None

    # -------------------------------------------------------------- recording
    def record(self, exp_id, exp_name, variant, backend, precision, path, torch_model=None,
               notes="", extra=None, mem=True, **bkw):
        t = self.task
        om = OptimizedModel(path, backend, precision, **bkw).load()
        acc = t.evaluate(om.infer)
        xb = t.val_inputs()[:32]
        val = cx.compare_outputs(self.ref_fn(xb), om.infer(xb)) if self.ref_fn else None
        lat1 = measure_latency(om.infer, (1, 3, self.S, self.S), iters=200, min_time_s=1.0)
        lat8 = measure_latency(om.infer, (8, 3, self.S, self.S), iters=60, min_time_s=1.0)
        size = file_size_mb(path) if isinstance(path, str) else None
        size_gz = None
        if isinstance(path, str) and os.path.isfile(path):
            raw = open(path, "rb").read()
            if path.endswith(".xml"):
                raw += open(path[:-4] + ".bin", "rb").read()
            size_gz = len(gzip.compress(raw, 6)) / 2 ** 20
        rec = {"exp_id": exp_id, "exp_name": exp_name, "task": t.name, "family": t.family,
               "variant": variant, "backend": backend, "precision": precision,
               "input": f"{self.S}x{self.S}", "primary_metric": t.primary,
               "higher_is_better": t.higher_is_better, "accuracy": acc[t.primary], "metrics": acc,
               "latency_ms": lat1["latency_p50_ms"], "latency_p90_ms": lat1["latency_p90_ms"],
               "latency_p99_ms": lat1["latency_p99_ms"], "fps": lat1["fps"],
               "throughput_b8_fps": lat8["fps"], "latency_b8_ms": lat8["latency_p50_ms"],
               "size_mb": size, "size_gzip_mb": size_gz,
               "memory_mb": self.memory(backend, path, precision) if (mem and isinstance(path, str)) else None,
               "model_path": os.path.relpath(path, ROOT) if isinstance(path, str) else None,
               "model_hash": file_hash(path) if isinstance(path, str) else None,
               "dataset_version": synthetic.DATASET_VERSION,
               "dataset_fingerprint": synthetic.fingerprint(t.data()["val"]),
               "validation_vs_fp32": val, "notes": notes}
        if torch_model is not None:
            rec["params"] = cplx.count_params(torch_model)
            rec["nonzero_params"] = cplx.count_nonzero(torch_model)
            rec["macs"] = cplx.macs(torch_model, self.S)
        if extra:
            rec.update(extra)
        log_record(rec)
        self.log(f"   {exp_id} {variant:<34} {t.primary}={acc[t.primary]:7.2f}  "
                 f"lat={lat1['latency_p50_ms']:.3f}ms  b8={lat8['fps']:.0f}fps  mem={rec['memory_mb']}")
        return rec

    def onnx(self, model, name):
        path = self.p(name + ".onnx")
        if not os.path.exists(path):
            cx.export_onnx(copy.deepcopy(model).eval(), path, self.S)
        return path

    # ------------------------------------------------------------------- study
    def run(self):
        t = self.task
        t.data()
        base, meta = self.train_or_load("baseline", lambda: t.build(1.0), t.epochs, t.lr)
        self.ref_fn = to_numpy_predictor(base)
        base_pt = self.p("baseline.pt")
        calib = t.calibration_batch()
        info = {"base_params": cplx.count_params(base), "base_macs": cplx.macs(base, self.S)}

        # ---- Phase 1: profiling
        self.profile(base)

        # ---- Baseline + precision / backend matrix
        self.record("EXP-001", "baseline", "pytorch_fp32", "pytorch", "fp32", base_pt, base,
                    extra={"train_time_s": meta.get("train_time_s")})
        self.record("EXP-002", "pytorch_bf16", "pytorch_bf16", "pytorch", "bf16", base_pt, base,
                    notes="CPU analogue of FP16 autocast; speed depends on AVX512-BF16/AMX support")
        fused = fuse_model(base)
        self.record("EXP-003", "conv_bn_fusion", "pytorch_fused_fp32", "pytorch", "fp32",
                    self.save_module(fused, "fused"), fused, extra={"fused_pairs": fused.fused_count})
        ts = self.p("torchscript.pt")
        cx.export_torchscript(base, ts, self.S)
        self.record("EXP-004", "torchscript_frozen", "torchscript_fp32", "torchscript", "fp32", ts, base)

        onnx = self.onnx(base, "model")
        self.record("EXP-005", "onnx_export", "ort_fp32", "onnxruntime", "fp32", onnx, base,
                    notes="ONNX opset 17, dynamic batch; validated vs PyTorch")
        self.graph_study(onnx, base)
        fp16 = self.p("model_fp16.onnx")
        cx.onnx_to_fp16(onnx, fp16)
        self.record("EXP-007", "ort_fp16", "ort_fp16", "onnxruntime", "fp16", fp16, base,
                    notes="FP16 weights+activations; CPU EP lacks most FP16 kernels -> Cast overhead")
        ov32 = cx.onnx_to_openvino(onnx, self.p("ov_fp32/model.xml"))
        self.record("EXP-008", "openvino_fp32", "openvino_fp32", "openvino", "fp32", ov32, base)
        ov16 = cx.onnx_to_openvino(onnx, self.p("ov_fp16/model.xml"), fp16=True)
        self.record("EXP-009", "openvino_fp16_ir", "openvino_fp16ir", "openvino", "fp32", ov16, base,
                    notes="FP16-compressed weights in IR, executed at f32 on this CPU")

        # ---- Post-training quantization (calibration method study)
        for eid, method in (("EXP-010", "minmax"), ("EXP-011", "entropy"), ("EXP-012", "percentile")):
            q = bq.ort_static_int8(onnx, self.p(f"model_int8_{method}.onnx"), calib, method)
            self.record(eid, f"ptq_int8_ort_{method}", f"ort_int8_{method}", "onnxruntime", "int8", q, base,
                        notes=f"static QDQ, per-channel weights, {method} calibration, {len(calib)} train images")
        ovq = bq.openvino_int8(onnx, self.p("ov_int8/model.xml"), calib)
        self.record("EXP-013", "ptq_int8_openvino", "openvino_int8_nncf", "openvino", "int8", ovq, base,
                    notes="NNCF PTQ, mixed preset")

        # ---- Quantization-aware training
        self.qat(base, calib)

        # ---- Pruning
        self.pruning(base)

        self.pruning_long(base)

        # ---- Architecture (width) + knowledge distillation
        self.distillation(base)

        # ---- INT8 layer sensitivity
        self.sensitivity(base, calib)

        # ---- End-to-end pipeline
        self.end_to_end(base_pt, ovq)
        self.log(f"done {t.name}")
        return info

    # ----------------------------------------------------------------- stages
    def profile(self, model):
        rows = cplx.layer_breakdown(model, self.S)
        d = os.path.join(ROOT, "reports", "profiles"); os.makedirs(d, exist_ok=True)
        json.dump(rows, open(os.path.join(d, f"{self.task.name}_layers.json"), "w"), indent=1)
        with open(os.path.join(d, f"{self.task.name}_torch_profiler.txt"), "w") as f:
            f.write(cplx.torch_profiler_table(model, self.S))
        self.log(f"profiled {len(rows)} layers")

    def graph_study(self, onnx, base):
        raw = self.p("model_raw.onnx")
        cx.export_onnx(copy.deepcopy(base).eval(), raw, self.S, constant_folding=False)
        histr, nr = og.op_histogram(raw)
        hist0, n0 = og.op_histogram(onnx)
        slim = og.slim(onnx, self.p("model_slim.onnx"))
        hist1, n1 = og.op_histogram(slim)
        ortp = og.ort_optimized_graph(onnx, self.p("model_ort_opt.onnx"), "extended")
        hist2, n2 = og.op_histogram(ortp)
        g = {"raw_no_folding": {"nodes": nr, "ops": histr}, "exported": {"nodes": n0, "ops": hist0}, "onnxslim": {"nodes": n1, "ops": hist1},
             "ort_extended_fused": {"nodes": n2, "ops": hist2}}
        d = os.path.join(ROOT, "reports", "graphs"); os.makedirs(d, exist_ok=True)
        json.dump(g, open(os.path.join(d, f"{self.task.name}.json"), "w"), indent=1)
        for lvl in ("disabled", "basic", "extended", "all"):
            self.record("EXP-006", "ort_graph_opt_levels", f"ort_fp32_opt_{lvl}", "onnxruntime", "fp32", onnx,
                        base, mem=False, graph_opt=lvl, extra={"graph_opt_level": lvl},
                        notes="ORT GraphOptimizationLevel")

    def qat(self, base, calib):
        t = self.task
        cb = [torch.from_numpy(calib[i:i + 32]) for i in range(0, len(calib), 32)]
        q = fq.prepare_qat(base)
        fq.calibrate(q, cb)
        sim_before = t.evaluate(to_numpy_predictor(q))[t.primary]
        path = self.p("qat.pt")
        if os.path.exists(path):
            qf = torch.load(path, weights_only=False)
            sim_after = json.load(open(self.p("qat.json")))["sim_after"]
        else:
            fq.set_observe(q, True)
            self.log("QAT fine-tune")
            train(q, t, self.ft_epochs(), t.lr * 0.05, log=self.log, tag="/qat")
            fq.set_observe(q, False)
            sim_after = t.evaluate(to_numpy_predictor(q))[t.primary]
            qf = fq.convert_to_float(q).eval()
            torch.save(qf, path)
            json.dump({"sim_after": sim_after}, open(self.p("qat.json"), "w"))
        onnx = self.onnx(qf, "qat")
        qq = bq.ort_static_int8(onnx, self.p("qat_int8.onnx"), calib, "minmax")
        self.record("EXP-014", "qat_int8", "ort_int8_qat", "onnxruntime", "int8", qq, qf,
                    extra={"fakequant_acc_before_qat": sim_before, "fakequant_acc_after_qat": sim_after},
                    notes="QAT fine-tune (fake-quant, STE) then ORT static INT8 (minmax)")
        ovq = bq.openvino_int8(onnx, self.p("qat_ov_int8/model.xml"), calib)
        self.record("EXP-014", "qat_int8", "openvino_int8_qat", "openvino", "int8", ovq, qf)

    def pruning(self, base):
        t = self.task
        ft, lr = self.ft_epochs(), t.lr * 0.3
        # unstructured
        name = "unstructured50"
        path = self.p(name + ".pt")
        if os.path.exists(path):
            um = torch.load(path, weights_only=False)
            before = json.load(open(self.p(name + ".json")))["acc_before_ft"]
        else:
            um = pr.unstructured_prune(base, 0.5)
            before = t.evaluate(to_numpy_predictor(um))[t.primary]
            train(um, t, ft, lr, log=self.log, tag="/" + name)
            pr.make_permanent(um)
            torch.save(um, path)
            json.dump({"acc_before_ft": before}, open(self.p(name + ".json"), "w"))
        ex = {"sparsity": pr.sparsity(um), "acc_before_ft": before}
        self.record("EXP-015", "unstructured_prune_50", "pytorch_fp32", "pytorch", "fp32", path, um, extra=ex,
                    notes="global L1 unstructured 50% + fine-tune; dense kernels -> no speed-up expected")
        self.record("EXP-015", "unstructured_prune_50", "ort_fp32", "onnxruntime", "fp32", self.onnx(um, name), um,
                    extra=ex)
        # structured
        for eid, r in (("EXP-016", 0.1), ("EXP-017", 0.3), ("EXP-018", 0.5), ("EXP-019", 0.7)):
            name = f"structured{int(r * 100)}"
            path = self.p(name + ".pt")
            if os.path.exists(path):
                sm = torch.load(path, weights_only=False)
                before = json.load(open(self.p(name + ".json")))["acc_before_ft"]
            else:
                sm = pr.structured_prune(base, r, self.S)
                before = t.evaluate(to_numpy_predictor(sm))[t.primary]
                train(sm, t, ft, lr, log=self.log, tag="/" + name)
                torch.save(sm, path)
                json.dump({"acc_before_ft": before}, open(self.p(name + ".json"), "w"))
            ex = {"prune_ratio": r, "acc_before_ft": before}
            self.record(eid, f"structured_prune_{int(r * 100)}", "pytorch_fp32", "pytorch", "fp32", path, sm,
                        extra=ex, notes=f"L1 channel pruning {int(r * 100)}% per layer + {ft}-epoch fine-tune")
            on = self.onnx(sm, name)
            self.record(eid, f"structured_prune_{int(r * 100)}", "ort_fp32", "onnxruntime", "fp32", on, sm, extra=ex)
            if r in (0.3, 0.5):
                calib = t.calibration_batch()
                q = bq.openvino_int8(on, self.p(f"{name}_ov_int8/model.xml"), calib)
                self.record("EXP-022", "combined_prune_int8", f"prune{int(r * 100)}_openvino_int8", "openvino",
                            "int8", q, sm, extra=ex, notes="structured pruning + fine-tune -> NNCF INT8")
                q2 = bq.ort_static_int8(on, self.p(f"{name}_int8.onnx"), calib, "minmax")
                self.record("EXP-022", "combined_prune_int8", f"prune{int(r * 100)}_ort_int8", "onnxruntime",
                            "int8", q2, sm, extra=ex)

    def pruning_long(self, base):
        """EXP-027: same structured pruning, but fine-tuned for the full training budget —
        separates 'capacity lost' from 'not enough recovery training'."""
        t = self.task
        for r in (0.5, 0.7):
            name = f"structured{int(r * 100)}_longft"
            path = self.p(name + ".pt")
            if os.path.exists(path):
                sm = torch.load(path, weights_only=False)
            else:
                sm = pr.structured_prune(base, r, self.S)
                train(sm, t, t.epochs, t.lr * 0.3, log=self.log, tag="/" + name)
                torch.save(sm, path)
            ex = {"prune_ratio": r, "finetune_epochs": t.epochs}
            self.record("EXP-027", f"structured_prune_{int(r * 100)}_long_ft", "pytorch_fp32", "pytorch", "fp32",
                        path, sm, extra=ex, notes=f"{int(r * 100)}% channel pruning + {t.epochs}-epoch fine-tune")
            self.record("EXP-027", f"structured_prune_{int(r * 100)}_long_ft", "ort_fp32", "onnxruntime", "fp32",
                        self.onnx(sm, name), sm, extra=ex)

    def run_stage(self, stage):
        t = self.task
        t.data()
        base, _ = self.train_or_load("baseline", lambda: t.build(1.0), t.epochs, t.lr)
        self.ref_fn = to_numpy_predictor(base)
        getattr(self, stage)(base)

    def distillation(self, base):
        t = self.task
        s0, m0 = self.train_or_load("student_w050_nokd", lambda: t.build(0.5), t.epochs, t.lr)
        self.record("EXP-020", "width_0.5_no_kd", "pytorch_fp32", "pytorch", "fp32", self.p("student_w050_nokd.pt"),
                    s0, notes="architecture: 0.5x width, trained from scratch on labels only")
        self.record("EXP-020", "width_0.5_no_kd", "ort_fp32", "onnxruntime", "fp32",
                    self.onnx(s0, "student_w050_nokd"), s0)
        s1, m1 = self.train_or_load("student_w050_kd", lambda: t.build(0.5), t.epochs, t.lr,
                                    teacher=base, kd_alpha=0.5)
        self.record("EXP-021", "width_0.5_kd", "pytorch_fp32", "pytorch", "fp32", self.p("student_w050_kd.pt"),
                    s1, notes="same student, 0.5*task loss + 0.5*distillation loss from FP32 teacher")
        self.record("EXP-021", "width_0.5_kd", "ort_fp32", "onnxruntime", "fp32",
                    self.onnx(s1, "student_w050_kd"), s1)

    def sensitivity(self, base, calib):
        t = self.task
        cb = [torch.from_numpy(calib[i:i + 32]) for i in range(0, len(calib), 32)]
        fp = t.evaluate(to_numpy_predictor(base))[t.primary]
        layers = [n for n, m in base.named_modules() if type(m) in (torch.nn.Conv2d, torch.nn.Linear)]
        rows = []
        for name in layers:
            q = fq.prepare_qat(base, only=name)
            fq.calibrate(q, cb)
            v = t.evaluate(to_numpy_predictor(q))[t.primary]
            rows.append({"layer": name, "metric": v, "delta": v - fp})
        qa = fq.prepare_qat(base)
        fq.calibrate(qa, cb)
        allq = t.evaluate(to_numpy_predictor(qa))[t.primary]
        sign = 1 if t.higher_is_better else -1
        rows.sort(key=lambda r: sign * r["delta"])
        d = os.path.join(ROOT, "reports", "sensitivity"); os.makedirs(d, exist_ok=True)
        json.dump({"fp32": fp, "all_int8_sim": allq, "layers": rows, "metric": t.primary},
                  open(os.path.join(d, f"{t.name}.json"), "w"), indent=1)
        self.log(f"sensitivity: fp32={fp:.2f} all-int8-sim={allq:.2f} worst layer {rows[0]['layer']} "
                 f"({rows[0]['delta']:+.2f})")

    def end_to_end(self, base_pt, ov_int8):
        """Camera-frame pipeline: capture(copy) -> preprocess -> inference -> postprocess."""
        t = self.task
        rng = np.random.default_rng(0)
        src = t.data()["val"]["x"][:40]
        frames = [np.clip(cv2_resize(f[:, :, ::-1], (640, 480)).astype(np.int16) +
                          rng.integers(-6, 7, (480, 640, 3)), 0, 255).astype(np.uint8) for f in src]
        post = {"custom_cls": pp.classify, "seg_unet": pp.segment, "det_centernet": pp.detect,
                "fan_kp": pp.keypoints}[t.name]
        onnx = self.p("model.onnx")
        configs = [("naive: numpy pre + PyTorch eager FP32", "numpy_naive", "pytorch", base_pt, "fp32"),
                   ("opencv blob + ORT FP32", "opencv_blob", "onnxruntime", onnx, "fp32"),
                   ("uint8 resize+LUT + OpenVINO FP32", "uint8_resize_lut", "openvino", self.p("ov_fp32/model.xml"), "fp32"),
                   ("opencv blob + OpenVINO INT8", "opencv_blob", "openvino", ov_int8, "int8")]
        out = {"task": t.name, "frame": "640x480 BGR uint8", "pipelines": [], "preprocess_variants": {}}
        ref = PRE["numpy_naive"](frames[0], self.S)
        for k, fn in PRE.items():
            ts = []
            for _ in range(5):
                for f in frames:
                    t0 = time.perf_counter(); fn(f, self.S); ts.append(time.perf_counter() - t0)
            out["preprocess_variants"][k] = {"ms": float(np.median(ts) * 1e3),
                                             "max_abs_diff_vs_naive": float(np.abs(fn(frames[0], self.S) - ref).max())}
        for label, pre, backend, path, prec in configs:
            m = OptimizedModel(path, backend, prec).load()
            st = {"capture": [], "preprocess": [], "inference": [], "postprocess": []}
            for f in frames[:5]:
                post(m.infer(PRE[pre](f, self.S)))
            for _ in range(5):
                for f in frames:
                    t0 = time.perf_counter(); fr = f.copy(); t1 = time.perf_counter()
                    x = PRE[pre](fr, self.S); t2 = time.perf_counter()
                    y = m.infer(x); t3 = time.perf_counter()
                    post(y); t4 = time.perf_counter()
                    for k, a, b in (("capture", t0, t1), ("preprocess", t1, t2), ("inference", t2, t3),
                                    ("postprocess", t3, t4)):
                        st[k].append((b - a) * 1e3)
            stages = {k: float(np.median(v)) for k, v in st.items()}
            total = float(np.median(np.sum([st[k] for k in st], 0)))
            out["pipelines"].append({"label": label, "backend": backend, "precision": prec, "stages_ms": stages,
                                     "end_to_end_ms": total, "fps": 1000 / total})
            self.log(f"   e2e {label:<42} {total:.3f} ms  ({1000 / total:.0f} FPS)  {stages}")
        d = os.path.join(ROOT, "reports", "end_to_end"); os.makedirs(d, exist_ok=True)
        json.dump(out, open(os.path.join(d, f"{t.name}.json"), "w"), indent=1)


def cv2_resize(img, wh):
    import cv2
    return cv2.resize(img, wh, interpolation=cv2.INTER_LINEAR)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="all")
    ap.add_argument("--stage", help="run a single stage (e.g. pruning_long) on cached baselines")
    a = ap.parse_args()
    names = list(registry.TASKS) if a.task == "all" else a.task.split(",")
    for n in names:
        Runner(n).run_stage(a.stage) if a.stage else Runner(n).run()
