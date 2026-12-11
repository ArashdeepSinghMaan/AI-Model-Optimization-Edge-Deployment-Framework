"""Experiment tracking (spec section 31/32): every record carries model hash, git commit,
config, dataset version, hardware and software environment."""
import hashlib
import json
import os
import platform
import subprocess
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results", "results.jsonl")


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                                       stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return "unknown"


def hardware():
    cpu = "unknown"
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip(); break
    except OSError:
        pass
    return {"device": "cpu", "cpu": cpu, "logical_cores": os.cpu_count(),
            "threads_used": int(os.environ.get("AMO_THREADS", "2")), "machine": platform.machine()}


def software():
    v = {"python": platform.python_version()}
    for mod in ("torch", "onnx", "onnxruntime", "openvino", "nncf", "torch_pruning", "numpy", "cv2"):
        try:
            v[mod] = __import__(mod).__version__
        except Exception:
            pass
    return v


def file_hash(path):
    if path is None or not os.path.exists(path):
        return None
    h = hashlib.sha256()
    paths = [path] + ([path[:-4] + ".bin"] if path.endswith(".xml") else [])
    for p in paths:
        if os.path.exists(p):
            h.update(open(p, "rb").read())
    return h.hexdigest()[:16]


_ENV = None


def env():
    global _ENV
    if _ENV is None:
        _ENV = {"git_commit": git_commit(), "hardware": hardware(), "software": software()}
    return _ENV


def log_record(rec: dict):
    rec = dict(rec)
    rec["timestamp"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    rec.update(env())
    os.makedirs(os.path.dirname(RESULTS), exist_ok=True)
    with open(RESULTS, "a") as f:
        f.write(json.dumps(rec) + "\n")
    d = os.path.join(ROOT, "experiments", f"{rec['exp_id']}_{rec['exp_name']}")
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, f"{rec['task']}__{rec['variant']}.json"), "w") as f:
        json.dump(rec, f, indent=2)
    return rec


def load_records(path=RESULTS):
    if not os.path.exists(path):
        return []
    recs = {}
    for line in open(path):
        r = json.loads(line)
        recs[(r["exp_id"], r["exp_name"], r["task"], r["variant"])] = r  # last write wins
    return list(recs.values())
