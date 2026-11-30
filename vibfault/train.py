"""Train, quantise, export C header and measure everything.

    python -m vibfault.train            # writes c/model_data.h and results/metrics.json
"""
from __future__ import annotations

import json
import platform
from pathlib import Path

import numpy as np

from . import CLASSES
from .cbuild import arm_size, arm_tool, arm_undefined_symbols, build_arm_object, build_host, run_host
from .export import write_header
from .fixedpoint import N_FEATURES
from .model import int_forward
from .pipeline import evaluate, run

ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    trained = run()
    metrics = {"classes": list(CLASSES), "n_train": int(len(trained.train.labels)),
               "tests": evaluate(trained)}

    header = ROOT / "c" / "generated" / "model_data.h"
    write_header(trained.qm, header)
    build = ROOT / "build"
    build.mkdir(exist_ok=True)
    exe = build_host(header.parent, build)
    c_check = {}
    for name, s in trained.tests.items():
        cls, logits, feats, xq = run_host(exe, s.frames, build, N_FEATURES, len(CLASSES))
        py_logits, py_cls = int_forward(trained.qm, s.x_q)
        c_check[name] = {
            "frames": int(len(cls)),
            "features_identical": bool(np.array_equal(feats, s.feats)),
            "input_q_identical": bool(np.array_equal(xq, s.x_q)),
            "logits_identical": bool(np.array_equal(logits, py_logits)),
            "class_identical": bool(np.array_equal(cls, py_cls)),
        }
    metrics["c_vs_python"] = c_check
    if arm_tool("gcc"):
        obj = build_arm_object(header.parent, build)
        undef = arm_undefined_symbols(obj)
        metrics["cortex_m0plus"] = {"sizes_bytes": arm_size(obj), "undefined_symbols": undef}
    metrics["host"] = f"{platform.system()} {platform.machine()} / Python {platform.python_version()}"

    out = ROOT / "results" / "metrics.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(metrics, indent=2) + "\n", encoding="ascii", newline="\n")
    for name, m in metrics["tests"].items():
        print(f"{name:20s} float={m['acc_float']:.4f} int8={m['acc_int8']:.4f} "
              f"agree={m['float_int8_agreement']:.4f} C-bit-exact={all(c_check[name].values())}")
    if "cortex_m0plus" in metrics:
        print("cortex-m0+:", metrics["cortex_m0plus"])
    print(f"wrote {header.relative_to(ROOT)} and {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
