"""Compile and run the C implementation (host build and Cortex-M0+ compile check)."""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import numpy as np

C_DIR = Path(__file__).resolve().parent.parent / "c"
WARN = ["-std=c99", "-Wall", "-Wextra", "-Wpedantic", "-Wconversion", "-Werror"]


def host_cc() -> str:
    """$CC if set, else gcc/cc on PATH."""
    cc = os.environ.get("CC") or shutil.which("gcc") or shutil.which("cc")
    if not cc:
        raise RuntimeError("no C compiler: set CC or put gcc on PATH")
    return cc


def _check_no_shadow_header() -> None:
    # #include "model_data.h" searches c/ before any -I path, so a stray copy there would
    # silently override the header under test.
    if (C_DIR / "model_data.h").exists():
        raise RuntimeError("c/model_data.h would shadow the header passed with -I; keep it in c/generated/")


def build_host(header_dir: Path, out_dir: Path) -> Path:
    _check_no_shadow_header()
    exe = Path(out_dir) / ("vf_host.exe" if os.name == "nt" else "vf_host")
    cmd = [host_cc(), *WARN, "-O2", f"-I{header_dir}", f"-I{C_DIR}",
           str(C_DIR / "vibfault.c"), str(C_DIR / "host_main.c"), "-o", str(exe)]
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    return exe


def run_host(exe: Path, frames: np.ndarray, work_dir: Path, nf: int, nc: int):
    """Returns (cls [M], logits [M, nc], features [M, nf], input_q [M, nf])."""
    path = Path(work_dir) / "frames.bin"
    np.asarray(frames, dtype="<i2").tofile(path)
    res = subprocess.run([str(exe), str(path)], check=True, capture_output=True, text=True)
    rows = np.array([[int(v) for v in line.split()] for line in res.stdout.strip().splitlines()],
                    dtype=np.int64)
    assert rows.shape == (len(frames), 1 + nc + 2 * nf), rows.shape
    return rows[:, 0], rows[:, 1:1 + nc], rows[:, 1 + nc:1 + nc + nf], rows[:, 1 + nc + nf:]


ARM_FLAGS = ["-mcpu=cortex-m0plus", "-mthumb", "-mfloat-abi=soft", "-Os", "-ffreestanding",
             "-ffunction-sections", "-fdata-sections"]


def arm_tool(name: str) -> str | None:
    return shutil.which(f"arm-none-eabi-{name}")


def build_arm_object(header_dir: Path, out_dir: Path) -> Path:
    _check_no_shadow_header()
    obj = Path(out_dir) / "vibfault_m0plus.o"
    cmd = [arm_tool("gcc"), *WARN, *ARM_FLAGS, f"-I{header_dir}", f"-I{C_DIR}",
           "-c", str(C_DIR / "vibfault.c"), "-o", str(obj)]
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    return obj


def arm_undefined_symbols(obj: Path) -> list[str]:
    res = subprocess.run([arm_tool("nm"), "-u", str(obj)], check=True, capture_output=True, text=True)
    return [line.split()[-1] for line in res.stdout.splitlines() if line.strip()]


def arm_size(obj: Path) -> dict:
    res = subprocess.run([arm_tool("size"), "-A", str(obj)], check=True, capture_output=True, text=True)
    sizes = {}
    for line in res.stdout.splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[0].startswith(".") and parts[1].isdigit():
            sizes[parts[0]] = int(parts[1])
    text = sum(v for k, v in sizes.items() if k.startswith(".text"))
    rodata = sum(v for k, v in sizes.items() if k.startswith(".rodata"))
    return {"text": text, "rodata": rodata}
