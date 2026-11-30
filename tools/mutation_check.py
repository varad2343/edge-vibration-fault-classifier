"""Inject known bugs one at a time and confirm the test suite catches each.

    python tools/mutation_check.py

Each mutation patches one source file, runs the full test command, requires
pytest exit code 1 (tests failed - not a collection or usage error), then
restores the original file byte for byte. Exits non-zero if any bug survives.
"""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

MUTATIONS = [
    ("C FFT: drop rounding in the twiddle multiply",
     "c/vibfault.c",
     "int32_t tr = rshift_round32(b_r * c + b_i * s, 15);",
     "int32_t tr = (b_r * c + b_i * s) >> 15;"),
    ("C MLP: hidden-layer ReLU clamp lets negatives through",
     "c/vibfault.c",
     "(int64_t)acc * mult, shift), 0, 127);",
     "(int64_t)acc * mult, shift), -128, 127);"),
    ("C log2: off-by-one in the mantissa shift",
     "c/vibfault.c",
     "(v >> (e - 8))",
     "(v >> (e - 7))"),
    ("Python requantisation: shift one bit too far",
     "vibfault/model.py",
     "rshift_round(acc * qm.req_mult[i], qm.req_shift[i])",
     "rshift_round(acc * qm.req_mult[i], qm.req_shift[i] + 1)"),
    ("Signal model: misalignment loses its strong 2x component",
     "vibfault/signals.py",
     "a = (a1, a1 * rng.uniform(1.2, 2.5), a1 * rng.uniform(0.4, 1.0))",
     "a = (a1, a1 * rng.uniform(0.03, 0.12), a1 * rng.uniform(0.4, 1.0))"),
]


def run_suite() -> tuple[int, str]:
    res = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"],
                         cwd=ROOT, capture_output=True, text=True)
    return res.returncode, res.stdout + res.stderr


def main() -> int:
    survived = 0
    for desc, rel, old, new in MUTATIONS:
        path = ROOT / rel
        original = path.read_bytes()
        text = original.decode("utf-8")
        assert text.count(old) == 1, f"mutation anchor not unique/found in {rel}: {old!r}"
        try:
            path.write_bytes(text.replace(old, new).encode("utf-8"))
            code, out = run_suite()
        finally:
            path.write_bytes(original)
        failed = sorted(set(re.findall(r"^FAILED (\S+)", out, re.M)))
        caught = code == 1 and failed
        survived += not caught
        print(f"[{'CAUGHT' if caught else 'SURVIVED'}] {desc}  (exit {code}, {len(failed)} failing tests)")
        for name in failed[:4]:
            print(f"      {name}")
        if len(failed) > 4:
            print(f"      ... and {len(failed) - 4} more")
    code, _ = run_suite()
    print(f"clean tree after restore: pytest exit {code}")
    return 1 if survived or code != 0 else 0


if __name__ == "__main__":
    raise SystemExit(main())
