# edge-vibration-fault-classifier

![edge-vibration-fault-classifier technical overview](docs/figure.jpg)

Motor vibration fault classification for a small microcontroller, using integer arithmetic from the ADC sample to the class index. The Python integer model and the exported C code agree bit for bit.

> **All data in this project is synthetic.** The signals come from simplified textbook fault signatures generated in `vibfault/signals.py`. No real machine was measured, and the accuracy figures below say nothing about performance on real motors.

## Features

- **Synthetic data generator.** It produces four classes:
  - `healthy`
  - `imbalance`, with a dominant 1x running-speed component
  - `misalignment`, with strong 2x/3x components
  - `bearing_outer_race`, with impacts at about 3.58x shaft speed, each ringing a 1.1 to 1.6 kHz resonance

  Shaft speed, SNR, phase, sensor gain (0.7 to 1.3) and impact jitter all vary. Frames are int16, 1024 samples at 4096 Hz.
- **Integer feature pipeline** (`vibfault/fixedpoint.py`):
  1. Q15 Hann window.
  2. Radix-2 complex FFT with Q15 twiddles, 1/2 scaling per stage and saturating int16 storage.
  3. Power spectrum.
  4. 24 band energies: 16 x 8 Hz bands up to 132 Hz, then 8 log-spaced bands up to 2048 Hz.
  5. Piecewise-linear log2 in Q8.
- **Model.** A small MLP (24-32-16-4, ReLU) is trained with scikit-learn. Post-training int8 quantisation uses:
  - symmetric int8 weights;
  - int32 biases;
  - per-feature integer input scaling;
  - fixed-point requantisation multipliers (int32 multiplier plus shift).

  The ReLU is folded into the clamp.
- **Dependency-free C99** (`c/vibfault.c`). It has no floating point, no libm, no heap and no division. The caller owns a 4 KiB workspace. All tables and weights are generated into `c/generated/model_data.h`.
- **Bit-exactness check.** The tests compile the C with the host GCC (`-Wall -Wextra -Wpedantic -Wconversion -Werror`) and run every held-out frame through it. They compare features, quantised inputs, logits and class against the Python integer model.
- **Cortex-M0+ compile check.** The tests build with `arm-none-eabi-gcc -mcpu=cortex-m0plus -mthumb -Os -Werror` and fail on any undefined float or division helper symbols.
- **Bug-injection check.** `tools/mutation_check.py` injects five known bugs one at a time and confirms the suite fails for each.

## How to run

Requirements: Python 3.12 with the packages in `requirements.txt`, a host C compiler (`$CC`, else `gcc` on `PATH`) and, optionally, `arm-none-eabi-gcc` on `PATH`.

```sh
pip install -r requirements.txt

# the one command: all tests (exit code != 0 on any failure)
python -m pytest

# retrain, regenerate c/generated/model_data.h, rebuild C, write results/metrics.json
python -m vibfault.train

# inject 5 bugs one at a time and confirm each is caught
python tools/mutation_check.py
```

If `arm-none-eabi-gcc` is missing, the ARM tests are skipped. Set `REQUIRE_ARM=1` (CI does this) to make a missing toolchain an error.

Using the classifier from firmware:

```c
#include "vibfault.h"            /* add c/ and c/generated/ to the include path */
static vf_workspace_t ws;        /* 4 KiB */
vf_result_t r;
int cls = vf_classify(adc_frame /* int16_t[1024] */, &ws, &r);
```

## Measured results

These come from `python -m vibfault.train` on Windows x86-64 with Python 3.12.10, scikit-learn 1.9.1 and GCC 16.2.0. The full output is in `results/metrics.json`.

The training set has 2400 frames (600 per class) at 1200 to 3000 rpm and 10 to 30 dB SNR. Each test split has 800 frames (200 per class) and uses its own random seed.

| Test split | Condition | float acc | int8 acc | float/int8 agreement |
|---|---|---|---|---|
| in_range | 1200-3000 rpm, 10-30 dB | 0.9838 | 0.9850 | 0.9988 |
| low_snr | 1200-3000 rpm, **0-10 dB** | 0.8087 | 0.8063 | 0.9938 |
| speed_out_of_range | **600-1200 / 3000-3600 rpm**, 10-30 dB | 0.7438 | 0.7425 | 0.9988 |

int8 confusion matrices (rows are the true class, columns the predicted class, in the order healthy, imbalance, misalignment, bearing):

- in_range: `[[192,8,0,0],[3,197,0,0],[1,0,199,0],[0,0,0,200]]`
- low_snr: `[[72,90,1,37],[0,198,1,1],[0,9,191,0],[0,16,0,184]]`. At low SNR, healthy frames are often called imbalance or bearing.
- speed_out_of_range: `[[183,10,7,0],[20,105,74,1],[0,93,107,0],[1,0,0,199]]`. Imbalance and misalignment get confused. The bands are fixed in Hz, so at an unseen speed the 1x line of one class lands where the 2x line of the other class was during training.

C against Python integer model: on all 2400 held-out frames, the features, quantised inputs, logits and classes were **identical**, with 0 mismatches. The edge-case frames also matched: silence, full-scale DC of both signs, full-scale Nyquist, a saturating square wave, an impulse and full-scale noise.

Cortex-M0+ object (`arm-none-eabi-gcc` 12.2.1, `-Os`):

- `.text` is 1064 bytes.
- `.rodata` is 5890 bytes (tables and weights).
- The only undefined symbols are the 64-bit integer helpers `__aeabi_lmul`, `__aeabi_lasr`, `__aeabi_llsl` and `__aeabi_llsr`. There are no float or division helpers.

Test suite: `49 passed` (Windows, ARM toolchain present).

Bug-injection check (`python tools/mutation_check.py`): all 5 injected bugs were caught.

| Injected bug | Caught by |
|---|---|
| C FFT twiddle multiply without rounding | `test_c_bitexact` (4 tests) |
| C hidden-layer ReLU clamp lets negatives through | `test_c_bitexact` (4 tests) |
| C log2 mantissa shift off by one | `test_c_bitexact` (4 tests) |
| Python requantisation shift one bit too far | `test_c_bitexact` + `test_model` (7 tests) |
| Signal model: misalignment loses its 2x component | `test_signals::test_misalignment_has_strong_2x` |

The bug-injection check also found a real problem during development. The C build was picking up a stale `model_data.h` next to `vibfault.c`, because `#include "..."` searches the source directory before `-I` paths. The generated header now lives in `c/generated/`. The build refuses to run if a copy appears in `c/`, and `test_c_build_uses_the_supplied_header` guards against a regression.

## Limitations

- **Synthetic data only.** Real vibration has these, none of which are modelled:
  - transmission paths;
  - several simultaneous faults;
  - load-dependent behaviour;
  - non-white noise;
  - sensor mounting effects.
- **Speed generalisation is weak.** Accuracy falls to about 74 % outside the training speed range because the bands are fixed in Hz. Order tracking or speed-normalised features would be the next step. They are not implemented.
- **Low SNR.** Below 10 dB SNR the healthy class is often misclassified.
- **The ARM code was compiled but never executed.** No cycle counts or on-target timing were measured. The build is compile-only, with no linker script or startup code.
- **Accuracy is platform-dependent.** Float training (scikit-learn) may give slightly different weights on other OSes or library versions, so the exact accuracies may differ. Bit-exactness does not depend on this, because it is checked against the model trained in the same run.
- **Fixed-point accuracy.** The FFT uses Q15 twiddles, so 1.0 is stored as 32767, plus half-up rounding. Against a float FFT this leaves up to about 10 LSB of error on full-scale input.
- **Arithmetic shift assumed.** The C relies on arithmetic right shift of negative integers. A compile-time check rejects compilers that do otherwise.
- **CI not yet run.** The GitHub Actions workflow is included but has not been run.
