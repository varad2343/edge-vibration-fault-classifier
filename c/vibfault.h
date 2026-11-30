/*
 * vibfault - integer-only vibration fault classifier for small MCUs.
 * No floating point, no libm, no heap. C99 + <stdint.h>.
 */
#ifndef VIBFAULT_H
#define VIBFAULT_H

#include <stdint.h>
#include "model_data.h"

typedef struct {
    int16_t re[VF_N];
    int16_t im[VF_N];
} vf_workspace_t;           /* 4 KiB for N = 1024; caller owns it (e.g. static) */

typedef struct {
    int16_t features[VF_NF];  /* log2 band energies, Q8 */
    int8_t  input_q[VF_NF];   /* quantised network input */
    int32_t logits[VF_NC];    /* final-layer accumulators */
    int     cls;              /* argmax of logits, first index wins ties */
} vf_result_t;

/* Window + FFT + band energies + log2 for one frame. */
void vf_features(const int16_t samples[VF_N], vf_workspace_t *ws, int16_t features[VF_NF]);

/* Full pipeline: samples -> class index (0..VF_NC-1). Fills *out. */
int vf_classify(const int16_t samples[VF_N], vf_workspace_t *ws, vf_result_t *out);

#endif
