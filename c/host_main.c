/*
 * Host test harness (not part of the MCU library).
 * Usage: vf_host <frames.bin>
 * frames.bin holds K frames of VF_N little-endian int16 samples.
 * For each frame prints one line:
 *   cls l0..l{NC-1} f0..f{NF-1} q0..q{NF-1}
 */
#include <stdio.h>
#include <stdlib.h>
#include "vibfault.h"

int main(int argc, char **argv)
{
    static vf_workspace_t ws;
    static int16_t frame[VF_N];
    unsigned char raw[2 * VF_N];
    vf_result_t r;
    FILE *fp;
    int k;

    if (argc != 2) { fprintf(stderr, "usage: %s frames.bin\n", argv[0]); return 2; }
    fp = fopen(argv[1], "rb");
    if (!fp) { perror("fopen"); return 2; }
    while (fread(raw, 1, sizeof raw, fp) == sizeof raw) {
        for (k = 0; k < VF_N; k++)
            frame[k] = (int16_t)(uint16_t)(raw[2 * k] | (raw[2 * k + 1] << 8));
        vf_classify(frame, &ws, &r);
        printf("%d", r.cls);
        for (k = 0; k < VF_NC; k++) printf(" %ld", (long)r.logits[k]);
        for (k = 0; k < VF_NF; k++) printf(" %d", r.features[k]);
        for (k = 0; k < VF_NF; k++) printf(" %d", r.input_q[k]);
        printf("\n");
    }
    fclose(fp);
    return 0;
}
