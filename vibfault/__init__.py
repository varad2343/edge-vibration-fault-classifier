"""Edge vibration fault classifier: synthetic data, integer DSP, int8 MLP, C export."""

FS_HZ = 4096          # sample rate of the (simulated) accelerometer ADC
N_FFT = 1024          # samples per analysis frame (250 ms)
CLASSES = ("healthy", "imbalance", "misalignment", "bearing_outer_race")
