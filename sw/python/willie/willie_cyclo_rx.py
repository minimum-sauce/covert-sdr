import numpy as np

N = 100_000  # samples per measurement


def measure_cyclo(x, order=2):
    # Cyclostationary feature: how much one frequency stands out in x^order.
    # Noise gives a flat spectrum (small value), BPSK (order 2) or QPSK (order 4)
    # gives a sharp line (large value). Needs no knowledge of Alice's signal.
    x = np.asarray(x) - np.mean(x)                   # remove the DC offset from the SDR
    spectrum = np.abs(np.fft.fft(x ** order)) ** 2   # power spectrum of x^order, BPSK data disappears when squared
    return np.max(spectrum) / np.median(spectrum)    # strongest line compared to the typical level


def calibrate(sdr, n=200, pfa=0.01, order=2):
    # Find the threshold from real noise. Alice must be silent while this runs.
    stats = [measure_cyclo(sdr.rx(), order) for _ in range(n)]  # n measurements of noise only
    return np.quantile(stats, 1 - pfa)                          # noise exceeds this only pfa of the time (1 %)
