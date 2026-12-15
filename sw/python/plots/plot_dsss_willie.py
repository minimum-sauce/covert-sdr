import glob, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common.config import FS, FC
from willie.willie_rx import measure_power

os.makedirs("graphs", exist_ok=True)
CH = 4096      # chunk size for the power-vs-time trace
NFFT = 256

for path in sorted(glob.glob("willie_captures/*.npz")):
    d = np.load(path)
    iq = d["samples"]
    fs = float(d["sample_rate"]) if "sample_rate" in d.files else float(FS)
    fc = float(d["fc"]) if "fc" in d.files else float(FC)
    thr = float(d["threshold"]) if "threshold" in d.files else None

    # power per chunk, same measure as Willie's detector
    n = len(iq) // CH
    chunks = iq[: n * CH].reshape(n, CH)
    pwr = np.array([measure_power(c) for c in chunks])
    t_ms = (np.arange(n) * CH / fs) * 1e3

    p = int(np.argmax(pwr)) * CH
    burst = iq[max(0, p - 8 * CH): p + 8 * CH]
    noise = iq[:16384]                       # pre-trigger buffers, before the hit

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4))
    w = np.hanning(NFFT)

    a1.psd(noise, NFFT=NFFT, Fs=fs, Fc=fc, window=w, label="before detection")
    a1.psd(burst, NFFT=NFFT, Fs=fs, Fc=fc, window=w, label="around detection")
    a1.xaxis.set_major_formatter(lambda v, _: f"{v/1e6:.2f}")
    a1.set_xlabel("Frequency (MHz)")
    a1.set_title("Willie spectrum")
    a1.legend()

    a2.plot(t_ms, pwr, lw=1)
    if thr is not None:
        a2.axhline(thr, ls="--", c="r", label="threshold")
        a2.legend()
    a2.set_xlabel("Time (ms)")
    a2.set_ylabel("Power (detector units)")
    a2.set_title("Power over time")

    fig.suptitle(os.path.basename(path))
    fig.tight_layout()

    base = os.path.join("graphs", os.path.basename(path).replace(".npz", ""))
    fig.savefig(base + ".pdf")
    fig.savefig(base + ".png", dpi=200)
    plt.close(fig)
    print(f"Saved {base}.pdf/.png")