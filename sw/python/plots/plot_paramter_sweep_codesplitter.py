"""Plots for the files written by sweep_codebook_splitter.py.

Per capture: spectrum with Alice transmitting vs silent, and Willie's energy per slot with his
threshold. Summary: Willie's detection and Bob's decoding vs Alice's TX gain, jammer off vs on.
"""
import glob
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[3]            # covert-sdr/ (adjust if needed)
IN_DIR = ROOT / "willie_captures" / "parameter_sweep_codebook_splitter"
OUT_DIR = ROOT / "graphs" / "parameter_sweep_codebook_splitter_wireless"
OUT_DIR.mkdir(parents=True, exist_ok=True)
SMOOTH = 9                                            # moving average over frequency bins (odd)

NEEDED = ("samples", "sample_rate", "fc", "tx_gain", "jammer_on", "rep", "start", "N", "T_SLOTS",
          "M_MARKER", "active", "z_willie", "threshold", "tau_best", "pd_cal", "pfa_cal",
          "pfa_best", "pmd_best", "bob_acc", "alice_vs_jammer_db", "alice_over_noise_db")


def load(path):
    with np.load(path) as d:
        if any(k not in d.files for k in NEEDED):
            return None                               # file from another experiment
        return dict(
            iq=d["samples"], fs=float(d["sample_rate"]), fc=float(d["fc"]),
            gain=float(d["tx_gain"]), jam=bool(d["jammer_on"]), rep=int(d["rep"]),
            start=int(d["start"]), N=int(d["N"]), T=int(d["T_SLOTS"]), M=int(d["M_MARKER"]),
            active=np.asarray(d["active"]).astype(bool), z=np.asarray(d["z_willie"]),
            thr=float(d["threshold"]), tau=float(d["tau_best"]),
            pd=float(d["pd_cal"]), pfa=float(d["pfa_cal"]),
            tot=float(d["pfa_best"]) + float(d["pmd_best"]), acc=float(d["bob_acc"]),
            ratio=float(d["alice_vs_jammer_db"]), over=float(d["alice_over_noise_db"]),
        )


def slots(c):
    """The T slots of the capture as a (T, N) array, DC offset removed."""
    s, M, N, T = c["start"], c["M"], c["N"], c["T"]
    x = c["iq"][s + M: s + M + T * N].reshape(T, N)
    return x - x.mean()


def avg_psd(x, fs, fc):
    """Average periodogram over the slots in x. Returns (frequency in MHz, dB)."""
    N = x.shape[1]
    w = np.hanning(N)
    X = np.fft.fftshift(np.fft.fft(x * w, axis=1), axes=1)
    p = np.mean(np.abs(X) ** 2, axis=0) / (fs * np.sum(w ** 2))
    if SMOOTH > 1:
        k = np.ones(SMOOTH) / SMOOTH
        p = np.convolve(np.pad(p, (SMOOTH // 2, SMOOTH // 2), mode="edge"), k, mode="valid")
    f = (np.fft.fftshift(np.fft.fftfreq(N, 1 / fs)) + fc) / 1e6
    return f, 10 * np.log10(p + 1e-30)


def capture_figure(c, stem):
    x, act = slots(c), c["active"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 5))

    f, p_silent = avg_psd(x[~act], c["fs"], c["fc"])
    _, p_active = avg_psd(x[act], c["fs"], c["fc"])
    a1.plot(f, p_silent, color="tab:blue", label="Alice silent")
    a1.plot(f, p_active, color="tab:red", label="Alice transmitting")
    a1.set(xlabel="Frequency (MHz)", ylabel="PSD (dB/Hz, ADC units)", title="Average spectrum per slot")
    a1.legend(loc="upper right")

    z_db = 10 * np.log10(c["z"] + 1e-30)
    t = np.arange(c["T"])
    a2.scatter(t[~act], z_db[~act], s=14, c="tab:blue", label="Alice silent")
    a2.scatter(t[act], z_db[act], s=22, c="tab:red", marker="x", label="Alice transmitting")
    a2.axhline(10 * np.log10(c["thr"]), color="k", ls="--", label="threshold (95th pct of silent slots)")
    a2.axhline(10 * np.log10(c["tau"]), color="gray", ls=":", label="best possible threshold")
    a2.set(xlabel="Slot", ylabel="Energy per slot (dB, ADC units)", title="Willie's energy per slot")
    a2.legend(loc="best", fontsize=8)

    fig.suptitle(
        f"Alice TX gain {c['gain']:.0f} dB ({c['ratio']:+.0f} dB vs jammer max, {c['over']:+.0f} dB over noise)"
        f" | jammer {'on' if c['jam'] else 'off'} | rep {c['rep']}\n"
        f"Willie detects {c['pd']:.2f} at false alarm {c['pfa']:.2f}, best PFA+PMD {c['tot']:.2f}"
        f" | Bob decodes {c['acc']:.0%}", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT_DIR / f"capture_{stem}.svg")
    plt.close(fig)


def summary_figure(rows):
    gains = sorted({r["gain"] for r in rows})
    ratio_of = {g: np.mean([r["ratio"] for r in rows if r["gain"] == g]) for g in gains}
    series = [(False, "jammer off", "tab:red"), (True, "jammer on", "tab:green")]
    panels = [("pd", 1.0, "Willie detection rate (at ~5% false alarm)", (0, 1.05), 0.05, "false alarm rate"),
              ("tot", 1.0, "Willie best PFA+PMD (1 = cannot tell)", (0, 1.3), 1.0, "cannot tell"),
              ("acc", 100.0, "Bob: messages decoded correctly (%)", (0, 105), None, None)]

    fig, axs = plt.subplots(1, 3, figsize=(17, 4.8))
    for ax, (key, mult, title, ylim, ref, ref_label) in zip(axs, panels):
        for jam, label, color in series:
            sel = [r for r in rows if r["jam"] == jam]
            if not sel:
                continue
            ax.scatter([r["gain"] for r in sel], [r[key] * mult for r in sel],
                       color=color, alpha=0.35, s=18)
            gs = sorted({r["gain"] for r in sel})
            ys = [np.mean([r[key] * mult for r in sel if r["gain"] == g]) for g in gs]
            ax.plot(gs, ys, "o-", color=color, label=label)
        if ref is not None:
            ax.axhline(ref, color="k", ls="--", label=ref_label)
        ax.set_xticks(gains)
        ax.set_xticklabels([f"{g:.0f}\n({ratio_of[g]:+.0f})" for g in gains])
        ax.set(title=title, ylim=ylim,
               xlabel="Alice TX gain (dB)\n(in brackets: Alice vs jammer max at the receiver, dB)")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "summary_vs_gain.svg")
    plt.close(fig)


paths = sorted(glob.glob(str(IN_DIR / "*.npz")))
if not paths:
    raise SystemExit(f"No captures in {IN_DIR}")

rows = []
for path in paths:
    c = load(path)
    if c is None:
        print(f"Skipping {Path(path).name} (not from sweep_codebook_splitter.py)")
        continue
    rows.append(c)
    stem = Path(path).stem
    capture_figure(c, stem)
    print(f"Saved capture_{stem}.svg")

if rows:
    summary_figure(rows)
    print("Saved summary_vs_gain.svg")