"""Plots for covert_eval.py (needs matplotlib: pip install matplotlib).

make_run_figure(data, path)   one figure per run: what Willie sees and what Bob sees
make_summary_figure(rows, path)   Willie PFA+PMD and Bob accuracy for all runs

Regenerate figures from saved IQ without touching the radio:
    python covert_plots.py covert_results/*.npz
"""
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")                      # write PNG files, no window needed
import matplotlib.pyplot as plt


def _slots(y, s, M, T, N):
    return np.asarray(y)[s + M: s + M + T * N].reshape(T, N)


def _psd(slots, fs):
    """Average periodogram over the given slots. Returns (freq in kHz, dB, arbitrary ADC units)."""
    N = slots.shape[1]
    w = np.hanning(N)
    X = np.fft.fftshift(np.fft.fft(slots * w, axis=1), axes=1)
    p = np.mean(np.abs(X) ** 2, axis=0) / (fs * np.sum(w ** 2))
    f = np.fft.fftshift(np.fft.fftfreq(N, 1 / fs))
    return f / 1e3, 10 * np.log10(p + 1e-30)


def make_run_figure(d, outpath):
    T, N, M = int(d["T_SLOTS"]), int(d["N"]), int(d["M_MARKER"])
    s, fs = int(d["start"]), float(d["fs"])
    alice_db, jammer_on = float(d["alice_db"]), bool(d["jammer_on"])
    active = np.asarray(d["active"]).astype(bool)
    msgs = np.asarray(d["msgs"]).astype(int)
    names = [str(m) for m in d["messages"]]
    z, tau = np.asarray(d["z_willie"]), float(d["tau"])
    rho, pred = np.asarray(d["rho"]), np.asarray(d["pred"]).astype(int)
    K = rho.shape[1]

    sw = _slots(d["y_willie"], s, M, T, N)
    sb = _slots(d["y_bob"], s, M, T, N)
    z_db, tau_db = 10 * np.log10(z + 1e-30), 10 * np.log10(tau + 1e-30)

    fig, ax = plt.subplots(3, 2, figsize=(14, 12))
    fig.suptitle(
        f"Alice {alice_db:+.0f} dB @Willie | jammer {'ON' if jammer_on else 'OFF'} | "
        f"Bob correct {float(d['acc']):.1%} | Willie PFA {float(d['pfa']):.2f} "
        f"PMD {float(d['pmd']):.2f} (PFA+PMD {float(d['pfa']) + float(d['pmd']):.2f})",
        fontsize=12)

    # ---- Willie: energy per slot with threshold
    a = ax[0, 0]
    t_idx = np.arange(T)
    a.scatter(t_idx[~active], z_db[~active], s=14, c="tab:blue", label="Alice silent")
    a.scatter(t_idx[active], z_db[active], s=22, c="tab:red", marker="x", label="Alice transmits")
    a.axhline(tau_db, color="k", ls="--", label="Willie's threshold")
    a.set(title="Willie: received energy per slot", xlabel="slot", ylabel="energy (dB, arb. units)")
    a.legend(loc="best", fontsize=8)

    # ---- Willie: histogram of the same energies
    a = ax[0, 1]
    bins = np.linspace(z_db.min(), z_db.max(), 40)
    a.hist(z_db[~active], bins=bins, alpha=0.6, color="tab:blue", label="Alice silent")
    a.hist(z_db[active], bins=bins, alpha=0.6, color="tab:red", label="Alice transmits")
    a.axvline(tau_db, color="k", ls="--", label="threshold")
    a.set(title="Willie: energy distributions (overlap = cannot tell)", xlabel="energy (dB, arb. units)",
          ylabel="slots")
    a.legend(loc="best", fontsize=8)

    # ---- spectra
    for a, slots, who in ((ax[1, 0], sw, "Willie (RX2)"), (ax[1, 1], sb, "Bob (RX1)")):
        for mask, color, label in ((~active, "tab:blue", "Alice silent"), (active, "tab:red", "Alice transmits")):
            if mask.any():
                f, p = _psd(slots[mask], fs)
                a.plot(f, p, color=color, label=label, lw=1)
        a.set(title=f"{who}: average spectrum per slot", xlabel="frequency offset (kHz)",
              ylabel="PSD (dB, arb. units)")
        a.legend(loc="best", fontsize=8)

    # ---- Bob: correlation of every slot against every codeword
    a = ax[2, 0]
    im = a.imshow(rho.T, aspect="auto", origin="lower", cmap="viridis",
                  extent=[-0.5, T - 0.5, -0.5, K - 0.5])
    a.scatter(t_idx[active], msgs[active], s=24, facecolors="none", edgecolors="white", lw=0.8,
              label="message Alice sent")
    a.set(title="Bob: normalized correlation with each codeword", xlabel="slot", ylabel="message")
    if K <= 20:
        a.set_yticks(range(K))
        a.set_yticklabels(names, fontsize=7)
    a.legend(loc="upper right", fontsize=8)
    fig.colorbar(im, ax=a, label="|correlation| (normalized)")

    # ---- Bob: one active slot as bars
    a = ax[2, 1]
    if active.any():
        t0 = int(np.flatnonzero(active)[0])
        colors = ["tab:green" if m == msgs[t0] else "tab:gray" for m in range(K)]
        a.bar(range(K), rho[t0], color=colors)
        if (~active).any():
            noise = float(np.mean(rho[~active].max(axis=1)))
            a.axhline(noise, color="k", ls="--", label="typical best score when Alice is silent")
            a.legend(loc="best", fontsize=8)
        a.set_xticks(range(K))
        a.set_xticklabels(names, rotation=45, ha="right", fontsize=7)
        a.set(title=f"Bob: slot {t0}, sent {names[msgs[t0]]!r}, decoded {names[pred[t0]]!r}",
              ylabel="|correlation| (normalized)")
    else:
        a.set_visible(False)

    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(outpath, dpi=130)
    plt.close(fig)


def make_summary_figure(rows, outpath):
    dbs = sorted({r["alice_db"] for r in rows})
    x, w = np.arange(len(dbs)), 0.38
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for k, (jam, label, color) in enumerate([(False, "jammer off", "tab:red"), (True, "jammer on", "tab:green")]):
        tot, acc = [], []
        for db in dbs:
            r = next((r for r in rows if r["alice_db"] == db and r["jammer_on"] == jam), None)
            tot.append(r["tot"] if r else np.nan)
            acc.append(100 * r["acc"] if r else np.nan)
        ax[0].bar(x + (k - 0.5) * w, tot, w, label=label, color=color)
        ax[1].bar(x + (k - 0.5) * w, acc, w, label=label, color=color)
    ax[0].axhline(1.0, color="k", ls="--")
    ax[0].set(title="Willie PFA+PMD (1 = cannot tell, 0 = detects Alice)", ylim=(0, 1.4))
    ax[1].set(title="Bob: messages decoded correctly (%)", ylim=(0, 105))
    for a in ax:
        a.set_xticks(x)
        a.set_xticklabels([f"{db:+.0f} dB" for db in dbs])
        a.set_xlabel("Alice power relative to jammer max, at Willie")
        a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(outpath, dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    for p in sys.argv[1:]:
        p = Path(p)
        with np.load(p) as d:
            make_run_figure(d, p.with_suffix(".png"))
        print("wrote", p.with_suffix(".png"))