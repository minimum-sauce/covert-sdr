"""Gain sweep, wireless, one 2x2 SDR: how Bob's decoding error and Willie's detection depend on
Alice's TX gain AND the jammer's TX gain.

  TX1 (chan 0) = Alice (antenna)       RX1 (chan 0) = Bob    (antenna)
  TX2 (chan 1) = jammer (antenna)      RX2 (chan 1) = Willie (antenna)

For every (jammer TX gain, Alice TX gain) pair the capture is repeated REPEATS times and the
results are averaged. A jammer gain of None means the jammer is off.

Deterministic: repeat r always uses the seed SEED + r, so the message schedule, the jammer noise
and the codebooks are IDENTICAL at every gain pair (common random numbers). Differences between
gain settings are then caused by the gains, not by a different random draw. Set SEED = None for
fresh randomness. (Re-using codebooks across captures is fine for a lab measurement because each
capture is evaluated on its own.)

Per capture: a period of T_SLOTS slots of N samples. The jammer sends Gaussian noise with a random
power per slot (uniform in [0, max]); Alice sends a fresh codebook word in random slots. Two keyed
markers (one per TX channel) at the start of each period are only used by this harness to find the
slot grid; they are excluded from Willie's and Bob's data. If no marker is found the capture is
counted as "sync lost".

Calibration (once, at the highest gains): measures how loud Alice and the jammer arrive at Bob and
at Willie, so every result can be labelled with "Alice vs jammer max" in dB.
"""
import csv
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import adi
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common.config import SDR1_IP, FC, MESSAGES
from alice.settings import FS, DAC_SCALE
from common.keyed import gaussian_codeword
from common.codebook_link import KEY, SYNC_INDEX, N, PAPR_BACKOFF, make_codebook

# ---------------- sweep ----------------
ALICE_TX_GAINS = [-20, -30, -40, -50, -60]      # dB
JAMMER_TX_GAINS = [None, -20, -40, -60]         # dB, None = jammer off
REPEATS = 5                                      # captures per gain pair
SEED = 1234                                      # None = random every time
SWEEP_MESSAGES = MESSAGES[:3]                    # must be entries of common.config.MESSAGES
RX_GAIN_BOB = 30                                 # dB, manual gain
RX_GAIN_WILLIE = 30
OUT_DIR = Path("covert_gain_sweep")

# ---------------- slot structure ----------------
T_SLOTS = 1024
P_ACTIVE = 0.5                                   # probability that Alice transmits in a slot
M_MARKER = 50000                                 # long marker so it survives low TX gains
MARKER_SLOT = 2**50                              # never collides with the per-slot indices
MARKER_QUALITY_MIN = 10.0
CAL_REPEATS = 4
SETTLE = 0.3                                     # seconds after changing gains
ADC_FULL_SCALE = 2048                            # AD9361 RX samples are 12 bit
SAT_FRACTION = 0.9

GA_REF = max(ALICE_TX_GAINS)
GJ_REF = max(g for g in JAMMER_TX_GAINS if g is not None)
L_PERIOD = M_MARKER + T_SLOTS * N
A0 = DAC_SCALE / PAPR_BACKOFF                    # RMS of a full-level digital buffer
MARKER_A = gaussian_codeword(KEY, MARKER_SLOT, SYNC_INDEX, M_MARKER, 1.0)       # on Alice's channel
MARKER_J = gaussian_codeword(KEY, MARKER_SLOT + 1, SYNC_INDEX, M_MARKER, 1.0)   # on the jammer's channel


# ---------------- hardware ----------------
def configure(dev):
    dev.tx_enabled_channels = [0, 1]
    dev.rx_enabled_channels = [0, 1]
    dev.loopback = 0
    dev.sample_rate = int(FS)
    dev.tx_rf_bandwidth = int(FS)
    dev.rx_rf_bandwidth = int(FS)
    dev.tx_lo = int(FC)
    dev.rx_lo = int(FC)
    dev.gain_control_mode_chan0 = "manual"       # AGC would change the level between slots
    dev.gain_control_mode_chan1 = "manual"
    dev.rx_hardwaregain_chan0 = RX_GAIN_BOB
    dev.rx_hardwaregain_chan1 = RX_GAIN_WILLIE
    dev.rx_buffer_size = 2 * L_PERIOD


def peak_fraction(y):
    return float(max(np.max(np.abs(y.real)), np.max(np.abs(y.imag))) / ADC_FULL_SCALE)


def capture(dev, ga, gj, alice_buf, jammer_buf):
    """Cyclic TX (Alice on TX1 at gain ga, jammer on TX2 at gain gj); returns (RX1, RX2) captures."""
    dev.tx_hardwaregain_chan0 = ga
    dev.tx_hardwaregain_chan1 = gj
    dev.tx_destroy_buffer()
    dev.tx_cyclic_buffer = True
    dev.tx([alice_buf, jammer_buf])
    time.sleep(SETTLE)
    dev.rx()                                     # discard one buffer while the TX settles
    ys = dev.rx()
    dev.tx_destroy_buffer()
    return ys[0], ys[1]


# ---------------- calibration ----------------
def calibrate(dev, rng):
    zeros = np.zeros(L_PERIOD, dtype=np.complex64)

    def noise():
        x = (rng.standard_normal(L_PERIOD) + 1j * rng.standard_normal(L_PERIOD)) / np.sqrt(2)
        return (A0 * x).astype(np.complex64)

    def power(y, what, rx):
        if peak_fraction(y) > SAT_FRACTION:
            raise RuntimeError(f"{rx} saturates ({what}). Lower the highest Alice or jammer TX gain, "
                               f"or the RX gain, and run again.")
        return float(np.mean(np.abs(y - np.mean(y)) ** 2))

    meas = {"n": [], "a": [], "j": []}
    for _ in range(CAL_REPEATS):                 # interleaved, so slow drift cancels
        for key, a_buf, j_buf, what in (("n", zeros, zeros, "nothing sent"),
                                        ("a", noise(), zeros, "Alice only"),
                                        ("j", zeros, noise(), "jammer only")):
            yb, yw = capture(dev, GA_REF, GJ_REF, a_buf, j_buf)
            meas[key].append([power(yb, what, "Bob's RX"), power(yw, what, "Willie's RX")])
    n, a, j = (np.mean(meas[k], axis=0) for k in ("n", "a", "j"))     # each is [Bob, Willie]

    lim = 3 * n * np.sqrt(2.0 / (CAL_REPEATS * 2 * L_PERIOD))         # resolution of the calibration
    cal, clamped = {}, []
    for i, rx in enumerate(("bob", "w")):
        cal[f"n_{rx}"] = n[i]
        for name, arr in (("pa", a), ("pj", j)):
            val = arr[i] - n[i]
            if val < lim[i]:                     # below what can be measured: use the limit as a bound
                val = lim[i]
                clamped.append(f"{name}_{rx}")
            cal[f"{name}_{rx}"] = val

    db = lambda p, nn: 10 * np.log10(p / nn)
    mk = lambda k: "<" if k in clamped else " "
    print(f"Calibration at Alice gain {GA_REF} dB, jammer gain {GJ_REF} dB "
          f"(dB above each receiver's noise floor, full digital level):")
    print(f"  Alice  -> Bob {mk('pa_bob')}{db(cal['pa_bob'], cal['n_bob']):6.1f} | "
          f"Alice  -> Willie {mk('pa_w')}{db(cal['pa_w'], cal['n_w']):6.1f}")
    print(f"  jammer -> Bob {mk('pj_bob')}{db(cal['pj_bob'], cal['n_bob']):6.1f} | "
          f"jammer -> Willie {mk('pj_w')}{db(cal['pj_w'], cal['n_w']):6.1f}")
    if clamped:
        print("  ('<' = below the calibration's resolution, an upper bound; ratios using it are rough)")
    return cal


def ratio_db(cal, rx, ga, gj):
    """Alice relative to the jammer's maximum at receiver rx ('bob' or 'w'), in dB."""
    return 10 * np.log10(cal[f"pa_{rx}"] / cal[f"pj_{rx}"]) + (ga - GA_REF) - (gj - GJ_REF)


# ---------------- TX buffers ----------------
def build_tx(jammer_on, rng, slot_base):
    """Both buffers are full level digitally; the TX gains set the real power."""
    cb = make_codebook()
    active = rng.random(T_SLOTS) < P_ACTIVE
    msgs = rng.choice([MESSAGES.index(m) for m in SWEEP_MESSAGES], T_SLOTS)

    alice = np.zeros((T_SLOTS, N), dtype=complex)
    for t in range(T_SLOTS):
        if active[t]:                            # fresh codebook: slot_base + t
            alice[t] = A0 * cb.encode(slot_base + t, int(msgs[t]))        # unit-variance codeword
    alice_buf = np.concatenate([A0 * MARKER_A, alice.ravel()])

    jam = np.zeros((T_SLOTS, N), dtype=complex)
    if jammer_on:
        pj = rng.uniform(0.0, 1.0, T_SLOTS)      # per-slot jammer power, unknown to Alice
        g = (rng.standard_normal((T_SLOTS, N)) + 1j * rng.standard_normal((T_SLOTS, N))) / np.sqrt(2)
        jam = A0 * np.sqrt(pj)[:, None] * g
    jammer_buf = np.concatenate([A0 * MARKER_J, jam.ravel()])

    return alice_buf.astype(np.complex64), jammer_buf.astype(np.complex64), active, msgs


# ---------------- harness: find the slot grid ----------------
def find_start(y, marker):
    nfft = 1 << int(np.ceil(np.log2(len(y) + len(marker))))
    c = np.fft.ifft(np.fft.fft(y, nfft) * np.conj(np.fft.fft(marker, nfft)))
    corr = np.abs(c[: len(y) - L_PERIOD + 1])    # only starts with a full period after them
    s = int(np.argmax(corr))
    return s, float(corr[s] / (np.median(corr) + 1e-12))


def align(y_bob, y_willie):
    """Both RX channels share one clock, so the best of the four marker detections gives the grid."""
    best_s, best_q = 0, 0.0
    for y in (y_bob, y_willie):
        for marker in (MARKER_A, MARKER_J):
            s, q = find_start(y, marker)
            if q > best_q:
                best_s, best_q = s, q
    return best_s, best_q


def to_slots(y, s):
    return y[s + M_MARKER: s + L_PERIOD].reshape(T_SLOTS, N)


# ---------------- Bob ----------------
def bob_decode(slots, slot_base):
    cb = make_codebook()
    K = len(MESSAGES)
    raw = np.zeros((T_SLOTS, K))
    for t in range(T_SLOTS):
        for m in range(K):
            raw[t, m] = np.abs(np.vdot(cb.encode(slot_base + t, m), slots[t]))
    return np.argmax(raw, axis=1)


# ---------------- Willie ----------------
def _best_threshold(z_idle, z_act):
    zi, za = np.sort(z_idle), np.sort(z_act)
    cands = np.concatenate([zi, za])
    pfa = 1 - np.searchsorted(zi, cands, side="right") / len(zi)
    pmd = np.searchsorted(za, cands, side="right") / len(za)
    return cands[np.argmin(pfa + pmd)]


def willie_eval(slots, active):
    z = np.mean(np.abs(slots) ** 2, axis=1)      # received energy per slot
    train = (np.arange(T_SLOTS) % 2 == 0)
    test = ~train

    thr = float(np.percentile(z[train & ~active], 95))      # threshold from the slots where Alice is silent
    pfa_cal = float(np.mean(z[test & ~active] > thr))
    pd_cal = float(np.mean(z[test & active] > thr))

    tau = _best_threshold(z[train & ~active], z[train & active])           # strongest possible Willie
    tot = float(np.mean(z[test & ~active] > tau) + np.mean(z[test & active] <= tau))
    return dict(z=z, thr=thr, pfa_cal=pfa_cal, pd_cal=pd_cal, tot=tot)


# ---------------- output ----------------
def label_of(gj):
    return "jammer off" if gj is None else f"jammer TX gain {gj} dB"


def summarize(results, sync_lost, cal):
    rows = []
    for gj in JAMMER_TX_GAINS:
        for ga in sorted(ALICE_TX_GAINS, reverse=True):
            v = results.get((ga, gj), [])
            lost = sync_lost.get((ga, gj), 0)
            if not v:
                rows.append(dict(gj=gj, ga=ga, n=0, lost=lost))
                continue
            err = [100 * (1 - r["acc"]) for r in v]
            det = [100 * r["pd"] for r in v]
            rows.append(dict(
                gj=gj, ga=ga, n=len(v), lost=lost,
                err_m=np.mean(err), err_s=np.std(err, ddof=1) if len(v) > 1 else 0.0,
                det_m=np.mean(det), det_s=np.std(det, ddof=1) if len(v) > 1 else 0.0,
                tot_m=float(np.mean([r["tot"] for r in v])),
                r_bob=ratio_db(cal, "bob", ga, gj if gj is not None else GJ_REF) if gj is not None else float("nan"),
                r_w=ratio_db(cal, "w", ga, gj if gj is not None else GJ_REF) if gj is not None else float("nan"),
            ))
    return rows


def print_table(rows):
    print("\nJammer           Alice | captures | Bob error %        | Willie detection % | Alice vs jammer max at Willie")
    for r in rows:
        head = f"{label_of(r['gj']):<16} {r['ga']:>4} dB |"
        if r["n"] == 0:
            print(f"{head} {0:>3} (sync lost in {r['lost']})")
            continue
        extra = "" if r["lost"] == 0 else f" (+{r['lost']} sync lost)"
        rel = "      -" if np.isnan(r["r_w"]) else f"{r['r_w']:>+6.0f} dB"
        print(f"{head} {r['n']:>3}{extra:<14}| {r['err_m']:6.1f} +- {r['err_s']:4.1f}   | "
              f"{r['det_m']:6.1f} +- {r['det_s']:4.1f}   | {rel}")


def save_csv(rows, path):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["jammer_tx_gain_db", "alice_tx_gain_db", "n_captures", "n_sync_lost",
                    "bob_error_pct_mean", "bob_error_pct_std", "willie_detection_pct_mean",
                    "willie_detection_pct_std", "willie_best_pfa_plus_pmd_mean",
                    "alice_vs_jammer_max_bob_db", "alice_vs_jammer_max_willie_db"])
        for r in rows:
            jam = "off" if r["gj"] is None else r["gj"]
            if r["n"] == 0:
                w.writerow([jam, r["ga"], 0, r["lost"]] + [""] * 7)
                continue
            w.writerow([jam, r["ga"], r["n"], r["lost"], f"{r['err_m']:.2f}", f"{r['err_s']:.2f}",
                        f"{r['det_m']:.2f}", f"{r['det_s']:.2f}", f"{r['tot_m']:.3f}",
                        "" if np.isnan(r["r_bob"]) else f"{r['r_bob']:.1f}",
                        "" if np.isnan(r["r_w"]) else f"{r['r_w']:.1f}"])


def save_figure(rows, path_stem):
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
    for gj in JAMMER_TX_GAINS:
        sel = sorted([r for r in rows if r["gj"] == gj and r["n"] > 0], key=lambda r: r["ga"])
        if not sel:
            continue
        x = [r["ga"] for r in sel]
        axs[0].errorbar(x, [r["err_m"] for r in sel], yerr=[r["err_s"] for r in sel],
                        marker="o", capsize=3, label=label_of(gj))
        axs[1].errorbar(x, [r["det_m"] for r in sel], yerr=[r["det_s"] for r in sel],
                        marker="o", capsize=3, label=label_of(gj))
    axs[0].set(title="Bob: messages decoded wrongly", ylabel="Bob error (%)")
    axs[1].set(title="Willie: detection rate at ~5% false alarm", ylabel="Willie detection (%)")
    axs[1].axhline(5, color="k", ls="--", lw=1)
    for a in axs:
        a.set(xlabel="Alice TX gain (dB)", ylim=(-3, 103))
        a.grid(True, alpha=0.3)
    axs[0].legend(fontsize=8, loc="best")
    fig.tight_layout()
    fig.savefig(f"{path_stem}.pdf")
    fig.savefig(f"{path_stem}.png", dpi=150)
    plt.close(fig)


# ---------------- main ----------------
def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dev = adi.ad9361(uri=f"ip:{SDR1_IP}")
    configure(dev)
    results = defaultdict(list)                  # (alice gain, jammer gain) -> per-capture metrics
    sync_lost = defaultdict(int)

    try:
        cal = calibrate(dev, np.random.default_rng(None if SEED is None else SEED - 1))
        gj_marker = GJ_REF                       # gain on TX2 when the jammer is off (carries only its marker)

        for gj in JAMMER_TX_GAINS:
            for ga in ALICE_TX_GAINS:
                for rep in range(REPEATS):
                    rng = np.random.default_rng(None if SEED is None else SEED + rep)
                    slot_base = int(rng.integers(0, 2**40))
                    alice_buf, jammer_buf, active, msgs = build_tx(gj is not None, rng, slot_base)
                    y_bob, y_willie = capture(dev, ga, gj_marker if gj is None else gj, alice_buf, jammer_buf)

                    tag = f"{label_of(gj)}, Alice {ga} dB, rep {rep}"
                    if max(peak_fraction(y_bob), peak_fraction(y_willie)) > SAT_FRACTION:
                        print(f"{tag}: WARNING a receiver is close to saturation")
                    s, q = align(y_bob, y_willie)
                    if q < MARKER_QUALITY_MIN:
                        sync_lost[(ga, gj)] += 1
                        print(f"{tag}: sync lost (marker quality {q:.1f})")
                        continue

                    pred = bob_decode(to_slots(y_bob, s), slot_base)
                    acc = float(np.mean(pred[active] == msgs[active]))
                    w = willie_eval(to_slots(y_willie, s), active)
                    results[(ga, gj)].append(dict(acc=acc, pd=w["pd_cal"], pfa=w["pfa_cal"], tot=w["tot"]))
                    print(f"{tag}: Bob error {100 * (1 - acc):5.1f}% | Willie detects {w['pd_cal']:.2f} "
                          f"(false alarm {w['pfa_cal']:.2f}) | marker q {q:.0f}", flush=True)

                    np.savez_compressed(
                        OUT_DIR / f"run_jam{'off' if gj is None else gj}_alice{ga}_rep{rep}.npz",
                        alice_tx_gain=ga, jammer_tx_gain=np.nan if gj is None else gj, rep=rep,
                        slot_base=slot_base, start=s, marker_q=q, active=active, msgs=msgs, pred=pred,
                        bob_acc=acc, z_willie=w["z"], threshold=w["thr"], pd_cal=w["pd_cal"],
                        pfa_cal=w["pfa_cal"], best_pfa_plus_pmd=w["tot"])
    finally:
        dev.tx_destroy_buffer()

    rows = summarize(results, sync_lost, cal)
    print_table(rows)
    save_csv(rows, OUT_DIR / "gain_sweep_summary.csv")
    save_figure(rows, str(OUT_DIR / "gain_sweep"))
    print(f"\nSaved the summary table (CSV), the figure and one .npz per capture in {OUT_DIR.resolve()}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped")