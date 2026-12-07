"""TX-gain sweep for the splitter setup.

  TX1 (chan 0) = Alice  ----\
                             power splitter used as a combiner ---> 10 dB attenuator ---> RX1
  TX2 (chan 1) = jammer ----/  (12 dB attenuator on the jammer path)        (Bob AND Willie)

Alice and the jammer have separate DACs and gains, so the sweep is over ALICE's TX gain while
the jammer stays at a fixed gain (JAMMER_TX_GAIN). Bob and Willie read the same RX capture.

  * Jammer (TX2): continuous Gaussian noise, a fresh random power in every slot (uniform in
    [0, max]), unknown to Alice. Alice (TX1): fresh codebook per slot, random message from
    SWEEP_MESSAGES, in random slots (probability P_ACTIVE).
  * Calibration (once, at the highest Alice gain) measures how loud Alice and the jammer are at
    the receiver, including splitter loss and both attenuators. The Alice-vs-jammer ratio at
    other gains follows from the TX gain steps (dB). It is printed with every result.
  * Harness marker: a keyed sequence at the start of each period, sent on the JAMMER channel
    (fixed gain) so the slot grid can still be found when Alice is very weak. Not part of the scheme.
  * Willie: energy per slot, threshold = 95th percentile of the slots where Alice is silent.
    Bob: correlation of each slot with all codewords regenerated from the key.
"""
import itertools
import os
import time
from collections import defaultdict

import numpy as np
import adi

from alice.settings import DAC_SCALE
from common.config import FS, SDR1_IP, FC, MESSAGES
from common.keyed import gaussian_codeword
from common.codebook_link import KEY, SYNC_INDEX, N, PAPR_BACKOFF, make_codebook

# ---- sweep parameters ----
TX_GAINS = [ -20, -30, -40, -50, -60]   # Alice (TX1) gain sweep, dB
JAMMER_TX_GAIN = -30                         # jammer (TX2) gain, fixed, dB
RX_GAIN = 40                                 # manual RX gain, dB
JAMMER_LIST = [True]                  # jammer off / on (use [True] for jammer only)
SWEEP_MESSAGES = MESSAGES[:3]                # must be entries of common.config.MESSAGES
REPEATS = 3                                  # captures per parameter combination
OUT_DIR = os.path.join("willie_captures", "parameter_sweep_codebook_splitter")

# ---- slot structure ----
T_SLOTS = 256                    # slots per period
P_ACTIVE = 0.5                   # probability that Alice transmits in a slot
M_MARKER = 20000                 # harness marker length; raise it if the marker is not found
MARKER_SLOT = 2**50              # never collides with the per-slot indices
MARKER_QUALITY_MIN = 10.0
CAL_REPEATS = 4                  # calibration repeats (averages out measurement noise)
SETTLE = 0.5                     # seconds to let gains and buffers settle
ADC_FULL_SCALE = 2048            # AD9361 RX samples are 12 bit
SAT_FRACTION = 0.9

GAIN_REF = max(TX_GAINS)         # calibration is done at the highest Alice gain
L_PERIOD = M_MARKER + T_SLOTS * N
A0 = DAC_SCALE / PAPR_BACKOFF    # RMS of a full-level digital buffer


# ---------------- hardware ----------------
def configure(dev):
    dev.tx_enabled_channels = [0, 1]
    dev.rx_enabled_channels = [0]
    dev.loopback = 0
    dev.sample_rate = int(FS)
    dev.tx_rf_bandwidth = int(FS)
    dev.rx_rf_bandwidth = int(FS)
    dev.tx_lo = int(FC)
    dev.rx_lo = int(FC)
    dev.tx_hardwaregain_chan1 = JAMMER_TX_GAIN
    dev.gain_control_mode_chan0 = "manual"      # AGC would change the level between slots
    dev.rx_hardwaregain_chan0 = RX_GAIN
    dev.rx_buffer_size = 2 * L_PERIOD


def peak_fraction(y):
    return float(max(np.max(np.abs(y.real)), np.max(np.abs(y.imag))) / ADC_FULL_SCALE)


def capture(dev, alice_gain, alice_buf, jammer_buf):
    """Cyclic TX (Alice on TX1, jammer on TX2) and one RX1 capture of two periods."""
    dev.tx_hardwaregain_chan0 = alice_gain
    dev.tx_destroy_buffer()
    dev.tx_cyclic_buffer = True
    dev.tx([alice_buf, jammer_buf])
    time.sleep(SETTLE)
    dev.rx()                                     # discard one buffer
    ys = dev.rx()
    dev.tx_destroy_buffer()
    return np.asarray(ys[0] if isinstance(ys, (list, tuple)) else ys)


# ---------------- calibration ----------------
def calibrate(dev, rng):
    zeros = np.zeros(L_PERIOD, dtype=np.complex64)

    def noise():
        x = (rng.standard_normal(L_PERIOD) + 1j * rng.standard_normal(L_PERIOD)) / np.sqrt(2)
        return (A0 * x).astype(np.complex64)

    def power(y, what):
        if peak_fraction(y) > SAT_FRACTION:
            raise RuntimeError(
                f"RX1 saturates ({what}). Lower JAMMER_TX_GAIN, the highest value in TX_GAINS "
                f"or RX_GAIN, or add attenuation, then run again.")
        return float(np.mean(np.abs(y - np.mean(y)) ** 2))

    meas = {"n": [], "a": [], "j": []}
    for _ in range(CAL_REPEATS):                 # interleaved, so slow drift cancels
        meas["n"].append(power(capture(dev, GAIN_REF, zeros, zeros), "nothing sent"))
        meas["a"].append(power(capture(dev, GAIN_REF, noise(), zeros), "Alice only"))
        meas["j"].append(power(capture(dev, GAIN_REF, zeros, noise()), "jammer only"))
    n, a, j = (float(np.mean(meas[k])) for k in ("n", "a", "j"))

    lim = 3 * n * np.sqrt(2.0 / (CAL_REPEATS * 2 * L_PERIOD))   # resolution of the calibration
    pa, pj = a - n, j - n
    if pa < lim or pj < lim:
        raise RuntimeError(
            f"Alice or the jammer is not measurable above the receiver noise "
            f"(Alice {pa:.4f}, jammer {pj:.4f}, limit {lim:.4f}). Raise the TX gain of the weak "
            f"one, or the RX gain.")

    db = lambda p: 10 * np.log10(p)
    print(f"Calibration: Alice gain {GAIN_REF} dB, jammer gain {JAMMER_TX_GAIN} dB, RX gain {RX_GAIN} dB")
    print(f"  Alice  above RX noise floor: {db(pa / n):6.1f} dB")
    print(f"  jammer above RX noise floor: {db(pj / n):6.1f} dB (at its maximum power)")
    print(f"  Alice / jammer-max at the receiver: {db(pa / pj):+.1f} dB")
    if db(pj / n) < 10:
        print("  WARNING: the jammer is close to the noise floor, so it cannot hide Alice. "
              "Raise JAMMER_TX_GAIN or RX_GAIN (watch for saturation).")
    if np.sqrt(M_MARKER * pj / n) < 3 * MARKER_QUALITY_MIN:
        print("  WARNING: the slot-grid marker may not be found. Raise M_MARKER or the jammer level.")
    return dict(pa=pa, pj=pj, n=n)


def levels_at(cal, gain):
    """(Alice / jammer-max, Alice above noise) in dB at the receiver for this Alice TX gain."""
    d = gain - GAIN_REF                          # TX gain is an attenuation step in dB
    return (10 * np.log10(cal["pa"] / cal["pj"]) + d, 10 * np.log10(cal["pa"] / cal["n"]) + d)


# ---------------- TX buffers ----------------
def build_tx(jammer_on, rng, slot_base):
    """Alice buffer (TX1) and jammer buffer (TX2). Both are full-level digitally; the TX gains set the power."""
    cb = make_codebook()
    active = rng.random(T_SLOTS) < P_ACTIVE
    msgs = rng.choice([MESSAGES.index(m) for m in SWEEP_MESSAGES], T_SLOTS)

    alice = np.zeros((T_SLOTS, N), dtype=complex)
    for t in range(T_SLOTS):
        if active[t]:                            # fresh codebook: slot_base + t
            alice[t] = A0 * cb.encode(slot_base + t, int(msgs[t]))          # unit-variance codeword
    alice_buf = np.concatenate([np.zeros(M_MARKER, dtype=complex), alice.ravel()])

    jam = np.zeros((T_SLOTS, N), dtype=complex)
    if jammer_on:
        pj = rng.uniform(0.0, 1.0, T_SLOTS)      # per-slot jammer power, unknown to Alice
        g = (rng.standard_normal((T_SLOTS, N)) + 1j * rng.standard_normal((T_SLOTS, N))) / np.sqrt(2)
        jam = A0 * np.sqrt(pj)[:, None] * g
    marker = A0 * gaussian_codeword(KEY, MARKER_SLOT, SYNC_INDEX, M_MARKER, 1.0)
    jammer_buf = np.concatenate([marker, jam.ravel()])

    return alice_buf.astype(np.complex64), jammer_buf.astype(np.complex64), active, msgs


# ---------------- harness: find the slot grid ----------------
def find_start(y):
    marker = gaussian_codeword(KEY, MARKER_SLOT, SYNC_INDEX, M_MARKER, 1.0)
    nfft = 1 << int(np.ceil(np.log2(len(y) + len(marker))))
    c = np.fft.ifft(np.fft.fft(y, nfft) * np.conj(np.fft.fft(marker, nfft)))
    corr = np.abs(c[: len(y) - L_PERIOD + 1])    # only starts with a full period after them
    s = int(np.argmax(corr))
    return s, float(corr[s] / (np.median(corr) + 1e-12))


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

    thr = float(np.percentile(z[train & ~active], 95))     # calibrated with Alice silent
    pfa_cal = float(np.mean(z[test & ~active] > thr))
    pd_cal = float(np.mean(z[test & active] > thr))

    tau = float(_best_threshold(z[train & ~active], z[train & active]))   # strongest Willie
    pfa_b = float(np.mean(z[test & ~active] > tau))
    pmd_b = float(np.mean(z[test & active] <= tau))
    return dict(z=z, thr=thr, pfa_cal=pfa_cal, pd_cal=pd_cal, tau=tau, pfa=pfa_b, pmd=pmd_b)


# ---------------- main ----------------
def main():
    rng = np.random.default_rng()
    os.makedirs(OUT_DIR, exist_ok=True)

    dev = adi.ad9361(uri=f"ip:{SDR1_IP}")
    configure(dev)
    summary = defaultdict(list)

    try:
        cal = calibrate(dev, rng)

        for gain, jammer_on, rep in itertools.product(TX_GAINS, JAMMER_LIST, range(REPEATS)):
            slot_base = int(rng.integers(0, 2**40))
            alice_buf, jammer_buf, active, msgs = build_tx(jammer_on, rng, slot_base)
            y = capture(dev, gain, alice_buf, jammer_buf)
            ratio_db, above_noise_db = levels_at(cal, gain)

            tag = f"gain{gain}_{'jammer' if jammer_on else 'nojammer'}_rep{rep}"
            if peak_fraction(y) > SAT_FRACTION:
                print(f"{tag}: WARNING RX1 is close to saturation ({peak_fraction(y):.0%} of full scale)")
            s, q = find_start(y)
            if q < MARKER_QUALITY_MIN:
                print(f"{tag}: marker not found (quality {q:.1f}), skipping")
                continue

            slots = to_slots(y, s)
            pred = bob_decode(slots, slot_base)
            acc = float(np.mean(pred[active] == msgs[active]))
            w = willie_eval(slots, active)

            print(f"Alice gain {gain:4d} dB ({ratio_db:+.0f} dB vs jammer max, {above_noise_db:+.0f} dB "
                  f"over noise) | jammer {'on ' if jammer_on else 'off'} | Bob correct {acc:6.1%} | "
                  f"Willie detects {w['pd_cal']:.2f} at false alarm {w['pfa_cal']:.2f}, "
                  f"best PFA+PMD {w['pfa'] + w['pmd']:.2f} | marker q {q:.0f}", flush=True)
            summary[(gain, jammer_on)].append((acc, w["pd_cal"], w["pfa"] + w["pmd"]))

            np.savez_compressed(
                os.path.join(OUT_DIR, f"sweep_{tag}.npz"),
                samples=y.astype(np.complex64),   # the one capture Bob and Willie both use
                sample_rate=FS, fc=FC, rx_gain=RX_GAIN, tx_gain=gain, jammer_tx_gain=JAMMER_TX_GAIN,
                alice_vs_jammer_db=ratio_db, alice_over_noise_db=above_noise_db,
                jammer_on=jammer_on, rep=rep, slot_base=slot_base, start=s, marker_q=q,
                N=N, T_SLOTS=T_SLOTS, M_MARKER=M_MARKER,
                active=active, msgs=msgs, pred=pred, bob_acc=acc,
                z_willie=w["z"], threshold=w["thr"], pd_cal=w["pd_cal"], pfa_cal=w["pfa_cal"],
                tau_best=w["tau"], pfa_best=w["pfa"], pmd_best=w["pmd"],
            )
    finally:
        dev.tx_destroy_buffer()

    print("\nAverages over repeats (Alice gain, jammer):  Bob correct | Willie detects | best PFA+PMD")
    for (gain, jammer_on), v in sorted(summary.items(), reverse=True):
        a, d, t = np.mean(v, axis=0)
        print(f"  {gain:4d} dB, jammer {'on ' if jammer_on else 'off'}:  {a:6.1%} | {d:.2f} | {t:.2f}")
    print("Best PFA+PMD near 1.0 = Willie cannot tell; near 0.0 = Willie detects Alice. "
          f"Statistical noise is roughly +-0.1 at T_SLOTS={T_SLOTS}.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped")