"""Covertness evaluation on ONE 2x2 SDR with separate channels per role.

  TX1 (chan 0) = Alice        RX1 (chan 0) = Bob
  TX2 (chan 1) = jammer       RX2 (chan 1) = Willie

The two RX channels are sampled by the same AD9361, so they are sample-aligned and share
one slot grid.

Slot structure follows the paper: T slots of N samples. In each slot Alice transmits with
probability P_ACTIVE using a FRESH codebook (slot index differs every slot). The jammer draws
a new Gaussian-noise power uniform in [0, Pmax] every slot, without knowing whether Alice
is active. A keyed marker at the start of each period (Alice channel, jammer silent) is only
used by this harness to find the slot grid; it is excluded from Willie's data.

Calibration: the real TX->RX couplings are measured first (noise only, Alice only,
jammer only). Alice's digital level is then set so that
    (Alice power at Willie) / (jammer MAX power at Willie) = ALICE_DB.
Bob's levels follow from your cabling and are printed.

For every ALICE_DB the experiment runs with the jammer off and on (identical Alice power).
  Willie PFA+PMD near 0 -> detectable        near 1 -> covert

Output (in OUT_DIR): one .npz with the raw IQ captures and all derived data per run, one
.png per run (what Willie and Bob see), and summary.png.
"""
from pathlib import Path

import numpy as np
import adi

from common.config import SDR1_IP, FC, MESSAGES
from alice.settings import FS, TX_GAIN, DAC_SCALE
from common.keyed import gaussian_codeword
from common.codebook_link import KEY, SYNC_INDEX, N, PAPR_BACKOFF, make_codebook
from plots.covert_plots import make_run_figure, make_summary_figure

# ---------------- hardware settings (set these to what you normally use) ----------------
TX_GAIN_ALICE = TX_GAIN
TX_GAIN_JAMMER = -60
RX_GAIN_BOB = 30                 # dB, manual gain (AGC would change the level between slots)
RX_GAIN_WILLIE = 30

# ---------------- experiment parameters ----------------
T_SLOTS = 256                    # slots per period (more slots = tighter statistics)
P_ACTIVE = 0.5                   # probability that Alice transmits in a slot
M_MARKER = 2000                  # harness-only alignment marker length (samples)
ALICE_DB_LIST = [-6.0, -12.0]    # Alice power / jammer MAX power, measured at Willie, in dB
JAMMER_LIST = [False, True]
MARKER_SLOT = 2**50              # keyed marker, never collides with the per-slot indices
MARKER_QUALITY_MIN = 10.0
OUT_DIR = Path("covert_results")

L_PERIOD = M_MARKER + T_SLOTS * N
A0 = DAC_SCALE / PAPR_BACKOFF    # reference RMS for a "full level" buffer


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
    dev.tx_hardwaregain_chan0 = TX_GAIN_ALICE
    dev.tx_hardwaregain_chan1 = TX_GAIN_JAMMER
    dev.gain_control_mode_chan0 = "manual"
    dev.gain_control_mode_chan1 = "manual"
    dev.rx_hardwaregain_chan0 = RX_GAIN_BOB
    dev.rx_hardwaregain_chan1 = RX_GAIN_WILLIE
    dev.rx_buffer_size = 2 * L_PERIOD


def capture(dev, alice_buf, jammer_buf):
    """Transmit alice_buf on TX1 and jammer_buf on TX2 (cyclic); return (RX1, RX2) capture."""
    dev.tx_destroy_buffer()
    dev.tx_cyclic_buffer = True
    dev.tx([alice_buf, jammer_buf])
    dev.rx()                                   # discard one buffer while the TX settles
    ys = dev.rx()
    dev.tx_destroy_buffer()
    return ys[0], ys[1]


# ---------------- calibration ----------------
def calibrate(dev, rng):
    zeros = np.zeros(L_PERIOD, dtype=np.complex64)

    def noise():
        x = (rng.standard_normal(L_PERIOD) + 1j * rng.standard_normal(L_PERIOD)) / np.sqrt(2)
        return (A0 * x).astype(np.complex64)

    def power(y):
        return float(np.mean(np.abs(y - np.mean(y)) ** 2))

    n_bob, n_w = (power(y) for y in capture(dev, zeros, zeros))
    a_bob, a_w = (power(y) for y in capture(dev, noise(), zeros))
    j_bob, j_w = (power(y) for y in capture(dev, zeros, noise()))

    cal = {
        "pa_bob": a_bob - n_bob, "pa_w": a_w - n_w,      # Alice at full level
        "pj_bob": j_bob - n_bob, "pj_w": j_w - n_w,      # jammer at full (max) level
        "n_bob": n_bob, "n_w": n_w,
    }
    if min(cal["pa_bob"], cal["pa_w"], cal["pj_bob"], cal["pj_w"]) <= 0:
        raise RuntimeError(f"Calibration failed, a channel hears nothing above the noise: {cal}")

    db = lambda p, n: 10 * np.log10(p / n)
    print("Calibration (dB above each receiver's noise floor, transmitting at full level):")
    print(f"  Alice  -> Bob {db(cal['pa_bob'], n_bob):6.1f} | Alice  -> Willie {db(cal['pa_w'], n_w):6.1f}")
    print(f"  jammer -> Bob {db(cal['pj_bob'], n_bob):6.1f} | jammer -> Willie {db(cal['pj_w'], n_w):6.1f}")
    return cal


def scales_for(cal, alice_db):
    """Digital scales (Alice, jammer) so Alice/jammer-max = alice_db at Willie, none above 1."""
    a = 10 ** (alice_db / 20) * np.sqrt(cal["pj_w"] / cal["pa_w"])
    j = 1.0
    m = max(a, j)
    return a / m, j / m


# ---------------- Alice + jammer (TX side) ----------------
def build_tx(alice_scale, jam_scale, jammer_on, rng, slot_base):
    """One period per channel: Alice = [marker | slots], jammer = [silence | slots]."""
    cb = make_codebook()
    active = rng.random(T_SLOTS) < P_ACTIVE
    msgs = rng.integers(0, len(MESSAGES), T_SLOTS)

    alice = np.zeros((T_SLOTS, N), dtype=complex)
    for t in range(T_SLOTS):
        if active[t]:                              # new codebook every slot: slot_base + t
            alice[t] = alice_scale * A0 * cb.encode(slot_base + t, int(msgs[t]))
    marker = A0 * gaussian_codeword(KEY, MARKER_SLOT, SYNC_INDEX, M_MARKER, 1.0)
    alice_buf = np.concatenate([marker, alice.ravel()])

    jam = np.zeros((T_SLOTS, N), dtype=complex)
    if jammer_on:
        pj = rng.uniform(0.0, 1.0, T_SLOTS)        # per-slot jammer power, unknown to Alice
        g = (rng.standard_normal((T_SLOTS, N)) + 1j * rng.standard_normal((T_SLOTS, N))) / np.sqrt(2)
        jam = jam_scale * A0 * np.sqrt(pj)[:, None] * g
    jammer_buf = np.concatenate([np.zeros(M_MARKER, dtype=complex), jam.ravel()])

    return alice_buf.astype(np.complex64), jammer_buf.astype(np.complex64), active, msgs


# ---------------- harness: find the slot grid ----------------
def find_start(y):
    marker = gaussian_codeword(KEY, MARKER_SLOT, SYNC_INDEX, M_MARKER, 1.0)
    nfft = 1 << int(np.ceil(np.log2(len(y) + len(marker))))
    c = np.fft.ifft(np.fft.fft(y, nfft) * np.conj(np.fft.fft(marker, nfft)))
    corr = np.abs(c[: len(y) - L_PERIOD + 1])      # only starts with a full period after them
    s = int(np.argmax(corr))
    return s, float(corr[s] / (np.median(corr) + 1e-12))


def to_slots(y, s):
    return y[s + M_MARKER: s + L_PERIOD].reshape(T_SLOTS, N)


# ---------------- Bob ----------------
def bob_scores(slots, slot_base):
    """Correlate every slot with every codeword (Bob knows the slot grid and the key).

    Returns raw |<codeword, slot>| (used for the decision, same rule as decode_noncoherent)
    and the same value normalized by both vector norms (used for the plots).
    """
    cb = make_codebook()
    K = len(MESSAGES)
    raw = np.zeros((T_SLOTS, K))
    rho = np.zeros((T_SLOTS, K))
    for t in range(T_SLOTS):
        y = slots[t]
        ny = np.linalg.norm(y)
        for m in range(K):
            f = cb.encode(slot_base + t, m)
            c = np.abs(np.vdot(f, y))
            raw[t, m] = c
            rho[t, m] = c / (np.linalg.norm(f) * ny + 1e-12)
    return raw, rho


# ---------------- Willie ----------------
def _best_threshold(z_idle, z_act):
    zi, za = np.sort(z_idle), np.sort(z_act)
    cands = np.concatenate([zi, za])
    pfa = 1 - np.searchsorted(zi, cands, side="right") / len(zi)
    pmd = np.searchsorted(za, cands, side="right") / len(za)
    return cands[np.argmin(pfa + pmd)]


def willie_eval(slots, active):
    """Energy detector. Threshold picked on even slots, scored on odd slots (no overfitting).

    Returns pfa, pmd, pfa+pmd, the threshold, and the per-slot energies.
    """
    z = np.mean(np.abs(slots) ** 2, axis=1)        # received power per slot
    train = (np.arange(T_SLOTS) % 2 == 0)
    test = ~train
    tau = _best_threshold(z[train & ~active], z[train & active])
    pfa = float(np.mean(z[test & ~active] > tau))
    pmd = float(np.mean(z[test & active] <= tau))
    return pfa, pmd, pfa + pmd, float(tau), z


# ---------------- main ----------------
def main():
    rng = np.random.default_rng()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dev = adi.ad9361(uri=f"ip:{SDR1_IP}")
    configure(dev)
    rows = []

    try:
        cal = calibrate(dev, rng)

        for alice_db in ALICE_DB_LIST:
            a_scale, j_scale = scales_for(cal, alice_db)
            bob_sinr_db = 10 * np.log10((a_scale ** 2 * cal["pa_bob"]) / (j_scale ** 2 * cal["pj_bob"]))

            for jammer_on in JAMMER_LIST:
                slot_base = int(rng.integers(0, 2**40))
                alice_buf, jammer_buf, active, msgs = build_tx(a_scale, j_scale, jammer_on, rng, slot_base)
                y_bob, y_willie = capture(dev, alice_buf, jammer_buf)

                s_b, q_b = find_start(y_bob)
                s_w, q_w = find_start(y_willie)
                s, q = (s_b, q_b) if q_b >= q_w else (s_w, q_w)
                if q < MARKER_QUALITY_MIN:
                    print(f"alice {alice_db:+.0f} dB jammer={jammer_on}: marker not found "
                          f"(quality {q:.1f}), skipping")
                    continue

                raw, rho = bob_scores(to_slots(y_bob, s), slot_base)
                pred = np.argmax(raw, axis=1)
                acc = float(np.mean(pred[active] == msgs[active])) if active.any() else float("nan")
                pfa, pmd, tot, tau, z = willie_eval(to_slots(y_willie, s), active)

                print(f"alice {alice_db:+.0f} dB@Willie | jammer {'on ' if jammer_on else 'off'} | "
                      f"Bob: Alice/jammer-max {bob_sinr_db:+.1f} dB, correct {acc:6.1%} | "
                      f"Willie PFA {pfa:.2f} PMD {pmd:.2f} PFA+PMD {tot:.2f} | marker q {q:.0f}",
                      flush=True)

                # ---- save raw IQ + everything needed to redo the plots offline
                tag = f"alice{alice_db:+.0f}dB_jammer_{'on' if jammer_on else 'off'}"
                run = dict(
                    alice_db=alice_db, jammer_on=jammer_on, a_scale=a_scale, j_scale=j_scale,
                    slot_base=slot_base, start=s, marker_q=q,
                    fs=float(FS), fc=float(FC), N=N, T_SLOTS=T_SLOTS, M_MARKER=M_MARKER,
                    y_bob=y_bob.astype(np.complex64), y_willie=y_willie.astype(np.complex64),
                    alice_buf=alice_buf, jammer_buf=jammer_buf,
                    active=active, msgs=msgs, messages=np.array([str(m) for m in MESSAGES]),
                    z_willie=z, tau=tau, pfa=pfa, pmd=pmd,
                    rho=rho, pred=pred, acc=acc,
                )
                np.savez_compressed(OUT_DIR / f"{tag}.npz", **run)
                make_run_figure(run, OUT_DIR / f"{tag}.png")
                rows.append(dict(alice_db=alice_db, jammer_on=jammer_on, tot=tot, acc=acc))
    finally:
        dev.tx_destroy_buffer()

    if rows:
        make_summary_figure(rows, OUT_DIR / "summary.png")
    print(f"\nSaved IQ (.npz) and figures (.png) in {OUT_DIR.resolve()}")
    print("PFA+PMD near 1.0 = Willie cannot tell; near 0.0 = Willie detects Alice. "
          f"Statistical noise is roughly +-0.1 at T_SLOTS={T_SLOTS}.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped")