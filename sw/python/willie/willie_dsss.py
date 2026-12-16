"""Willie (energy detector) for the DSSS Alice, with an optional random-power jammer.

Willie captures windows longer than Alice's packet spacing, so every window holds
at least one full packet. His test statistic is the highest mean power in any
WIN_LEN-sample window (the length of one DSSS packet).

Run order: 1) start this script with Alice OFF (calibration), 2) start Alice.
"""
from common.config import FS, FC, PREAMBLE_SEED
from common.codebook_link import PAPR_BACKOFF
from alice.settings import DAC_SCALE
from alice.scenarios.send_n_packets import build_message_samples
import os, time, queue, threading
import numpy as np
import adi
from matplotlib.figure import Figure

# ---------------- parameters ----------------
USE_JAMMER = False            # True = random-power jammer on TX2
SAVE_SAMPLES = False          # True = also save raw IQ of every flagged window
JAMMER_GAIN = -10
WILLIE_GAIN = 30
T_SLOTS = 256
N = 1000                      # samples per jammer slot
SEED = PREAMBLE_SEED
A0 = DAC_SCALE / PAPR_BACKOFF
L_JAM = T_SLOTS * N           # jammer buffer length
P_BLOCK_RANGE_DB = 3.0        # new total jammer power drawn from [-3, 0] dB each reload

WIN_LEN = len(build_message_samples("Hello my name is Gustavo fri"))   # one DSSS packet, in samples
SPACING = 1.0                 # seconds, MUST match SPACING in Alice's send_n_packets
RX_LEN = int((SPACING + 0.3) * FS)       # one Willie window, always holds >= 1 full packet
PFA_TARGET = 0.05             # reported for reference; the threshold below uses the margin
THR_MARGIN_DB = 0.3           # threshold = highest Alice-off value + this margin
N_CAL = 50                   # Alice-off windows used for calibration
NFFT = 256
OUT_DIR = "willie_detections/dsss_run_minus45"

save_q = queue.Queue(maxsize=20)


# ---------------- radio ----------------
def configure(dev):
    dev.sample_rate = int(FS)

    if USE_JAMMER:
        dev.tx_enabled_channels = [1]             # jammer on TX2
        dev.tx_rf_bandwidth = int(FS)
        dev.tx_lo = int(FC)
        dev.tx_hardwaregain_chan1 = JAMMER_GAIN

    dev.rx_enabled_channels = [0]                 # Willie on RX1
    dev.rx_rf_bandwidth = int(FS)
    dev.rx_lo = int(FC)
    dev.gain_control_mode_chan0 = "manual"        # AGC would hide energy changes
    dev.rx_hardwaregain_chan0 = WILLIE_GAIN
    dev.rx_buffer_size = RX_LEN


# ---------------- jammer ----------------
def build_jammer(rng):
    n_blocks = L_JAM // N
    pj = rng.uniform(0.0, 1.0, n_blocks)                       # power per slot
    g = (rng.standard_normal((n_blocks, N)) + 1j * rng.standard_normal((n_blocks, N))) / np.sqrt(2)
    p_block = 10 ** (rng.uniform(-P_BLOCK_RANGE_DB, 0.0) / 10)  # total power, new per reload
    jam = A0 * np.sqrt(p_block * pj)[:, None] * g
    return jam.ravel().astype(np.complex64)


def new_jammer(dev, rng):
    dev.tx_destroy_buffer()
    dev.tx_cyclic_buffer = True
    dev.tx(build_jammer(rng))
    time.sleep(0.1)               # let the new jammer settle
    dev.rx_destroy_buffer()       # next rx() starts with fresh samples


# ---------------- Willie ----------------
def willie_rx(dev):
    return np.asarray(dev.rx(), dtype=np.complex64)[:RX_LEN]


def window_power(y):
    """Mean power (linear) in every WIN_LEN-sample window, DC removed."""
    y = y - np.mean(y)
    c = np.concatenate(([0.0], np.cumsum(np.abs(y) ** 2, dtype=np.float64)))
    return (c[WIN_LEN:] - c[:-WIN_LEN]) / WIN_LEN


def buffer_stat_db(y):
    """Willie's test statistic: highest windowed power in the capture, in dB."""
    return 10 * np.log10(window_power(y).max() + 1e-20)


def psd_db(y):
    y = y - np.mean(y)
    w = np.hanning(NFFT)
    seg = y[: (len(y) // NFFT) * NFFT].reshape(-1, NFFT) * w
    p = np.mean(np.abs(np.fft.fft(seg, axis=1)) ** 2, axis=0) / (np.sum(w ** 2) * FS)
    f = FC + np.fft.fftshift(np.fft.fftfreq(NFFT, 1 / FS))
    return f / 1e6, 10 * np.log10(np.fft.fftshift(p) + 1e-30)


def capture(dev, rng):
    if USE_JAMMER:
        new_jammer(dev, rng)
    return willie_rx(dev)


def calibrate(dev, rng):
    """Alice OFF. Same procedure as the main loop."""
    dev.rx_destroy_buffer()
    stats, psds = [], []
    for i in range(N_CAL):
        y = capture(dev, rng)
        stats.append(buffer_stat_db(y))
        psds.append(psd_db(y)[1])
        if (i + 1) % 10 == 0:
            print(f"  calibration {i + 1}/{N_CAL}")
    stats = np.array(stats)
    return dict(
        thr_buf=float(stats.max() + THR_MARGIN_DB),
        mean=float(stats.mean()), std=float(stats.std()),
        lo=float(stats.min()), hi=float(stats.max()),
        psd=np.mean(psds, axis=0),
    )


# ---------------- plotting / saving worker ----------------
def plot_detection(item, cal, path):
    y, ts, stat = item
    f, p = psd_db(y)
    w = 10 * np.log10(window_power(y) + 1e-20)
    t_ms = np.arange(len(w)) / FS * 1e3

    fig = Figure(figsize=(10, 4))
    a1, a2 = fig.subplots(1, 2)

    a1.plot(f, cal["psd"], label="calibration (Alice off)")
    a1.plot(f, p, label="flagged capture")
    a1.set_xlabel("Frequency (MHz)")
    a1.set_ylabel("PSD (dB/Hz)")
    a1.set_title("Willie spectrum")
    a1.legend()

    a2.plot(t_ms[::20], w[::20], lw=1, label="windowed power")
    a2.axhline(cal["thr_buf"], ls="--", c="r", label="threshold")
    a2.set_xlabel("Time (ms)")
    a2.set_ylabel(f"Power, {WIN_LEN}-sample window (dB)")
    a2.set_title("Power over the capture")
    a2.legend(fontsize=8)

    fig.suptitle(f"Willie DETECTION  |  max window power {stat:.2f} dB  >  threshold {cal['thr_buf']:.2f} dB")
    fig.tight_layout()
    fig.savefig(path + ".png", dpi=150)


def saver(cal):
    os.makedirs(OUT_DIR, exist_ok=True)
    while True:
        item = save_q.get()
        if item is None:
            break
        y, ts, stat = item
        base = os.path.join(OUT_DIR, f"detect_{ts}")
        if SAVE_SAMPLES:
            np.savez_compressed(base + ".npz", samples=y, sample_rate=FS, fc=FC,
                                rx_gain=WILLIE_GAIN, jammer_gain=JAMMER_GAIN,
                                stat_db=stat, thr_db=cal["thr_buf"])
        plot_detection(item, cal, base)
        print(f"   saved {base}.png")


# ---------------- main ----------------
def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    rng = np.random.default_rng(SEED)
    dev = adi.ad9361(uri="ip:ant.local")
    configure(dev)
    t = None

    try:
        print(f"Packet length: {WIN_LEN} samples = {WIN_LEN / FS * 1e3:.1f} ms, "
              f"capture window {RX_LEN / FS:.2f} s")
        print(f"Calibrating Willie ({N_CAL} windows, jammer {'ON' if USE_JAMMER else 'OFF'}). Keep Alice OFF...")
        cal = calibrate(dev, rng)
        print(f"Window stat: mean {cal['mean']:.2f} dB, std {cal['std']:.3f}, "
              f"range {cal['lo']:.2f} to {cal['hi']:.2f} dB")
        print(f"Threshold: {cal['thr_buf']:.2f} dB")
        print("Calibration done. Start Alice now. Ctrl+C to stop.\n")

        t = threading.Thread(target=saver, args=(cal,))
        t.start()

        log = open(os.path.join(OUT_DIR, "stats.csv"), "w")
        log.write("time_s,stat_db,thr_db,flagged\n")

        n_tot = n_det = n_drop = 0
        while True:
            y = capture(dev, rng)
            stat = buffer_stat_db(y)
            peak = np.max(np.abs(y))
            n_tot += 1
            flagged = stat > cal["thr_buf"]
            log.write(f"{time.time():.3f},{stat:.3f},{cal['thr_buf']:.3f},{int(flagged)}\n")
            log.flush()
            if flagged:
                n_det += 1
                try:
                    save_q.put_nowait((y.copy(), int(time.time() * 1000), stat))
                except queue.Full:
                    n_drop += 1
            tag = ">>> DETECTION <<<" if flagged else "ok"
            clip = "  CLIPPING!" if peak > 2000 else ""
            print(f"[{n_tot:4d}] stat {stat:6.2f} dB (thr {cal['thr_buf']:.2f})  {tag}{clip}  "
                  f"| detections {n_det}/{n_tot} ({100 * n_det / n_tot:.0f}%), dropped {n_drop}")

    except KeyboardInterrupt:
        print("\nStopping.")
    finally:
        try:
            dev.tx_destroy_buffer()
        except Exception:
            pass
        save_q.put(None)
        if t is not None:
            t.join()


if __name__ == "__main__":
    main()