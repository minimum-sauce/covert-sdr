from common.config import FS, FC, PREAMBLE_SEED
from common.codebook_link import PAPR_BACKOFF
from alice.settings import DAC_SCALE
import os, time, queue, threading
import numpy as np
import adi
from matplotlib.figure import Figure
# imports: delete FRAME_LEN from the codebook_link import, and add
from alice.scenarios.send_n_packets import build_message_samples

WIN_LEN = len(build_message_samples())     # one DSSS packet, in samples

# ---------------- parameters ----------------
JAMMER_GAIN = -10
WILLIE_GAIN = 30
T_SLOTS = 256
N = 1000                      # samples per slot
SEED = PREAMBLE_SEED
A0 = DAC_SCALE / PAPR_BACKOFF
L_PERIOD = T_SLOTS * N
PFA_TARGET = 0.05             # per-slot threshold (used for plotting which slots are high)
N_CAL = 10                    # jammer-only buffers used for calibration
K_SIGMA = 4.0                 # buffer flagged if mean power > cal_mean + K_SIGMA*std
MIN_STD_DB = 0.05             # floor on std, the cyclic jammer makes the buffers very similar
NFFT = 256
OUT_DIR = "willie_detections/test_dsssminus50"

save_q = queue.Queue(maxsize=20)
stop = threading.Event()


# ---------------- radio ----------------
def configure(dev):
    dev.sample_rate = int(FS)

    #dev.tx_enabled_channels = [1]                 # jammer on TX2
    #dev.tx_rf_bandwidth = int(FS)
    #dev.tx_lo = int(FC)
    #dev.gain_control_mode_chan0 = "manual"
    #dev.tx_hardwaregain_chan0 = JAMMER_GAIN

    dev.rx_enabled_channels = [0]                 # Willie on RX1
    dev.rx_rf_bandwidth = int(FS)
    dev.rx_lo = int(FC)
    dev.gain_control_mode_chan0 = "manual"        # AGC would hide the energy changes
    dev.rx_hardwaregain_chan0 = WILLIE_GAIN
    dev.rx_buffer_size = L_PERIOD


def build_jammer(rng):
    n_blocks = int(np.ceil(L_PERIOD / N))
    pj = rng.uniform(0.0, 1.0, n_blocks)
    g = (rng.standard_normal((n_blocks, N)) + 1j * rng.standard_normal((n_blocks, N))) / np.sqrt(2)
    p_block = 10 ** (rng.uniform(-3.0, 0.0) / 10)     # new total power each call
    jam = A0 * np.sqrt(p_block * pj)[:, None] * g
    return jam.ravel()[:L_PERIOD].astype(np.complex64)

def new_jammer(dev, rng):
    dev.tx_destroy_buffer()
    dev.tx_cyclic_buffer = True
    dev.tx(build_jammer(rng))     # same rng object, so new powers every call
    time.sleep(0.1)
    dev.rx_destroy_buffer()       # throw away samples from the old jammer
    dev.rx()


# ---------------- Willie ----------------
def willie_rx(dev):
    return np.asarray(dev.rx(), dtype=np.complex64)[:L_PERIOD]


def slot_energy_db(y):
    slots = y[: (len(y) // N) * N].reshape(-1, N)
    return 10 * np.log10(np.mean(np.abs(slots) ** 2, axis=1) + 1e-20)


def buffer_stat_db(y):
    """Willie's test statistic: mean power of the whole buffer, in dB."""
    return 10 * np.log10(np.mean(np.abs(y) ** 2) + 1e-20)


def psd_db(y):
    w = np.hanning(NFFT)
    seg = y[: (len(y) // NFFT) * NFFT].reshape(-1, NFFT) * w
    p = np.mean(np.abs(np.fft.fft(seg, axis=1)) ** 2, axis=0) / (np.sum(w**2) * FS)
    f = FC + np.fft.fftshift(np.fft.fftfreq(NFFT, 1 / FS))
    return f / 1e6, 10 * np.log10(np.fft.fftshift(p) + 1e-30)


def calibrate(dev, rng):
    stats, energies, psds = [], [], []
    for _ in range(N_CAL):
        #new_jammer(dev, rng)                  # same procedure as in the main loop
        y = willie_rx(dev)
        stats.append(buffer_stat_db(y))
        energies.append(slot_energy_db(y))
        psds.append(psd_db(y)[1])
    stats = np.array(stats)
    return dict(
        thr_buf=np.quantile(stats, 1 - PFA_TARGET),   # about 5% false alarms
        mean=stats.mean(), std=stats.std(),
        thr_slot=np.percentile(np.concatenate(energies), 100 * (1 - PFA_TARGET)),
        psd=np.mean(psds, axis=0),
        peak=0.0,
    )


# ---------------- plotting / saving worker ----------------
def plot_detection(item, cal, path):
    y, ts, stat = item
    e = slot_energy_db(y)
    f, p = psd_db(y)

    fig = Figure(figsize=(10, 4))
    a1, a2 = fig.subplots(1, 2)

    a1.plot(f, cal["psd"], label="calibration (jammer only)")
    a1.plot(f, p, label="flagged capture")
    a1.set_xlabel("Frequency (MHz)")
    a1.set_ylabel("PSD (dB/Hz)")
    a1.set_title("Willie spectrum")
    a1.legend()

    a2.plot(e, lw=1, label="slot energy")
    a2.axhline(cal["thr_slot"], ls="--", c="r", label=f"slot threshold (PFA {PFA_TARGET:.0%})")
    hi = e > cal["thr_slot"]
    a2.plot(np.where(hi)[0], e[hi], "rv", ms=4, label=f"slots above ({hi.sum()})")
    a2.set_xlabel("Slot")
    a2.set_ylabel("Energy (dB)")
    a2.set_title("Energy per slot")
    a2.legend(fontsize=8)

    fig.suptitle(f"Willie DETECTION  |  buffer power {stat:.2f} dB  >  threshold {cal['thr_buf']:.2f} dB")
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
        np.savez_compressed(base + ".npz", samples=y, sample_rate=FS, fc=FC,
                            rx_gain=WILLIE_GAIN, jammer_gain=JAMMER_GAIN,
                            buffer_stat_db=stat, thr_buf_db=cal["thr_buf"],
                            thr_slot_db=cal["thr_slot"])
        plot_detection(item, cal, base)
        print(f"   saved {base}.png/.pdf")


# ---------------- main ----------------
def main():
    rng = np.random.default_rng(SEED)
    dev = adi.ad9361(uri="ip:ant.local")
    configure(dev)

    try:
        
        print(f"Calibrating Willie on jammer only ({N_CAL} buffers). Keep Alice OFF...")
        cal = calibrate(dev, rng)
        print(f"Buffer power: mean {cal['mean']:.2f} dB, std {cal['std']:.3f} dB")
        print(f"Buffer threshold: {cal['thr_buf']:.2f} dB, slot threshold: {cal['thr_slot']:.2f} dB")
        print("Calibration done. Alice can start transmitting now. Ctrl+C to stop.\n")

        t = threading.Thread(target=saver, args=(cal,))
        t.start()

        n_tot = n_det = n_drop = 0
        while True:
            #new_jammer(dev, rng)
            y = willie_rx(dev)
            stat = buffer_stat_db(y)
            peak = np.max(np.abs(y))
            n_tot += 1
            flagged = stat > cal["thr_buf"]
            if flagged:
                n_det += 1
                try:
                    save_q.put_nowait((y.copy(), int(time.time() * 1000), stat))
                except queue.Full:
                    n_drop += 1
            tag = ">>> DETECTION <<<" if flagged else "ok"
            clip = "  CLIPPING!" if peak > 2000 else ""
            print(f"[{n_tot:4d}] power {stat:6.2f} dB (thr {cal['thr_buf']:.2f})  {tag}{clip}  "
                  f"| detections {n_det}/{n_tot} ({100*n_det/n_tot:.0f}%), dropped {n_drop}")

    except KeyboardInterrupt:
        print("\nStopping.")
    finally:
        dev.tx_destroy_buffer()
        save_q.put(None)
        try:
            t.join()
        except Exception:
            pass


if __name__ == "__main__":
    main()