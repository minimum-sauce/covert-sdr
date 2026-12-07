"""Parameter sweep with the codebook scheme (same structure as the plain-signal sweep).

Alice sends keyed codebook frames while Willie (same SDR, separate thread) watches the power
and compares it to a threshold calibrated with Alice silent. Each capture is saved with its
metadata. Extra compared to the plain sweep: a keyed receiver (Bob) tries to decode every
capture, so each file also says whether the message was decodable at that TX gain.
"""
from alice.sdr_tx import SdrTx
from alice.settings import TX_GAIN, DAC_SCALE, GAP_SYMBOLS
from willie.willie_rx import setup_willie, calibrate
from common.config import FS, SDR1_IP, FC, SYMBOL_RATE, MESSAGES
from common.codebook_link import codebook_to_samples, decode_buffer
import threading, queue, time, os, itertools
import adi
from collections import deque
import numpy as np

# ---- sweep parameters ----
TX_GAINS = [-10, -20, -30, -40, -50, -60]
SWEEP_MESSAGES = MESSAGES[:3]  # must be entries of common.config.MESSAGES (the codebook list)
AMP_SCALES = [1.0]            # extra baseband scaling, e.g. [1.0, 0.5, 0.25]
REPEATS = 3                   # messages per parameter combination
INTERVAL = 1.5                # seconds between sends
RX_GAIN = 40
OUT_DIR = os.path.join("willie_captures", "parameter_sweep_codebook")

# Every send gets a NEW slot index = a fresh codebook (never reuse a slot).
# Random base so two runs of this script do not reuse slots either.
SLOT_BASE = int.from_bytes(os.urandom(5), "big")

stop = threading.Event()
save_q = queue.Queue()
sends = queue.Queue()         # Alice -> Willie: (send_time, meta)


def power(x):
    return float(np.mean(np.abs(x) ** 2))


def alice_worker(alice, device):
    combos = itertools.product(TX_GAINS, SWEEP_MESSAGES, AMP_SCALES)
    n_sent = 0
    for gain, msg, scale in combos:
        device.tx_hardwaregain_chan0 = gain
        time.sleep(0.5)                                   # let the gain settle
        for rep in range(REPEATS):
            if stop.is_set():
                return
            slot = SLOT_BASE + n_sent                     # fresh codebook for every send
            n_sent += 1
            samples = scale * np.asarray(
                codebook_to_samples(msg, FS, SYMBOL_RATE, DAC_SCALE, GAP_SYMBOLS, slot=slot),
                dtype=complex)
            meta = dict(tx_gain=gain, message=msg, amp_scale=scale,
                        repeat=rep, n_samples=len(samples), slot=slot)
            sends.put((time.time(), meta))
            alice.send(samples)
            print(f"Alice: gain={gain} scale={scale} msg={msg!r} rep={rep} slot={slot}")
            stop.wait(INTERVAL)
    stop.wait(2.0)
    stop.set()                                            # sweep finished


def willie_worker(willie, threshold, pre_buffers=2):
    ring = deque(maxlen=pre_buffers)
    pending = []
    buf = willie.rx_buffer_size
    while not stop.is_set():
        x = willie.rx()
        p = power(x)

        while not sends.empty():
            t, meta = sends.get()
            need = -(-meta["n_samples"] // buf) + 3       # ceil(n/buf) + margin
            pending.append(dict(t=t, meta=meta, bufs=list(ring), powers=[], need=need))

        for it in pending[:]:
            it["bufs"].append(x)
            it["powers"].append(p)
            if len(it["powers"]) >= it["need"]:
                m = it["meta"]
                m["max_power"] = max(it["powers"])
                m["detected"] = m["max_power"] > threshold
                save_q.put((int(it["t"] * 1000), it["bufs"], m))
                print(f"Willie: gain={m['tx_gain']} max power {m['max_power']:.1f} "
                      f"(thr {threshold:.1f}) detected={m['detected']}")
                pending.remove(it)
        ring.append(x)


def try_decode(bufs, data, slot):
    """Keyed receiver: try every single buffer and the concatenation, keep the best sync."""
    best_text, best_q = None, 0.0
    for y in list(bufs) + [data]:
        text, q = decode_buffer(y, slot=slot)
        if q > best_q:
            best_text, best_q = text, q
    return best_text, best_q


def saver(threshold):
    # Decoding is done here, not in the Willie thread, so Willie never misses a buffer.
    os.makedirs(OUT_DIR, exist_ok=True)
    while True:
        item = save_q.get()
        if item is None:
            break
        ts, bufs, meta = item
        data = np.concatenate(bufs)
        decoded, quality = try_decode(bufs, data, meta["slot"])
        meta["decoded"] = "" if decoded is None else decoded
        meta["decode_quality"] = quality
        meta["decoded_ok"] = decoded == meta["message"]
        np.savez(os.path.join(OUT_DIR, f"sweep_{ts}.npz"),
                 samples=data, sample_rate=FS, fc=FC, rx_gain=RX_GAIN,
                 threshold=threshold, **meta)
        print(f"Bob:    gain={meta['tx_gain']} decoded={decoded!r} "
              f"(sync quality {quality:.1f}) ok={meta['decoded_ok']}")


def main():
    device = adi.ad9361(uri=f"ip:{SDR1_IP}")
    willie = setup_willie(sdr=device, rx_gain=RX_GAIN)
    threshold = calibrate(willie, n=100, k=4)             # Alice silent
    print(f"Threshold: {threshold:.2f}")

    with SdrTx(SDR1_IP, FC, FS, TX_GAIN, sdr=device) as alice:
        t_w = threading.Thread(target=willie_worker, args=(willie, threshold))
        t_a = threading.Thread(target=alice_worker, args=(alice, device))
        t_s = threading.Thread(target=saver, args=(threshold,))
        for t in (t_w, t_a, t_s):
            t.start()
        try:
            while not stop.is_set():
                time.sleep(0.5)
        except KeyboardInterrupt:
            print("\nStopping")
        finally:
            stop.set()
            t_a.join()
            t_w.join()
            save_q.put(None)      # after Willie can no longer add captures
            t_s.join()


if __name__ == "__main__":
    main()