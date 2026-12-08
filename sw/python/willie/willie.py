from common.config import FS, SDR1_IP, FC
import adi
import threading
import queue
import time
from collections import deque
import numpy as np
import os
N = 100000  # Default samples per power measurement


def setup_willie(sdr=None, uri=None, buffer_size=N, rx_gain=-10):
    if sdr is None:
        sdr = adi.ad9361(uri=uri or f"ip:{SDR1_IP}")

    sdr.sample_rate = FS
    sdr.rx_lo = FC
    sdr.rx_rf_bandwidth = int(2e6)
    sdr.rx_enabled_channels = [0]
    sdr.rx_buffer_size = buffer_size
    sdr.rx_cyclic_buffer = False
    sdr.gain_control_mode_chan0 = "manual"
    sdr.rx_hardwaregain_chan0 = rx_gain
    sdr.rx_quadrature_tracking_en_chan0 = True   # on some pyadi-iio versions: rx_quadrature_tracking_en_chan0
    sdr.rx_rf_dc_offset_tracking_en_chan0 = True # property names vary by version
    return sdr


def measure_power(x):
    return float(np.mean(np.abs(x) ** 2))


def measure_average_power(sdr, count=1):
    if count < 1:
        raise ValueError("count must be at least 1")
    return float(np.mean([measure_power(sdr.rx()) for _ in range(count)]))


def calibrate(sdr, n=100, k=10, average=1):
    noise = [measure_average_power(sdr, average) for _ in range(n)]
    return float(np.mean(noise) + k * np.std(noise))

RX_GAIN = 40
OUT_DIR = "willie_captures"

stop = threading.Event()
save_q = queue.Queue()


def willie_worker(willie, threshold, pre_buffers=4, post_buffers=4):
    ring = deque(maxlen=pre_buffers)
    recording, quiet, rec = False, 0, []

    def flush():
        print(f"Willie: saved {len(rec)} buffers")
        save_q.put((int(time.time()), np.concatenate(rec)))

    while not stop.is_set():
        x = willie.rx()
        hit = measure_power(x) > threshold
        if not recording:
            ring.append(x)
            if hit:
                print("Willie: FLAG")
                recording, quiet = True, 0
                rec = list(ring)
        else:
            rec.append(x)
            quiet = 0 if hit else quiet + 1
            if quiet >= post_buffers:          # burst is over
                flush()
                recording = False
                ring.clear()

    if recording and rec:                      # save a burst that was cut off by Ctrl+C
        flush()


def saver(threshold):
    os.makedirs(OUT_DIR, exist_ok=True)
    while True:
        item = save_q.get()
        if item is None:
            break
        ts, data = item
        np.savez(f"{OUT_DIR}/detect_{ts}.npz", samples=data, sample_rate=FS,
                 fc=FC, rx_gain=RX_GAIN, threshold=threshold)


def main():
    device = adi.ad9361(uri=f"ip:{SDR1_IP}")

    willie = setup_willie(sdr=device, rx_gain=RX_GAIN)
    print("Calibrating Willie (nothing else should be transmitting)...")
    threshold = calibrate(willie, n=100, k=4)
    print(f"Threshold: {threshold:.2f}")

    threads = [
        threading.Thread(target=willie_worker, args=(willie, threshold)),
        threading.Thread(target=saver, args=(threshold,)),
    ]
    for t in threads:
        t.start()

    print("Willie listening. Ctrl+C to stop.")
    try:
        while True:
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("\nStopping")
    finally:
        stop.set()
        threads[0].join()          # let Willie finish and flush first
        save_q.put(None)           # then stop the saver
        threads[1].join()


if __name__ == "__main__":
    main()