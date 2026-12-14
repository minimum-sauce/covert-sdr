import threading
import time

import adi
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import welch

from alice.scenarios.send_message import build_message_samples, MESSAGE
from alice.sdrTx import SdrTx
from common.config import (CHIP_RATE, FS, FC, RF_BANDWIDTH, ROLLOFF, SDR1_IP,
                           SYMBOL_RATE, USE_DSSS)


RX_GAIN = 30
TX_GAIN = -80

RX_BUFFER_SIZE = 2**14
NFFT = 8192

DC_EXCLUSION = 20e3
NOISE_TIME = 2.0
SIGNAL_TIME = 3.0
SETTLE_TIME = 0.7

MODE = "DSSS" if USE_DSSS else "No_DSSS"


def calculate_psd(samples):
    samples = np.asarray(samples, dtype=complex)
    samples = samples - np.mean(samples)

    f, psd = welch(
        samples,
        fs=FS,
        window="hann",
        nperseg=NFFT,
        noverlap=NFFT // 2,
        return_onesided=False,
        scaling="density"
    )

    return np.fft.fftshift(f), np.fft.fftshift(psd)


FRAME_SAMPLES = 2 ** 17          # ~32 ms per frame (about 31 Welch segments averaged)
SMOOTH_BINS = 16 if USE_DSSS else 2
BAND_HZ = 0.5 * CHIP_RATE if USE_DSSS else 0.5 * SYMBOL_RATE * (1 + ROLLOFF)


def psd_frames(samples):
    """PSD of consecutive short frames -> (f, array[n_frames, NFFT]) in counts^2/Hz.
    Shows how the level moves over time instead of one long average."""
    samples = np.asarray(samples, dtype=complex)
    samples = samples - np.mean(samples)
    rows = []
    for i in range(0, len(samples) - FRAME_SAMPLES + 1, FRAME_SAMPLES):
        f, p = calculate_psd(samples[i:i + FRAME_SAMPLES])
        rows.append(p)
    return f, np.array(rows)


def smooth(x, k):
    return x if k <= 1 else np.convolve(x, np.ones(k) / k, mode="same")


def db(p):
    return 10 * np.log10(np.maximum(p, 1e-30))


def main():
    print(f"Mode: {MODE} | TX gain: {TX_GAIN} dB | RX gain: {RX_GAIN} dB")

    burst = np.asarray(build_message_samples(MESSAGE), dtype=complex)

    rx = adi.Pluto(uri=SDR1_IP)
    rx.sample_rate = FS
    rx.rx_lo = FC
    rx.rx_rf_bandwidth = RF_BANDWIDTH
    rx.rx_enabled_channels = [0]
    rx.rx_buffer_size = RX_BUFFER_SIZE
    rx.gain_control_mode_chan0 = "manual"
    rx.rx_hardwaregain_chan0 = RX_GAIN

    tx_dev = adi.ad9361(uri=SDR1_IP)
    tx_dev.tx_enabled_channels = [0]

    try:
        tx_dev.tx_destroy_buffer()
    except Exception:
        pass

    tx_dev.tx_hardwaregain_chan0 = -89

    noise_samples = []
    signal_samples = []

    lock = threading.Lock()
    stop = threading.Event()
    mode = "ignore"

    def reader():
        while not stop.is_set():
            try:
                samples = np.asarray(rx.rx(), dtype=complex)

                with lock:
                    if mode == "noise":
                        noise_samples.append(samples)
                    elif mode == "signal":
                        signal_samples.append(samples)

            except Exception as e:
                if not stop.is_set():
                    print(f"RX error: {e}")

    thread = threading.Thread(target=reader, daemon=True)
    thread.start()

    try:
        # Measure noise
        print("\nMeasuring noise floor...")
        time.sleep(SETTLE_TIME)

        with lock:
            mode = "noise"

        time.sleep(NOISE_TIME)

        with lock:
            mode = "ignore"
            noise_data = np.concatenate(noise_samples)

        # Transmit and measure signal
        print("Measuring transmitted signal...")

        with SdrTx(SDR1_IP, FC, FS, TX_GAIN, sdr=tx_dev) as tx:
            tx.send(burst, cyclic=True)
            time.sleep(SETTLE_TIME)

            with lock:
                mode = "signal"

            time.sleep(SIGNAL_TIME)

            with lock:
                mode = "ignore"
                signal_data = np.concatenate(signal_samples)

            tx.stop()

    finally:
        with lock:
            mode = "ignore"

        stop.set()
        thread.join(timeout=3)

        try:
            rx.rx_destroy_buffer()
            tx_dev.tx_destroy_buffer()
        except Exception:
            pass

    # Calculate PSD
    f, noise_psd = calculate_psd(noise_data)
    _, signal_psd = calculate_psd(signal_data)

    noise_db = 10 * np.log10(np.maximum(noise_psd, 1e-30))
    signal_db = 10 * np.log10(np.maximum(signal_psd, 1e-30))

    # Plot PSD comparison
    plt.figure(figsize=(12, 6))
    plt.plot(f / 1e3, noise_db, label="Noise PSD", color="gray")
    plt.plot(f / 1e3, signal_db, label=f"{MODE}, TX gain {TX_GAIN} dB")

    plt.xlabel("Frequency offset from carrier (kHz)")
    plt.ylabel("PSD (dB counts²/Hz)")
    plt.title(f"Received Spectrum ({MODE})")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"receiver_spectrum_{MODE}.png", dpi=150)
    plt.show()

    # ---- how the noise moves: per-frame PSDs ----
    _, noise_fr = psd_frames(noise_data)          # [frames, bins]
    noise_mean = noise_fr.mean(axis=0)
    m = np.abs(f) > DC_EXCLUSION if USE_DSSS else np.abs(f) > 1.5e3
    
    rel_noise = smooth(db(noise_mean) - db(noise_mean), SMOOTH_BINS)
    rel_signal = smooth(db(signal_psd) - db(noise_mean), SMOOTH_BINS)

    plt.figure(figsize=(12, 5))

    plt.plot(f[m] / 1e3, rel_noise[m], ":", color="black",
            label="Average noise level")

    plt.plot(f[m] / 1e3, rel_signal[m],
            label=f"{MODE}, TX gain {TX_GAIN} dB")

    plt.xlabel("Frequency offset from carrier (kHz)")
    plt.ylabel("PSD relative to average noise (dB)")
    plt.title(f"Average signal relative to noise ({MODE})")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"receiver_relative_{MODE}.png", dpi=150)
    plt.show()

    

   
    # Calculate transmitted signal PSD
    tx_f, tx_psd = calculate_psd(burst)
    tx_psd_db = 10 * np.log10(np.maximum(tx_psd, 1e-30))

    # Plot transmitted spectrum
    plt.figure(figsize=(12, 6))
    plt.plot(tx_f / 1e3, tx_psd_db)
    
    plt.xlabel("Frequency offset from carrier (kHz)")
    plt.ylabel("PSD (dB samples²/Hz)")
    plt.title(f"Transmitted Spectrum ({MODE})")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"transmitted_spectrum_{MODE}.png", dpi=150)
    plt.show()
    

if __name__ == "__main__":
    main()