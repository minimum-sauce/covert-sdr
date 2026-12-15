
import adi
import numpy as np
from scipy.signal import welch

from common.config import FS, FC, RF_BANDWIDTH, SDR1_IP

RX_GAIN = 60


def setup_rx():
    rx = adi.Pluto(SDR1_IP)
    rx.sample_rate = FS
    rx.rx_lo = FC
    rx.rx_rf_bandwidth = RF_BANDWIDTH
    rx.rx_enabled_channels = [0]
    rx.rx_buffer_size = 2**19
    rx.gain_control_mode_chan0 = "manual"
    rx.rx_hardwaregain_chan0 = RX_GAIN

    return rx


def main():
    total_noise_floor = 0
    
    for _ in range(10):
        receiver = setup_rx()
        samples = np.asarray(receiver.rx(), dtype=complex)

        frequencies, psd = welch(
            samples,
            fs=FS,
            window="hann",
            nperseg=8192,
            return_onesided=False,
            scaling="density"
        )

        psd_db = 10 * np.log10(np.maximum(psd, 1e-20))
        mask = np.abs(frequencies) > 20e3
        noise_floor = np.mean(psd_db[mask])
        
        total_noise_floor += noise_floor

    nf = total_noise_floor / 10
    print(f"Noise floor = {nf:.3f} dB")


if __name__ == "__main__":
    main()
