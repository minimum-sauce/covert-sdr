import numpy as np
import adi
from common.config import FS, SDR2_IP, SDR1_IP, FC

N = 100000  # Default samples per power measurement

def setup_willie(sdr=None, uri=None, buffer_size=N, rx_gain=-10):
    if sdr is None:
        sdr = adi.Pluto(uri=uri or f"ip:{SDR1_IP}")  # TODO: Pluto, kortet har bara en kanal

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


