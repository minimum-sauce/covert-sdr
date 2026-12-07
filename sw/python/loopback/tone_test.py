# TODO: snabb koll av nivån med kabel + dämpare mellan TX och RX
import numpy as np
import adi
from common.config import SDR1_IP

USE_DDS = False   # TODO: True = inbyggd ton, False = ton via buffer (som Alice)
TX_GAIN = -40     # TODO: börja lågt med kabel, max 0
RX_GAIN = 20      # TODO: höj om nivån är för låg
FS = int(1e6)
FC = int(868e6)

sdr = adi.Pluto(uri=f"ip:{SDR1_IP}")
sdr.sample_rate = FS
sdr.tx_lo = FC
sdr.rx_lo = FC
sdr.tx_rf_bandwidth = FS
sdr.rx_rf_bandwidth = FS
sdr.tx_hardwaregain_chan0 = float(TX_GAIN)
sdr.gain_control_mode_chan0 = "manual"
sdr.rx_hardwaregain_chan0 = float(RX_GAIN)
sdr.rx_buffer_size = 2**14

# TODO: ton på 100 kHz
if USE_DDS:
	sdr.dds_single_tone(100e3, 0.9)
else:
	n = np.arange(1000)
	tone = 2**14 * 0.5 * np.exp(2j * np.pi * 100e3 / FS * n)
	sdr.tx_cyclic_buffer = True
	sdr.tx(tone)

for _ in range(5):
	x = sdr.rx()
	X = np.abs(np.fft.fftshift(np.fft.fft(x))) ** 2
	f = np.fft.fftshift(np.fft.fftfreq(len(x), 1 / FS))
	k = np.argmax(X)
	snr = 10 * np.log10(X[k] / np.median(X))   # TODO: toppen mot brusgolvet
	peak = np.max(np.abs(x))
	warn = "  CLIPPING, sänk TX_GAIN eller RX_GAIN" if peak > 1800 else ""
	print(f"max |x| = {peak:6.0f}, peak at {f[k] / 1e3:6.1f} kHz, {snr:5.1f} dB over floor{warn}")

if USE_DDS:
	sdr.disable_dds()
else:
	sdr.tx_destroy_buffer()
