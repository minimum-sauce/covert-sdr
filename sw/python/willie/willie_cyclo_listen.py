# Willie listens continuously and raises an alarm when he detects a BPSK transmission.
# Runs on Willie's own SDR, Alice transmits from another SDR. Willie knows nothing about
# when Alice transmits, her exact frequency or her symbol rate, only that she uses BPSK.
import os
import time
import numpy as np
import adi
from common.config import FC

# ---------- Settings ----------
WILLIE_URI = "ip:192.168.1.10"   # Willie's SDR
FS = 1_500_000      # Willie's sample rate, wide enough for the DSSS signal (about 1.4 MHz)
N = int(0.1 * FS)   # samples per block (0.1 s)
N_AVG = 10          # blocks averaged per decision (10 = 1 s), set to 1 for faster but less sensitive decisions
RX_GAIN = 60        # Willie's RX gain (dB)
N_CAL = 60          # decisions used to set the threshold, the channel must be empty during this time
PFA = 0.01          # false alarms per decision, 1 % gives about one false alarm per 100 decisions

# ---------- Step 1: set up Willie's SDR (receive only) ----------
sdr = adi.Pluto(WILLIE_URI)
sdr.sample_rate = int(FS)
sdr.rx_lo = int(FC)
sdr.rx_rf_bandwidth = int(FS)
sdr.gain_control_mode_chan0 = "manual"
sdr.rx_hardwaregain_chan0 = float(RX_GAIN)
sdr.rx_buffer_size = N
sdr.tx_hardwaregain_chan0 = -89.0                # make sure Willie's own transmitter is as quiet as possible
for _ in range(3):
	sdr.rx()                                     # throw away old buffers

# ---------- Step 2: Willie's detector ----------
f = np.fft.fftshift(np.fft.fftfreq(N, 1 / FS))   # frequency axis (Hz)
mask = np.abs(f) < 1000                          # always ignore ±1 kHz around 0 Hz (the SDR's own DC leakage)


def x2_spectrum(x):
	# Square, take the spectrum and divide by the median (noise ends up around 1)
	x = x - np.mean(x)                           # remove DC
	S = np.abs(np.fft.fftshift(np.fft.fft(x ** 2))) ** 2
	return S / np.median(S)


def measure():
	# One decision: the x^2 spectrum averaged over N_AVG blocks
	return np.mean([x2_spectrum(sdr.rx()) for _ in range(N_AVG)], axis=0)


def strongest_peak(S):
	# Strongest peak among the frequencies that are not masked, and where it is
	S = S.copy()
	S[mask] = 0
	k = np.argmax(S)
	return S[k], f[k]


# ---------- Step 3: calibrate on an empty channel ----------
print(f"Calibrating for about {N_CAL * N_AVG * N / FS:.0f} s, make sure nobody transmits...")
cal = [measure() for _ in range(N_CAL)]
cal_mean = np.mean(cal, axis=0)
mask = mask | (cal_mean > 3 * np.median(cal_mean))   # also ignore lines that are always there without Alice
threshold = np.quantile([strongest_peak(S)[0] for S in cal], 1 - PFA)
print(f"Masked frequencies: {np.sum(mask)}, threshold: {threshold:.2f}")
print("Listening, press Ctrl+C to stop")

# ---------- Step 4: listen continuously ----------
try:
	while True:
		start = time.time()
		S = measure()
		peak, freq = strongest_peak(S)
		used = time.time() - start
		alarm = "ALARM" if peak > threshold else ""
		# The x^2 peak is at 2*f0, so Alice's frequency offset is half of it
		print(f"{time.strftime('%H:%M:%S')}  peak/threshold {peak / threshold:5.2f}  at {freq / 1e3:7.1f} kHz (f0 = {freq / 2e3:6.1f} kHz)  {alarm}")
		if used > 1.2 * N_AVG * N / FS:
			print(f"  warning: processing took {used:.2f} s, slower than real time, samples may be lost")
except KeyboardInterrupt:
	print("Stopped")

sdr.rx_destroy_buffer()
os._exit(0)                                      # exit directly, otherwise libiio can crash (segfault)
