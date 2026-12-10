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
SEARCH_KHZ = 100    # only search ±100 kHz in the x^2 spectrum, two SDRs differ by at most about ±22 kHz (peak within ±44 kHz)
SPURS_KHZ = [-21, -29]   # Willie's own SDR creates lines here in the x^2 spectrum (they drift slowly between days)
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
mask = np.abs(f) < 5000                          # always ignore ±5 kHz around 0 Hz (the SDR's own DC leakage and its ±4 kHz lines)
mask = mask | (np.abs(f) > SEARCH_KHZ * 1e3)     # and everything outside the search range
for spur in SPURS_KHZ:
	mask = mask | (np.abs(f - spur * 1e3) < 2000) # and ±2 kHz around Willie's own known lines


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
# Median over the calibration decisions, so a short burst from another device does not count as a fixed line
cal_median = np.median(cal, axis=0)
mask = mask | (cal_median > 3 * np.median(cal_median))   # also ignore lines that are always there without Alice
# A line that is always there but drifts a little is missed by the mask above, since it moves between bins.
# If the strongest calibration peak sits at almost the same frequency most of the time, mask ±1.5 kHz around it.
for _ in range(5):
	cal_freqs = np.array([strongest_peak(S)[1] for S in cal])
	values, counts = np.unique(np.round(cal_freqs / 1e3), return_counts=True)
	if np.max(counts) < N_CAL / 10:              # the same frequency in at least 10 % of the decisions counts as a fixed line
		break
	line = np.median(cal_freqs[np.round(cal_freqs / 1e3) == values[np.argmax(counts)]])
	mask = mask | (np.abs(f - line) < 1500)
	print(f"  masked a fixed line at {line / 1e3:.1f} kHz")
cal_peaks = np.array([strongest_peak(S)[0] for S in cal])
cal_freqs = np.array([strongest_peak(S)[1] for S in cal])
# Show where the strongest calibration peaks are, to see what sets the threshold
for i in np.argsort(cal_peaks)[-5:][::-1]:
	print(f"  calibration peak {cal_peaks[i]:7.1f} at {cal_freqs[i] / 1e3:7.1f} kHz")
# Drop calibration decisions with a short burst from another device, they would make the threshold far too high
quiet = cal_peaks < 2 * np.median(cal_peaks)
threshold = np.quantile(cal_peaks[quiet], 1 - PFA)
print(f"Masked frequencies: {np.sum(mask)}, dropped {np.sum(~quiet)} calibration decisions with bursts, threshold: {threshold:.2f}")
print("Listening, press Ctrl+C to stop")

# ---------- Step 4: listen continuously ----------
prev_hit, prev_freq = False, 0.0
try:
	while True:
		start = time.time()
		S = measure()
		peak, freq = strongest_peak(S)
		used = time.time() - start
		hit = peak > threshold
		# A real transmission stays at the same frequency, random noise peaks do not.
		# Only raise the alarm when two decisions in a row are above the threshold at the same frequency.
		if hit and prev_hit and abs(freq - prev_freq) < 500:
			alarm = "ALARM"
		elif hit:
			alarm = "(above threshold once)"
		else:
			alarm = ""
		prev_hit, prev_freq = hit, freq
		# The x^2 peak is at 2*f0, so Alice's frequency offset is half of it
		print(f"{time.strftime('%H:%M:%S')}  peak/threshold {peak / threshold:5.2f}  at {freq / 1e3:7.1f} kHz (f0 = {freq / 2e3:6.1f} kHz)  {alarm}")
		if used > 1.2 * N_AVG * N / FS:
			print(f"  warning: processing took {used:.2f} s, slower than real time, samples may be lost")
except KeyboardInterrupt:
	print("Stopped")

sdr.rx_destroy_buffer()
os._exit(0)                                      # exit directly, otherwise libiio can crash (segfault)
