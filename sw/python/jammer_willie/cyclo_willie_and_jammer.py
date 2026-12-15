# Cyclostationary Willie in the same test as willie_and_jammer.py.
# Instead of the buffer power, Willie looks for a peak in the x^2 spectrum. BPSK (also DSSS with BPSK chips)
# gives a line at 2*f0, where f0 is the frequency offset between Alice and Willie.
# The jammer is complex Gaussian noise, so it gives no line in x^2, and dividing by the median removes
# its power changes. Every buffer is one decision, same as in willie_and_jammer.py.
from common.config import FS, FC
from jammer_willie.willie_and_jammer import (configure, new_jammer, willie_rx, psd_db,
	SEED, WILLIE_GAIN, JAMMER_GAIN, L_PERIOD)
import os, time, queue, threading
import numpy as np
import adi
from matplotlib.figure import Figure

# ---------------- parameters ----------------
PFA_TARGET = 0.05           # false alarms per buffer, same as willie_and_jammer.py
N_CAL = 100                 # jammer-only buffers used for calibration
DC_GUARD = 5000             # always ignore ±5 kHz around 0 Hz (the SDR's own DC leakage)
SEARCH_KHZ = 100            # only search ±100 kHz, two SDRs differ by at most about ±22 kHz (peak within ±44 kHz)
OUT_DIR = "willie_detections/cyclo_willie"

save_q = queue.Queue(maxsize=20)
f = np.fft.fftshift(np.fft.fftfreq(L_PERIOD, 1 / FS))   # frequency axis of the x^2 spectrum (Hz)


# ---------------- Willie ----------------
def x2_spectrum(y):
	# Square, take the spectrum and divide by the median (noise ends up around 1)
	y = y.astype(np.complex128)
	y = y - np.mean(y)                                     # remove DC
	S = np.abs(np.fft.fftshift(np.fft.fft(y ** 2))) ** 2
	return (S / np.median(S)).astype(np.float32)


def strongest_peak(S, mask):
	# Willie's test statistic: strongest peak among the frequencies that are not masked, and where it is
	S = np.where(mask, 0, S)
	k = np.argmax(S)
	return S[k], f[k]


def calibrate(dev, rng):
	mask = (np.abs(f) < DC_GUARD) | (np.abs(f) > SEARCH_KHZ * 1e3)
	spectra, psds = [], []
	for _ in range(N_CAL):
		#new_jammer(dev, rng)                  # same procedure as in the main loop
		y = willie_rx(dev)
		spectra.append(x2_spectrum(y))
		psds.append(psd_db(y)[1])
	spectra = np.array(spectra)

	# Ignore lines that are always there without Alice (the median ignores short bursts from other devices)
	cal_median = np.median(spectra, axis=0)
	mask = mask | (cal_median > 3 * np.median(cal_median))
	# A fixed line that drifts a little moves between bins. If the strongest peak sits at
	# almost the same frequency in at least 10 % of the buffers, mask ±1.5 kHz around it.
	for _ in range(5):
		freqs = np.array([strongest_peak(S, mask)[1] for S in spectra])
		values, counts = np.unique(np.round(freqs / 1e3), return_counts=True)
		if np.max(counts) < N_CAL / 10:
			break
		line = np.median(freqs[np.round(freqs / 1e3) == values[np.argmax(counts)]])
		mask = mask | (np.abs(f - line) < 1500)
		print(f"  masked a fixed line at {line / 1e3:.1f} kHz")

	# Drop buffers with a short burst from another device, they would make the threshold far too high
	peaks = np.array([strongest_peak(S, mask)[0] for S in spectra])
	quiet = peaks < 2 * np.median(peaks)
	return dict(
		mask=mask,
		thr=np.quantile(peaks[quiet], 1 - PFA_TARGET),   # about 5% false alarms
		n_drop=int(np.sum(~quiet)),
		x2=np.mean(spectra[quiet], axis=0),
		psd=np.mean(psds, axis=0),
	)


# ---------------- plotting / saving worker ----------------
def plot_detection(item, cal, path):
	y, ts, peak, freq = item
	S = x2_spectrum(y)
	fp, p = psd_db(y)
	zoom = np.abs(f) < 1.5 * SEARCH_KHZ * 1e3

	fig = Figure(figsize=(10, 4))
	a1, a2 = fig.subplots(1, 2)

	a1.plot(fp, cal["psd"], label="calibration (jammer only)")
	a1.plot(fp, p, label="flagged capture")
	a1.set_xlabel("Frequency (MHz)")
	a1.set_ylabel("PSD (dB/Hz)")
	a1.set_title("Willie spectrum")
	a1.legend()

	a2.plot(f[zoom] / 1e3, 10 * np.log10(cal["x2"][zoom]), lw=1, label="calibration (jammer only)")
	a2.plot(f[zoom] / 1e3, 10 * np.log10(S[zoom]), lw=1, label="flagged capture")
	a2.axhline(10 * np.log10(cal["thr"]), ls="--", c="r", label=f"threshold (PFA {PFA_TARGET:.0%})")
	a2.plot(freq / 1e3, 10 * np.log10(peak), "rv", ms=6, label=f"peak at {freq / 1e3:.1f} kHz")
	a2.set_xlabel("Frequency (kHz)")
	a2.set_ylabel("x^2 spectrum / median (dB)")
	a2.set_title("x^2 spectrum")
	a2.legend(fontsize=8)

	fig.suptitle(f"Willie DETECTION  |  x^2 peak {peak:.1f}  >  threshold {cal['thr']:.1f}  (f0 = {freq / 2e3:.1f} kHz)")
	fig.tight_layout()
	fig.savefig(path + ".png", dpi=150)


def saver(cal):
	os.makedirs(OUT_DIR, exist_ok=True)
	while True:
		item = save_q.get()
		if item is None:
			break
		y, ts, peak, freq = item
		base = os.path.join(OUT_DIR, f"detect_{ts}")
		np.savez_compressed(base + ".npz", samples=y, sample_rate=FS, fc=FC,
							rx_gain=WILLIE_GAIN, jammer_gain=JAMMER_GAIN,
							x2_peak=peak, x2_freq=freq, thr=cal["thr"])
		plot_detection(item, cal, base)
		print(f"   saved {base}.png")


# ---------------- main ----------------
def main():
	rng = np.random.default_rng(SEED)
	dev = adi.ad9361(uri="ip:ant.local")
	configure(dev)
	t = None

	try:
		print(f"Calibrating Willie on jammer only ({N_CAL} buffers). Keep Alice OFF...")
		cal = calibrate(dev, rng)
		print(f"Masked frequencies: {np.sum(cal['mask'])}, dropped {cal['n_drop']} buffers with bursts")
		print(f"x^2 threshold: {cal['thr']:.2f}")
		print("Calibration done. Alice can start transmitting now. Ctrl+C to stop.\n")

		t = threading.Thread(target=saver, args=(cal,))
		t.start()

		n_tot = n_det = n_drop = 0
		while True:
			#new_jammer(dev, rng)
			y = willie_rx(dev)
			peak, freq = strongest_peak(x2_spectrum(y), cal["mask"])
			n_tot += 1
			flagged = peak > cal["thr"]
			if flagged:
				n_det += 1
				try:
					save_q.put_nowait((y.copy(), int(time.time() * 1000), peak, freq))
				except queue.Full:
					n_drop += 1
			tag = ">>> DETECTION <<<" if flagged else "ok"
			print(f"[{n_tot:4d}] x^2 peak {peak:7.1f} at {freq / 1e3:6.1f} kHz (thr {cal['thr']:.1f})  {tag}  "
				  f"| detections {n_det}/{n_tot} ({100 * n_det / n_tot:.0f}%), dropped {n_drop}")

	except KeyboardInterrupt:
		print("\nStopping.")
	finally:
		dev.tx_destroy_buffer()
		save_q.put(None)
		if t is not None:
			t.join()


if __name__ == "__main__":
	main()
