# Simple cyclostationary Willie on the SDR, step by step like the PySDR guide.
# Alice and Willie share one SDR (cable + attenuator between TX and RX).
import os
import numpy as np
import adi
import matplotlib.pyplot as plt
from common.config import FC, SDR1_IP
from common.rrc import rrc_taps

# ---------- Settings ----------
FS = 1_500_000      # Willie's sample rate, just wide enough for the DSSS signal (about 1.4 MHz)
SYMBOL_RATE = 100e3 # Alice's symbol rate (BPSK)
SPS = int(FS // SYMBOL_RATE)   # samples per symbol
F0 = 20e3           # Alice's frequency offset, x^2 then gives a peak at 2*F0 = 40 kHz
N = int(0.1 * FS)   # samples per block (0.1 s)
TX_GAIN = -85       # Alice's TX gain (dB)
ALICE_ATT_DB = 30   # extra digital attenuation, TX gain cannot go low enough on its own
RX_GAIN = 60        # Willie's RX gain (dB)
N_AVG = 10          # blocks averaged per decision (10 = 1 s), set to 1 for no averaging
N_NOISE = 30        # decisions with noise only, used for the threshold
N_TEST = 10         # decisions with Alice transmitting
PFA = 0.01          # false alarm rate, 1 %

# ---------- Step 1: create Alice's BPSK signal ----------
num_symbols = N // SPS
bits = np.random.randint(0, 2, num_symbols)
symbols = bits * 2 - 1                           # 0/1 -> -1/+1
pulse_train = np.zeros(num_symbols * SPS)
pulse_train[::SPS] = symbols                     # one symbol, then zeros
h = rrc_taps(0.35, 10, SPS)                      # RRC filter
alice = np.convolve(pulse_train, h, mode="same")
alice = alice * np.exp(2j * np.pi * F0 / FS * np.arange(len(alice)))   # frequency offset
alice = alice / np.max(np.abs(alice)) * 2**14 * 0.5 * 10 ** (-ALICE_ATT_DB / 20)

# ---------- Step 2: set up the SDR ----------
sdr = adi.Pluto(f"ip:{SDR1_IP}")
sdr.sample_rate = int(FS)
sdr.tx_lo = int(FC)
sdr.rx_lo = int(FC)
sdr.tx_rf_bandwidth = int(FS)
sdr.rx_rf_bandwidth = int(FS)
sdr.tx_hardwaregain_chan0 = float(TX_GAIN)
sdr.gain_control_mode_chan0 = "manual"
sdr.rx_hardwaregain_chan0 = float(RX_GAIN)
sdr.rx_buffer_size = N
sdr.tx_cyclic_buffer = True


def send(x):
	# Change what TX repeats, and throw away old RX buffers
	sdr.tx_destroy_buffer()
	sdr.tx(x)
	for _ in range(3):
		sdr.rx()


# ---------- Step 3: Willie's detector ----------
f = np.fft.fftshift(np.fft.fftfreq(N, 1 / FS))   # frequency axis (Hz)


def x2_spectrum(x):
	# Square, take the spectrum and divide by the median (noise ends up around 1)
	x = x - np.mean(x)                           # remove DC
	S = np.abs(np.fft.fftshift(np.fft.fft(x ** 2))) ** 2
	return S / np.median(S)


def measure():
	# One decision: the x^2 spectrum averaged over N_AVG blocks.
	# Averaging smooths the noise floor while Alice's peak stays in the same place.
	spectra, powers = [], []
	for _ in range(N_AVG):
		x = sdr.rx()
		spectra.append(x2_spectrum(x))
		powers.append(np.mean(np.abs(x) ** 2))
	return np.mean(spectra, axis=0), np.mean(powers)


mask = np.abs(f) < 1000                          # always ignore ±1 kHz around 0 Hz (the SDR's own DC leakage)


def statistic(S):
	# Strongest peak among the frequencies that are not masked
	return np.max(S[~mask])


# ---------- Step 4: threshold from noise only ----------
send(np.zeros(N, dtype=complex))                 # Alice silent, TX sends zeros
print(f"Measuring noise ({N_NOISE} decisions)...")
noise = [measure() for _ in range(N_NOISE)]
noise_mean = np.mean([S for S, p in noise], axis=0)
mask = mask | (noise_mean > 3 * np.median(noise_mean))   # also ignore lines that are always there without Alice
print(f"Masked frequencies: {np.sum(mask)}")
threshold = np.quantile([statistic(S) for S, p in noise], 1 - PFA)
p_noise = np.mean([p for S, p in noise])
print(f"Blocks per decision: {N_AVG}, threshold: {threshold:.2f}")

# ---------- Step 5: Alice transmits, how often does Willie detect her? ----------
send(alice)
print(f"Alice transmitting ({N_TEST} decisions)...")
tests = [measure() for _ in range(N_TEST)]
stats = [statistic(S) for S, p in tests]
pd = np.mean([s > threshold for s in stats])
p_total = np.mean([p for S, p in tests])
snr = 10 * np.log10(max(p_total / p_noise - 1, 1e-6))
print("Peak / threshold per decision:", " ".join(f"{s / threshold:.2f}" for s in stats))
print(f"SNR about {snr:.1f} dB (in {FS / 1e6:.1f} MHz), Willie detects Alice in {pd * 100:.0f} % of the decisions")

send(np.zeros(N, dtype=complex))
sdr.tx_destroy_buffer()
sdr.rx_destroy_buffer()

# ---------- Step 6: plot the x^2 spectrum for noise and for Alice ----------
# Show a typical decision: the one with the median statistic, not just the first one
typical = tests[np.argsort(stats)[len(stats) // 2]][0]
fig, ax = plt.subplots(2, 1, figsize=(7, 5), sharex=True, sharey=True)
for a, S, title in zip(ax, [noise[0][0], typical], ["Noise only", f"Noise + Alice (SNR about {snr:.0f} dB)"]):
	k = 20                                       # plot the largest value of every 20 bins, so peaks stay visible
	S_plot = S[:len(S) // k * k].reshape(-1, k).max(axis=1)
	f_plot = f[:len(f) // k * k].reshape(-1, k).mean(axis=1)
	a.plot(f_plot / 1e3, 10 * np.log10(S_plot))
	a.axhline(10 * np.log10(threshold), color="r", linestyle="--", label="Threshold")
	a.set_title(title)
	a.set_ylabel("$x^2$ spectrum [dB]")
	a.grid(True)
ax[0].legend(loc="upper right")
ax[1].set_xlabel("Frequency [kHz]")
ax[1].set_xlim(-200, 200)
ax[1].set_ylim(-30, 40)
fig.tight_layout()
plt.show()
os._exit(0)                                      # exit directly, otherwise libiio can crash (segfault)
