import numpy as np
import matplotlib.pyplot as plt

# TODO: samma värden som i projektet (config.py)
FS = 1e6          # samplingsfrekvens
SPS = 10          # samples per symbol -> symboltakt 100 kHz
BETA = 0.35       # rolloff
F0 = 20e3         # frekvensfel mellan Alice och Willie
N = 100_000       # samples per mätning


# ---------- Steg 1: Alice signal ----------
def rrc(beta, span, sps):
	# TODO: rot-upphöjd cosinus, enkel version
	t = np.arange(-span * sps / 2, span * sps / 2 + 1) / sps
	h = np.zeros_like(t)
	for i, ti in enumerate(t):
		if ti == 0:
			h[i] = 1 + beta * (4 / np.pi - 1)
		elif abs(abs(4 * beta * ti) - 1) < 1e-8:
			h[i] = beta / np.sqrt(2) * ((1 + 2 / np.pi) * np.sin(np.pi / (4 * beta)) + (1 - 2 / np.pi) * np.cos(np.pi / (4 * beta)))
		else:
			h[i] = (np.sin(np.pi * ti * (1 - beta)) + 4 * beta * ti * np.cos(np.pi * ti * (1 + beta))) / (np.pi * ti * (1 - (4 * beta * ti) ** 2))
	return h / np.sqrt(np.sum(h ** 2))


def alice(n):
	# TODO: BPSK med RRC-pulser och frekvensfel, effekt 1
	bits = np.random.randint(0, 2, n // SPS + 20)
	up = np.zeros(len(bits) * SPS)
	up[::SPS] = 2 * bits - 1
	x = np.convolve(up, rrc(BETA, 10, SPS), mode="same")[:n]
	x = x * np.exp(2j * np.pi * F0 / FS * np.arange(n))
	return x / np.sqrt(np.mean(np.abs(x) ** 2))


def noise(n):
	# TODO: komplext vitt brus, effekt 1
	return (np.random.randn(n) + 1j * np.random.randn(n)) / np.sqrt(2)


def received(snr_db, n=N):
	# TODO: det Willie tar emot, snr_db = None betyder bara brus
	if snr_db is None:
		return noise(n)
	return np.sqrt(10 ** (snr_db / 10)) * alice(n) + noise(n)


# ---------- Steg 2: SCF, för att titta ----------
def scf_fsm(x, alphas, nw=256):
	# TODO: spektral korrelation, frequency smoothing method (pysdr)
	n = len(x)
	X = np.fft.fftshift(np.fft.fft(x))
	scf = np.zeros((len(alphas), n // nw))
	for i, a in enumerate(alphas):
		shift = int(a * n / 2)
		s = np.roll(X, -shift) * np.conj(np.roll(X, shift))
		scf[i] = np.abs(s[:n // nw * nw].reshape(-1, nw).mean(axis=1))
	scf[0] = 0  # TODO: alfa = 0 är vanliga spektrumet
	return scf


# ---------- Steg 3: enkla features, för att detektera ----------
def feature(x, kind):
	# TODO: |x|^2 ger symboltakt, x^2 ger 2*F0 (bara BPSK)
	x = x - np.mean(x)
	v = np.abs(x) ** 2 if kind == "abs2" else x ** 2
	if kind == "abs2":
		v = v - np.mean(v)
	S = np.abs(np.fft.fft(v)) ** 2
	return S / np.median(S)


def statistic(x, kind):
	# TODO: blind Willie, största toppen var som helst
	return np.max(feature(x, kind))


def calibrate(kind, pfa=0.01, runs=300):
	# TODO: tröskel från bara brus, så att falsklarm = pfa
	stats = [statistic(received(None), kind) for _ in range(runs)]
	return np.quantile(stats, 1 - pfa)


def energy_statistic(x):
	# TODO: vanlig energidetektor för jämförelse
	return np.mean(np.abs(x) ** 2)


def main():
	f = np.fft.fftfreq(N, 1 / FS) / 1e3

	# TODO: figur 1, SCF för brus och för brus + Alice
	alphas = np.arange(0, 0.3, 0.002)
	extent = (-FS / 2e3, FS / 2e3, 0.3 * FS / 1e3, 0)
	fig, ax = plt.subplots(2, 1, figsize=(5, 7), sharex=True)  # TODO: paneler under varandra
	for a, snr, name in zip(ax, [None, 0], ["Noise only", "Noise + Alice (0 dB)"]):
		s = scf_fsm(received(snr), alphas)
		a.imshow(s, aspect="auto", extent=extent, vmax=np.max(s) / 2)
		a.set_title(name)
		a.set_xlabel("Frequency [kHz]")
	ax[0].set_ylabel("Cyclic frequency [kHz]")

	# TODO: figur 2, features vid -10 dB
	x = received(-10)
	fig, ax = plt.subplots(2, 1, sharex=True)
	for a, kind in zip(ax, ["abs2", "x2"]):
		a.plot(np.fft.fftshift(f), 10 * np.log10(np.fft.fftshift(feature(x, kind))))
		a.set_ylabel(kind + " [dB]")
	ax[1].set_xlabel("Cyclic frequency [kHz]")
	ax[0].set_title("Features at SNR = -10 dB")

	# TODO: figur 3, sannolikhet att upptäcka mot SNR
	snrs = np.arange(-25, 1, 2.5)
	plt.figure()
	for kind in ["abs2", "x2"]:
		th = calibrate(kind)
		pd = [np.mean([statistic(received(s), kind) > th for _ in range(50)]) for s in snrs]
		plt.plot(snrs, pd, "o-", label=kind)
	noise_e = [energy_statistic(received(None)) for _ in range(300)]
	th = np.quantile(noise_e, 0.99)
	pd = [np.mean([energy_statistic(received(s)) > th for _ in range(50)]) for s in snrs]
	plt.plot(snrs, pd, "o-", label="energy (known noise)")
	plt.xlabel("SNR [dB]")
	plt.ylabel("P_D (P_FA = 0.01)")
	plt.legend()
	plt.grid(True)
	plt.show()


if __name__ == "__main__":
	main()