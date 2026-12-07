# TODO: kan Willie upptäcka Alice när hon skickar DSSS? Alice och Willie delar SDR (kabel + dämpare).
# Alice skickar DSSS (BPSK-chips, SF 127) hela tiden på olika styrka. För varje styrka mäts
#  - Willie: P_D för x^2 och |x|^2 med tre fönsterlängder (16 ms, 131 ms, 1 s), blind
#  - Bob: BER efter avspridning (Bob känner koden och tidpunkten, "genie", för att se hans gräns)
# Där Bob klarar sig men Willie inte ser något är Alice covert.
import os
import time
import adi
import numpy as np
import matplotlib.pyplot as plt
from common.config import FS, FC, SDR1_IP, ROLLOFF, RRC_SPAN
from common.rrc import rrc_taps
from alice.sdr_tx import SdrTx
from alice.settings import DAC_SCALE
from willie.willie_rx import setup_willie
from willie.willie_cyclo_rx import KINDS, feature, DC_GUARD

CHIP_RATE = 100_000
SPC = FS // CHIP_RATE                  # TODO: 10 samples per chip
SF = 127                               # TODO: chips per bit, processing gain 21 dB
N_SYM = 1660                           # TODO: 2.1 s data i cyklisk buffer, längre än Willies längsta fönster
F0 = 20_000                            # TODO: frekvensfel, som en separat SDR
RX_GAIN = 60
ALICE_ATT_DB = 46                      # TODO: digital dämpning så att vi når ner till ca -40 dB
GAINS = np.concatenate([np.arange(-89, -55, 3), [-50, -45, -40, -35]])  # TODO: tätt + starka punkter för SNR
N_BUF = 2**20                          # TODO: 1 s per rx
WINDOWS = [2**14, 2**17, 2**20]        # TODO: Willies fönster, 16 ms, 131 ms, 1 s
N_CAL = 50                             # TODO: brusbuffertar (ca 1 min)
N_TEST = 10                            # TODO: buffertar per styrka
PFA = 0.01                             # TODO: falsklarm per buffer (per sekund)
OUT = "willie_captures"

rng = np.random.default_rng(1)
CODE = rng.choice([-1.0, 1.0], SF)    # TODO: står för guldkoden, samma statistik för Willie
H = rrc_taps(ROLLOFF, RRC_SPAN, SPC)


def alice_dsss():
	# TODO: DSSS med RRC, cirkulär filtrering så att den cykliska bufferten inte får hack
	bits = rng.integers(0, 2, N_SYM)
	chips = np.repeat(2.0 * bits - 1, SF) * np.tile(CODE, N_SYM)
	L = len(chips) * SPC
	up = np.zeros(L, dtype=complex)
	up[::SPC] = chips
	h = np.zeros(L)
	h[:len(H)] = H
	h = np.roll(h, -(len(H) // 2))
	x = np.fft.ifft(np.fft.fft(up) * np.fft.fft(h))
	x = x / np.max(np.abs(x)) * DAC_SCALE * 10 ** (-ALICE_ATT_DB / 20)
	return x * np.exp(2j * np.pi * F0 / FS * np.arange(L)), bits


def mask_for(n_win):
	# TODO: samma mask som learn_mask men bara DC-skyddet, linjer i bruset tas ändå av tröskeln
	k = int(np.ceil(DC_GUARD / FS * n_win))
	m = np.zeros(n_win, dtype=bool)
	m[:k + 1] = True
	m[-k:] = True
	return m


MASKS = {w: mask_for(w) for w in WINDOWS}


def willie_stats(x):
	# TODO: för varje fönsterlängd och feature, största linjen i något fönster i bufferten
	s = {}
	for w in WINDOWS:
		hop = w // 2 if w < len(x) else w
		for kind in KINDS:
			best = 0
			for i in range(0, len(x) - w + 1, hop):
				S = feature(x[i:i + w], kind)
				S[MASKS[w]] = 0
				best = max(best, np.max(S))
			s[(w, kind)] = best
	s["energy"] = np.mean(np.abs(x) ** 2)
	return s


def bob_ber(y, tx, bits):
	# TODO: Bob känner koden, F0 och vad som skickats ("genie"), hittar fördröjningen med korrelation
	L = len(tx)
	ext = np.concatenate([tx, tx])
	n = 1 << int(np.ceil(np.log2(len(ext) + len(y))))
	c = np.fft.ifft(np.fft.fft(ext, n) * np.conj(np.fft.fft(y, n)))[:L]
	d = int(np.argmax(np.abs(c)))     # TODO: y[i] liknar tx[(i + d) % L]
	a = c[d]
	idx = (np.arange(len(y)) + d) % L
	z = y * np.exp(1j * np.angle(a)) * np.exp(-2j * np.pi * F0 / FS * idx)
	z = np.convolve(z, H, mode="same")   # TODO: matchat filter
	k0 = (-d) % SPC
	pos = np.arange(k0, len(z), SPC)
	chip = ((pos + d) % L) // SPC         # TODO: vilket chip i den skickade bufferten
	sym = chip // SF
	vals = np.real(z[pos]) * CODE[chip % SF]
	acc = np.bincount(sym, weights=vals, minlength=N_SYM)
	cnt = np.bincount(sym, minlength=N_SYM)
	full = cnt == SF                      # TODO: bara hela symboler
	dec = (acc[full] > 0).astype(int)
	return np.mean(dec != bits[full])


def run(device, willie, alice):
	tx, bits = alice_dsss()
	silence = np.zeros(len(tx), dtype=complex)

	# TODO: Alice tyst, TX skickar nollor (testbänk, se willie_cyclo_features_experiment)
	alice.send(silence, cyclic=True)
	for _ in range(3):
		willie.rx()
	cal = [willie_stats(willie.rx()) for _ in range(N_CAL)]
	keys = [(w, k) for w in WINDOWS for k in KINDS]
	pfa = PFA / len(KINDS)
	# TODO: tröskel som i features-experimentet, kvantil vid 0.1 och förlängd svans
	thr = {key: np.quantile([s[key] for s in cal], 0.9) + np.log(0.1 / pfa) / np.log(2) for key in keys}
	e = np.array([s["energy"] for s in cal])
	thr["energy"] = np.mean(e) + 2.33 * np.std(e)     # TODO: energidetektor med känt brus, 1 %
	p_noise = np.mean(e)
	print("Thresholds:", {str(k): round(float(v), 1) for k, v in thr.items()})

	alice.send(tx, cyclic=True)
	pd = {k: [] for k in thr}
	ber, power = [], []
	for g in GAINS:
		device.tx_hardwaregain_chan0 = float(g)
		for _ in range(2):
			willie.rx()
		res = []
		for i in range(N_TEST):
			y = willie.rx()
			res.append(willie_stats(y))
			if i == 0:
				ber.append(bob_ber(y, tx, bits))
		for k in thr:
			pd[k].append(np.mean([s[k] > thr[k] for s in res]))
		power.append(np.mean([s["energy"] for s in res]))
		print(f"TX {g:6.1f} dB  Bob BER {ber[-1]:.4f}  " + "  ".join(
			f"{w // 1000 if w < 2**20 else 1000}k {pd[(w, 'x2')][-1]:.1f}/{pd[(w, 'abs2')][-1]:.1f}" for w in WINDOWS)
			+ f"  energy {pd['energy'][-1]:.1f}")
	alice.send(silence, cyclic=True)

	# TODO: SNR från effekt, förankrad i de starka punkterna (som i pysdr-experimentet)
	snr_meas = 10 * np.log10(np.maximum(np.array(power) / p_noise - 1, 1e-6))
	strong = snr_meas > 10
	snr = GAINS + np.median(snr_meas[strong] - GAINS[strong]) if np.any(strong) else snr_meas
	return dict(snr=snr, pd=pd, ber=np.array(ber), thr=thr)


def plot(r):
	os.makedirs(OUT, exist_ok=True)
	ts = int(time.time())
	fig, ax = plt.subplots(2, 1, figsize=(7, 7), sharex=True)
	names = {2**14: "16 ms", 2**17: "131 ms", 2**20: "1 s"}
	for w in WINDOWS:
		line, = ax[0].plot(r["snr"], r["pd"][(w, "x2")], "o-", label=f"x2, {names[w]}")
		ax[0].plot(r["snr"], r["pd"][(w, "abs2")], "s--", color=line.get_color(), label=f"abs2, {names[w]}")
	ax[0].plot(r["snr"], r["pd"]["energy"], "k^:", label="energy, 1 s (known noise)")
	ax[0].set_ylabel(f"Willie P_D (P_FA = {PFA} per s)")
	ax[0].legend(fontsize=8)
	ax[0].grid(True)
	ax[1].semilogy(r["snr"], np.maximum(r["ber"], 1e-4), "o-")
	ax[1].set_ylabel("Bob BER")
	ax[1].set_xlabel("Estimated SNR in 1 MHz band [dB]")
	ax[1].grid(True, which="both")
	fig.tight_layout()
	fig.savefig(f"{OUT}/dsss_willie_bob_{ts}.png", dpi=200)
	np.savez(f"{OUT}/dsss_willie_bob_{ts}.npz", gains=GAINS, snr=r["snr"], ber=r["ber"],
			 **{f"pd_{k[0]}_{k[1]}" if isinstance(k, tuple) else f"pd_{k}": v for k, v in r["pd"].items()})
	print(f"Saved in {OUT}/ ({ts})")
	plt.show()


def main():
	device = adi.Pluto(uri=f"ip:{SDR1_IP}")
	willie = setup_willie(sdr=device, buffer_size=N_BUF, rx_gain=RX_GAIN)
	with SdrTx(SDR1_IP, FC, FS, float(GAINS[0]), sdr=device) as alice:
		r = run(device, willie, alice)
	device.rx_destroy_buffer()
	plot(r)


if __name__ == "__main__":
	main()
