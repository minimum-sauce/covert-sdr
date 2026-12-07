# TODO: samma experiment som i rapporten (cyclo_tutorial.py), men på riktig SDR.
# Alice och Willie är samma SDR. Alice skickar slumpmässig BPSK med frekvensfel F0,
# Willie mäter med brus och med Alice på olika TX gain.
import os
import time
import adi
import numpy as np
import matplotlib.pyplot as plt
from alice.tx_chain import to_samples
from alice.sdr_tx import SdrTx
from common.config import FS, FC, SDR1_IP
from willie.willie_rx import setup_willie
from willie.willie_cyclo_rx import N, KINDS, feature, learn_mask, statistic
from willie.cyclo_tutorial import scf_fsm

F0 = 20_000                           # TODO: frekvensfel som i rapporten, 2*F0 = 40 kHz i x^2
RX_GAIN = 60                          # TODO: högre så att brus syns över ADC-steget
ALICE_ATT_DB = 35                     # TODO: extra digital dämpning, TX gain räcker inte ner till låg SNR
GAINS = np.concatenate([np.arange(-89, -55, 2), [-50, -45, -40]])  # TODO: tätt kring gränsen + några starka punkter för SNR-skattningen
GAIN_SHOW = -69                       # TODO: TX gain för figur 1 och 2
N_CAL = 200                           # TODO: brusmätningar för trösklar
N_TEST = 100                          # TODO: mätningar per TX gain
PFA = 0.01
OUT = "willie_captures"


def alice_samples(n_bits=6000):
	# TODO: slumpmässiga bitar, inte ett paket, så att bara symboltakten syns
	bits = np.random.randint(0, 2, n_bits)
	x = to_samples(bits, FS)
	period = FS // F0                 # TODO: 50 samples, tonen måste gå jämnt upp i cyklisk buffer
	x = np.concatenate([x, np.zeros(-len(x) % period)])
	x = x * 10 ** (-ALICE_ATT_DB / 20)  # TODO: dämpa Alice digitalt
	return x * np.exp(2j * np.pi * F0 / FS * np.arange(len(x)))


def flush(willie, n=2):
	# TODO: släng gamla buffrar efter en ändring
	for _ in range(n):
		willie.rx()


def stats(x, mask):
	# TODO: samma statistik som i rapporten + energi
	s = {kind: statistic(x, kind, mask) for kind in KINDS}
	s["energy"] = np.mean(np.abs(x) ** 2)
	return s


def run(device, willie, alice):
	samples = alice_samples()

	# TODO: steg 1, Alice tyst (TX skickar nollor så att hårdvaran är samma som sen)
	alice.send(np.zeros(len(samples), dtype=complex), cyclic=True)
	flush(willie)
	mask = learn_mask(willie)
	noise = [stats(willie.rx(), mask) for _ in range(N_CAL)]
	noise_block = willie.rx()
	thr = {k: np.quantile([s[k] for s in noise], 1 - PFA) for k in KINDS + ["energy"]}
	p_noise = np.mean([s["energy"] for s in noise])
	print("Masked bins:", {k: int(m.sum()) for k, m in mask.items()})
	print("Thresholds:", {k: round(float(v), 1) for k, v in thr.items()})

	# TODO: steg 2, Alice skickar, testa varje TX gain
	alice.send(samples, cyclic=True)
	pd = {k: [] for k in thr}
	power = []
	alice_block = None
	for g in GAINS:
		device.tx_hardwaregain_chan0 = float(g)
		flush(willie)
		res = []
		for _ in range(N_TEST):
			x = willie.rx()
			res.append(stats(x, mask))
		if alice_block is None and g >= GAIN_SHOW:
			alice_block = x
		for k in thr:
			pd[k].append(np.mean([s[k] > thr[k] for s in res]))
		power.append(np.mean([s["energy"] for s in res]))
		print(f"TX {g:6.1f} dB  " + "  ".join(f"{k} {pd[k][-1]:.2f}" for k in thr))
	alice.send(np.zeros(len(samples), dtype=complex), cyclic=True)

	# TODO: SNR från uppmätt effekt. Vid låg SNR är det osäkert, så använd
	# att SNR följer TX gain dB för dB och anpassa en konstant på de starka punkterna
	snr_meas = 10 * np.log10(np.maximum(np.array(power) / p_noise - 1, 1e-6))
	strong = snr_meas > 10
	offset = np.median(snr_meas[strong] - GAINS[strong]) if np.any(strong) else 0
	snr = GAINS + offset if np.any(strong) else snr_meas

	return dict(mask=mask, thr=thr, pd=pd, snr=snr, power=power, p_noise=p_noise,
				noise_block=noise_block, alice_block=alice_block)


def plot(r):
	os.makedirs(OUT, exist_ok=True)
	ts = int(time.time())

	# TODO: figur 1, SCF för brus och för Alice
	alphas = np.arange(0, 0.3, 0.002)
	extent = (-FS / 2e3, FS / 2e3, 0.3 * FS / 1e3, 0)
	scfs = []
	for x in [r["noise_block"], r["alice_block"]]:
		x = x - np.mean(x)
		scfs.append(scf_fsm(x / np.std(x), alphas))
	vmax = np.max(scfs[1]) / 2                 # TODO: samma färgskala i båda, satt av Alice
	fig, ax = plt.subplots(2, 1, figsize=(5, 7), sharex=True)
	for a, s, name in zip(ax, scfs, ["Noise only", f"Noise + Alice (TX {GAIN_SHOW} dB)"]):
		a.imshow(s, aspect="auto", extent=extent, vmax=vmax)
		a.set_title(name)
		a.set_ylabel("Cyclic frequency [kHz]")
	ax[1].set_xlabel("Frequency [kHz]")
	fig.tight_layout()
	fig.savefig(f"{OUT}/scf_sdr_{ts}.png", dpi=200)

	# TODO: figur 2, features med Alice, maskade bins visas inte
	f = np.fft.fftshift(np.fft.fftfreq(N, 1 / FS)) / 1e3
	fig, ax = plt.subplots(2, 1, sharex=True)
	for a, kind in zip(ax, KINDS):
		S = feature(r["alice_block"], kind)
		S[r["mask"][kind]] = np.nan
		a.plot(f, 10 * np.log10(np.fft.fftshift(S)))
		a.axhline(10 * np.log10(r["thr"][kind]), color="r", ls="--")
		a.set_ylabel(kind + " [dB]")
	ax[0].set_title(f"Features at TX {GAIN_SHOW} dB")
	ax[1].set_xlabel("Cyclic frequency [kHz]")
	fig.tight_layout()
	fig.savefig(f"{OUT}/features_sdr_{ts}.png", dpi=200)

	# TODO: figur 3, sannolikhet att upptäcka mot SNR
	fig = plt.figure()
	for k, name in zip(KINDS + ["energy"], ["abs2", "x2", "energy (known noise)"]):
		plt.plot(r["snr"], r["pd"][k], "o-", label=name)
	plt.xlabel("Estimated SNR [dB]")
	plt.ylabel(f"P_D (P_FA = {PFA})")
	plt.legend()
	plt.grid(True)
	fig.savefig(f"{OUT}/pd_vs_snr_sdr_{ts}.png", dpi=200)

	np.savez(f"{OUT}/cyclo_pysdr_{ts}.npz", gains=GAINS, snr=r["snr"], power=r["power"],
			 p_noise=r["p_noise"], **{f"pd_{k}": v for k, v in r["pd"].items()},
			 **{f"thr_{k}": v for k, v in r["thr"].items()})
	print(f"Saved figures and results in {OUT}/ ({ts})")
	plt.show()


def main():
	device = adi.Pluto(uri=f"ip:{SDR1_IP}")
	willie = setup_willie(sdr=device, buffer_size=N, rx_gain=RX_GAIN)
	with SdrTx(SDR1_IP, FC, FS, float(GAINS[0]), sdr=device) as alice:  # TODO: pyadi vill ha float
		r = run(device, willie, alice)
	plot(r)


if __name__ == "__main__":
	try:
		main()
	except KeyboardInterrupt:
		print("\nStopped")
