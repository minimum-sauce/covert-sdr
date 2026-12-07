import numpy as np

N = 100_000  # samples per measurement


def measure_cyclo(x, order=2):
    # Cyclostationary feature: how much one frequency stands out in x^order.
    # Noise gives a flat spectrum (small value), BPSK (order 2) or QPSK (order 4)
    # gives a sharp line (large value). Needs no knowledge of Alice's signal.
    x = np.asarray(x) - np.mean(x)                   # remove the DC offset from the SDR
    spectrum = np.abs(np.fft.fft(x ** order)) ** 2   # power spectrum of x^order, BPSK data disappears when squared
    return np.max(spectrum) / np.median(spectrum)    # strongest line compared to the typical level


def calibrate(sdr, n=200, pfa=0.01, order=2):
    # Find the threshold from real noise. Alice must be silent while this runs.
    stats = [measure_cyclo(sdr.rx(), order) for _ in range(n)]  # n measurements of noise only
    return np.quantile(stats, 1 - pfa)                          # noise exceeds this only pfa of the time (1 %)


DC_GUARD = 1000            # TODO: maska alltid ±1 kHz runt 0 Hz (SDR:ens DC/LO-läckage)
FS = 1_000_000            # TODO: samma som config.FS
KINDS = ["abs2", "x2"]     # TODO: |x|^2 ger symboltakt, x^2 ger 2*f0 (BPSK)


def feature(x, kind):
	# TODO: spektrum av |x|^2 eller x^2, delat med medianen
	x = np.asarray(x) - np.mean(x)          # TODO: ta bort DC från SDR:en
	if kind == "abs2":
		v = np.abs(x) ** 2
		v = v - np.mean(v)                  # TODO: ta bort medeleffekten
	else:
		v = x ** 2
	S = np.abs(np.fft.fft(v)) ** 2
	return S / np.median(S)


def learn_mask(sdr, n=20, level=20):
	# TODO: hitta bins där mottagaren själv ger linjer (Alice tyst)
	mask = {}
	for kind in KINDS:
		hits = sum(feature(sdr.rx(), kind) > level for _ in range(n))
		bad = hits > n / 4                   # TODO: linjen syns i minst en fjärdedel av mätningarna
		mask[kind] = bad | np.roll(bad, 1) | np.roll(bad, -1)   # TODO: ta med grannbins
		k = int(np.ceil(DC_GUARD / FS * len(bad)))           # TODO: antal bins i DC-skyddet
		mask[kind][:k + 1] = True                            # TODO: läckaget runt 0 Hz är bredare än en bin
		mask[kind][-k:] = True
	return mask


def statistic(x, kind, mask):
	# TODO: största linjen som inte är maskad
	S = feature(x, kind)
	S[mask[kind]] = 0
	return np.max(S)


def calibrate_features(sdr, mask, n=200, pfa=0.01):
	# TODO: trösklar från bara brus, pfa delas på de två features
	stats = {kind: [] for kind in KINDS}
	for _ in range(n):
		x = sdr.rx()
		for kind in KINDS:
			stats[kind].append(statistic(x, kind, mask))
	return {kind: np.quantile(stats[kind], 1 - pfa / len(KINDS)) for kind in KINDS}


def detect(x, mask, thr):
	# TODO: larm om någon feature är över sin tröskel
	stats = {kind: statistic(x, kind, mask) for kind in KINDS}
	return any(stats[k] > thr[k] for k in KINDS), stats
