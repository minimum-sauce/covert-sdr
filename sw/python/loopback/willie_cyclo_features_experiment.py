import os
import sys
import glob
import time
from collections import deque
import adi
import numpy as np
from alice.tx_chain import to_samples
from alice.sdr_tx import SdrTx
from common.config import FS, FC, SDR1_IP
from willie.willie_rx import setup_willie
from willie.willie_cyclo_rx import N, KINDS, learn_mask, statistic

GAP_MIN, GAP_MAX = 3.0, 10.0    # TODO: slumpmässig tystnad mellan Alices meddelanden (s), Willie vet inte när
MSG_MIN, MSG_MAX = 0.05, 2.0    # TODO: slumpmässig längd på meddelandet (s), långsam covert data kan vara lång
F0 = 20_000        # TODO: frekvensfel, en separat Alice-SDR har alltid lite fel (här på låtsas)
RX_GAIN = 60       # TODO: högre så att bruset ligger över ADC-steget (som i pysdr-experimentet)
ALICE_TX_GAIN = -60.0   # TODO: Alice svagare, annars klipper RX med högre gain
PRE_BUFFERS = 4    # buffers kept before a flag (noise floor in the plot)
POST_BUFFERS = 4   # quiet buffers after the burst before saving
N_WIN = 16_384     # TODO: fönster, mittpunkt mellan korta paket och långa sändningar
HOP = N_WIN // 2   # TODO: 50 % överlapp så att ett paket inte delas mellan fönster
N_WINDOWS = (N - N_WIN) // HOP + 1   # TODO: fönster per buffer
PFA = 0.001        # TODO: falsklarm per buffer, ca 5 buffertar/s ger ett falsklarm var 3:e minut


class Windows:
	# TODO: ger ett fönster i taget, så att learn_mask kan användas som förut
	def __init__(self, sdr):
		self.sdr = sdr
		self.x = np.array([])
		self.i = 0

	def rx(self):
		if self.i + N_WIN > len(self.x):
			self.x = self.sdr.rx()
			self.i = 0
		w = self.x[self.i:self.i + N_WIN]
		self.i += HOP
		return w


def buffer_stats(x, mask):
	# TODO: största linjen i något fönster i bufferten, för varje feature
	return {k: max(statistic(x[i:i + N_WIN], k, mask) for i in range(0, len(x) - N_WIN + 1, HOP)) for k in KINDS}


def calibrate_buffers(sdr, mask, n=200, p0=0.1):
	# TODO: trösklar på hela buffertar. Liten PFA kräver väldigt många brusmätningar, så ta
	# kvantilen vid p0 och förläng svansen. Största av många exponentialfördelade bins (delat
	# med medianen) har en svans som avtar som exp(-ln2 * t), dvs +ln(10)/ln(2) per tiopotens.
	stats = [buffer_stats(sdr.rx(), mask) for _ in range(n)]
	pfa = PFA / len(KINDS)
	return {k: np.quantile([s[k] for s in stats], 1 - p0) + np.log(p0 / pfa) / np.log(2) for k in KINDS}


def check(x, mask, thr):
	# TODO: larm om någon feature är över sin tröskel, värdet är hur nära tröskeln (1 = på tröskeln)
	s = buffer_stats(x, mask)
	return any(s[k] > thr[k] for k in KINDS), {k: s[k] / thr[k] for k in KINDS}


def alice_message(n_bits=6000):
	# TODO: slumpmässig BPSK med frekvensfel, upprepas cykliskt så länge meddelandet pågår
	x = to_samples(np.random.randint(0, 2, n_bits), FS)
	period = FS // F0
	x = np.concatenate([x, np.zeros(-len(x) % period)])
	return x * np.exp(2j * np.pi * F0 / FS * np.arange(len(x)))


os.makedirs("willie_captures", exist_ok=True)
for old in glob.glob("willie_captures/detect_cyclo2_*.npz"):   # TODO: ta bort förra körningens fångster
	os.remove(old)
device = adi.Pluto(uri=f"ip:{SDR1_IP}")
willie = setup_willie(sdr=device, buffer_size=N, rx_gain=RX_GAIN)

with SdrTx(SDR1_IP, FC, FS, ALICE_TX_GAIN, sdr=device) as alice:
	# TODO: testbänk, inte något Willie vet om. Alice och Willie delar SDR, så TX står alltid på
	# och skickar nollor när Alice är tyst. Då påverkar Alice inte Willies mottagare mer än en
	# separat SDR skulle göra.
	msg = alice_message()
	silence = np.zeros(len(msg), dtype=complex)
	alice.send(silence, cyclic=True)
	for _ in range(5):
		willie.rx()                    # TODO: släng gamla buffrar

	# TODO: Willie kalibrerar på det han hör när han startar, antagandet är att kanalen är tom då
	mask = learn_mask(Windows(willie))
	thr = calibrate_buffers(willie, mask)
	print(f"{N_WINDOWS} windows of {N_WIN} samples per buffer")
	print("Masked bins:", {k: int(m.sum()) for k, m in mask.items()})
	print("Thresholds:", {k: round(float(v), 1) for k, v in thr.items()})

	sending = False
	next_change = time.time() + np.random.uniform(GAP_MIN, GAP_MAX)
	ring = deque(maxlen=PRE_BUFFERS)
	recording, quiet, rec = False, 0, []

	try:
		while True:
			if time.time() > next_change:   # TODO: Alice börjar eller slutar, på slumpmässiga tider
				sending = not sending
				alice.send(msg if sending else silence, cyclic=True)
				length = np.random.uniform(MSG_MIN, MSG_MAX) if sending else np.random.uniform(GAP_MIN, GAP_MAX)
				next_change = time.time() + length
				print(f"Alice {'starts' if sending else 'stops'} ({length:.2f} s)")

			x = willie.rx()
			hit, stats = check(x, mask, thr)

			if not recording:
				ring.append(x)
				if hit:
					print(f"Willie: FLAG  abs2 {stats['abs2']:.2f}  x2 {stats['x2']:.2f}  (x threshold)")
					recording, quiet, rec = True, 0, list(ring)
			else:
				rec.append(x)
				quiet = 0 if hit else quiet + 1
				if quiet >= POST_BUFFERS:  # TODO: burst slut, spara
					path = f"willie_captures/detect_cyclo2_{int(time.time() * 1000)}.npz"
					np.savez(path, samples=np.concatenate(rec), sample_rate=FS,
							 fc=FC, rx_gain=RX_GAIN,
							 thr_abs2=thr["abs2"], thr_x2=thr["x2"])
					print(f"Willie: saved {len(rec)} buffers to {path}")
					recording = False
					ring.clear()
	except KeyboardInterrupt:
		print("Stopped")

# TODO: stäng RX själv och avsluta direkt, annars kraschar libiio när Python städar (segfault)
device.rx_destroy_buffer()
sys.stdout.flush()
os._exit(0)
