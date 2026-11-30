import os
import time
from collections import deque
import adi
import numpy as np
from alice.tx_chain import to_samples
from alice.framing import text_to_bits, build_packet
from alice.sdr_tx import SdrTx
from alice.settings import TX_GAIN
from common.config import FS, FC, SDR1_IP
from willie.willie_rx import setup_willie
from willie.willie_cyclo_rx import N, learn_mask, calibrate_features, detect

INTERVAL = 5.0     # seconds between Alice's messages
RX_GAIN = 40
PRE_BUFFERS = 4    # buffers kept before a flag (noise floor in the plot)
POST_BUFFERS = 4   # quiet buffers after the burst before saving

os.makedirs("willie_captures", exist_ok=True)
device = adi.Pluto(uri=f"ip:{SDR1_IP}")
willie = setup_willie(sdr=device, buffer_size=N, rx_gain=RX_GAIN)

with SdrTx(SDR1_IP, FC, FS, TX_GAIN, sdr=device) as alice:
	# TODO: mask och trösklar innan Alice skickar något
	mask = learn_mask(willie)
	thr = calibrate_features(willie, mask)
	print("Masked bins:", {k: int(m.sum()) for k, m in mask.items()})
	print("Thresholds:", {k: round(float(v), 1) for k, v in thr.items()})

	samples = to_samples(build_packet(text_to_bits("Hello, Bob!")), FS)
	last_send = 0
	ring = deque(maxlen=PRE_BUFFERS)
	recording, quiet, rec = False, 0, []

	try:
		while True:
			if time.time() - last_send > INTERVAL:
				alice.send(samples)
				last_send = time.time()
				print("Alice sent")

			x = willie.rx()
			hit, stats = detect(x, mask, thr)

			if not recording:
				ring.append(x)
				if hit:
					print(f"Willie: FLAG  abs2 {stats['abs2']:.1f}  x2 {stats['x2']:.1f}")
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
