from willie.willie_rx import setup_willie
from willie.willie_cyclo_rx import N, learn_mask, calibrate_features, detect

sdr = setup_willie(buffer_size=N, rx_gain=40)
input("Make sure Alice is silent, then press Enter")
mask = learn_mask(sdr)
thr = calibrate_features(sdr, mask)
print("Masked bins:", {k: int(m.sum()) for k, m in mask.items()})
print("Thresholds:", {k: round(float(v), 1) for k, v in thr.items()})

while True:
	flag, stats = detect(sdr.rx(), mask, thr)
	print(f"abs2 {stats['abs2']:7.1f}  x2 {stats['x2']:7.1f}", "FLAG" if flag else "")
