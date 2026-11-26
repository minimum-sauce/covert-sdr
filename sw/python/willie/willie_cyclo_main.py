from willie.willie_rx import setup_willie
from willie.willie_cyclo_rx import N, measure_cyclo, calibrate

ORDER = 2  # 2 for BPSK, 4 for QPSK

sdr = setup_willie(buffer_size=N, rx_gain=40)
input("Make sure Alice is silent, then press Enter")
thr = calibrate(sdr, order=ORDER)
print(f"Threshold: {thr:.1f}")

while True:
    stat = measure_cyclo(sdr.rx(), ORDER)
    print(f"{stat:8.1f}", "FLAG" if stat > thr else "")
