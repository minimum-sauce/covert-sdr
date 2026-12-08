from common.config import FS, FC, MESSAGES, PREAMBLE_SEED
from common.codebook_link import PAPR_BACKOFF, gaussian_codeword
from alice.settings import DAC_SCALE
import numpy as np
import adi
import time
# Parameters
JAMMER_GAIN = -10
WILLIE_GAIN = 30
T_SLOTS = 256 # Agree beforehand on amount of timeslots between jammer and Alice.
N = 1000   # samples per codeword
SEED = PREAMBLE_SEED # SEED for the jammer
A0 = DAC_SCALE / PAPR_BACKOFF 
L_PERIOD = T_SLOTS * N
PFA_TARGET = 0.05


def willie_capture(dev, n_flush=2):
    for _ in range(n_flush):        # drop the first buffers (settling and stale data)
        dev.rx()
    y = np.asarray(dev.rx(), dtype=np.complex64)
    return y[:L_PERIOD]

def willie_energy(y):
    """Mean power per N-sample slot, in dB. Willie does not know the codebook."""
    slots = y[: (len(y) // N) * N].reshape(-1, N)
    p = np.mean(np.abs(slots) ** 2, axis=1)
    return 10 * np.log10(p + 1e-20)



def configure(dev):
    dev.tx_enabled_channels = [0]
    dev.sample_rate = int(FS)
    dev.tx_rf_bandwidth = int(FS)
    dev.tx_lo = int(FC)
    dev.gain_control_mode_chan0 = "manual"       # AGC would change the level between slots
    dev.tx_hardwaregain_chan0 = JAMMER_GAIN

    # Willie (RX2)
    dev.rx_enabled_channels = [0]
    dev.rx_rf_bandwidth = int(FS)
    dev.rx_lo = int(FC)
    setattr(dev, f"gain_control_mode_chan{0}", "manual")  # AGC would hide the energy changes
    setattr(dev, f"rx_hardwaregain_chan{0}", WILLIE_GAIN)
    dev.rx_buffer_size = L_PERIOD

def build_jammer(rng):
    """
    Generate independent Gaussian noise.

    Power is randomized every N samples.
    No Alice information, codebook or synchronization is used.
    """
    n_blocks = int(np.ceil(L_PERIOD / N))
    # Independent random power for every jammer block
    pj = rng.uniform(0.0, 1.0, n_blocks)
    # Complex Gaussian noise
    g = (
        rng.standard_normal((n_blocks, N))
        + 1j * rng.standard_normal((n_blocks, N))
    ) / np.sqrt(2)
    jam = A0 * np.sqrt(pj)[:, None] * g
    # Same nominal cyclic period as Alice, without a marker
    return jam.ravel()[:L_PERIOD].astype(np.complex64)


def main():
    rng = np.random.default_rng(SEED)
    dev = adi.ad9361(uri="ip:ant.local")
    configure(dev)
    jammer_buf = build_jammer(rng)

    try:
        dev.tx_destroy_buffer()
        dev.tx_cyclic_buffer = True
        dev.tx(jammer_buf)
        time.sleep(0.5)                       # let the jammer settle

        y = willie_capture(dev)
        e = willie_energy(y)
        thr = np.percentile(e, 100 * (1 - PFA_TARGET))   # jammer-only threshold, 5% false alarm
        print(f"Willie: {len(e)} slots, mean {e.mean():.1f} dB, std {e.std():.1f} dB")
        print(f"Threshold at PFA={PFA_TARGET:.0%}: {thr:.1f} dB")
        print(f"Peak |IQ| = {np.max(np.abs(y)):.0f} (ADC clips at ~2048)")

        np.save("willie_jammer_only.npy", y)    # optional, for plotting

        print("Jammer transmitting continuously. Ctrl+C to stop.")
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\nStopping jammer.")
    finally:
        dev.tx_destroy_buffer()


if __name__ == "__main__":
    main()

