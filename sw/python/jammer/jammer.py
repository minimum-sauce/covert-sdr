from common.config import FS, FC, MESSAGES, PREAMBLE_SEED
from common.codebook_link import PAPR_BACKOFF, gaussian_codeword
from alice.settings import DAC_SCALE
import numpy as np
import adi
import time
# Parameters
JAMMER_GAIN = -10
T_SLOTS = 256 # Agree beforehand on amount of timeslots between jammer and Alice.
N = 1000   # samples per codeword
SEED = PREAMBLE_SEED # SEED for the jammer
A0 = DAC_SCALE / PAPR_BACKOFF 
L_PERIOD = T_SLOTS * N
counter = 0


def configure(dev):
    dev.tx_enabled_channels = [0]
    dev.sample_rate = int(FS)
    dev.tx_rf_bandwidth = int(FS)
    dev.tx_lo = int(FC)
    dev.gain_control_mode_chan0 = "manual"       # AGC would change the level between slots
    dev.tx_hardwaregain_chan0 = JAMMER_GAIN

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

        print("Jammer transmitting continuously.")
        print("Press Ctrl+C to stop.")

        while True:
            time.sleep(1)

    except KeyboardInterrupt:
        print("\nStopping jammer.")

    finally:
        dev.tx_destroy_buffer()


if __name__ == "__main__":
    main()

