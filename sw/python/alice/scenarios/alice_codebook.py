import adi

from common.config import SDR1_IP, FC, MESSAGES, SYMBOL_RATE
from alice.settings import FS, TX_GAIN, DAC_SCALE, GAP_SYMBOLS
from alice.sdr_tx import SdrTx
from common.codebook_link import codebook_to_samples

MESSAGE = "Hello"


def main():
    if MESSAGE not in MESSAGES:
        raise ValueError(
            f"{MESSAGE!r} is not in common.config.MESSAGES"
        )

    dev = adi.ad9361(uri=f"ip:{SDR1_IP}")
    dev.tx_enabled_channels = [0]

    samples = codebook_to_samples(
        MESSAGE, FS, SYMBOL_RATE, DAC_SCALE, GAP_SYMBOLS
    )

    try:
        with SdrTx(SDR1_IP, FC, FS, TX_GAIN, sdr=dev) as tx:
            tx.send(samples, cyclic=True)

            print(f"Sending {MESSAGE!r} continuously")
            print(f"TX gain: {dev.tx_hardwaregain_chan0} dB")
            print(f"Frame length: {len(samples)} samples")

            while True:
                pass

    finally:
        dev.tx_destroy_buffer()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped")