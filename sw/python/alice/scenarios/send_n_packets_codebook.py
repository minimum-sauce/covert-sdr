from common.config import FS, FC, SDR1_IP, SYMBOL_RATE, MESSAGES
from alice.sdrTx import SdrTx
from alice.settings import TX_GAIN, DAC_SCALE, GAP_SYMBOLS
from common.codebook_link import codebook_to_samples
import time

MESSAGE = "Hello"            # must be in common.config.MESSAGES
N_PACKETS = 50
SPACING = 1

def build_message_samples(message=MESSAGE):
    if message not in MESSAGES:
        raise ValueError(f"{message!r} is not in common.config.MESSAGES")
    return codebook_to_samples(message, FS, SYMBOL_RATE, DAC_SCALE, GAP_SYMBOLS)

def main():
    print("Started transmitting")
    samples = build_message_samples()
    with SdrTx(SDR1_IP, FC, FS, TX_GAIN) as tx:
        for n in range(N_PACKETS):
            print(f"Transmitting packet {n + 1}!")
            tx.send(samples, cyclic=False)
            time.sleep(SPACING)
    print("Finished transmitting!")

if __name__ == "__main__":
    main()