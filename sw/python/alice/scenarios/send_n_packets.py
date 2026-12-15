from common.config import FS, FC, SDR1_IP
from alice.sdrTx import SdrTx
from alice.settings import TX_GAIN
from alice.framing import text_to_bits, build_packet
from alice.txChain import to_samples
from alice.runner import transmit
import time

MESSAGE = "Hello my name is Gustavo Fri"
N_PACKETS = 50
SPACING = 1

def build_message_samples(message=MESSAGE):
    bits = text_to_bits(message)
    return to_samples(build_packet(bits), FS)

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