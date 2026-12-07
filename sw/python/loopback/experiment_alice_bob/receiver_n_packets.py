import time
import numpy as np
from alice.scenarios.send_n_packets import N_PACKETS, SPACING, MESSAGE
from alice.framing import text_to_bits
from bob.sdrRx import sdrRx

MARGIN = 5.0  # seconds of slack for startup / TX time


def count_bit_errors(rx_bits, tx_bits):
    """Bit errors between a received and expected bit sequence.
    Missing bits (rx shorter than tx) count as errors; extra bits are ignored."""
    rx = np.asarray(rx_bits, dtype=np.uint8)
    tx = np.asarray(tx_bits, dtype=np.uint8)
    n = min(len(rx), len(tx))
    errors = int(np.count_nonzero(rx[:n] != tx[:n]))
    errors += len(tx) - n
    return errors


def rx_test():
    tx_bits = np.asarray(text_to_bits(MESSAGE), dtype=np.uint8)
    received = 0
    exact = 0
    bit_errors = 0
    deadline = time.monotonic() + N_PACKETS * SPACING + MARGIN
    print("Started listening")

    with sdrRx() as bob:
        while time.monotonic() < deadline and received < N_PACKETS:
            bits = bob.listen()
            if bits is None:
                continue
            received += 1
            errs = count_bit_errors(bits, tx_bits)
            bit_errors += errs
            exact += (errs == 0)

    total_bits = received * len(tx_bits)
    print(f"PER: {1 - received / N_PACKETS:.3f}")
    
    if received:
        print(f"BER: {bit_errors / total_bits:.2e}")
        print(f"Error-free packets: {exact}/{received}")
    else:
        print("BER: n/a (no packets received)")

def main():
    rx_test()


if __name__ == "__main__":
    main()
