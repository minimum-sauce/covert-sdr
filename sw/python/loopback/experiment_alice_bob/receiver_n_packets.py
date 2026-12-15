import time
import numpy as np
from alice.scenarios.send_n_packets import N_PACKETS, MESSAGE
from alice.framing import text_to_bits
from bob.sdrRx import sdrRx
from bob.helper import bits_to_text

START_TIMEOUT = 80.0  
IDLE_TIMEOUT = 10.0   


def count_bit_errors(rx_bits, tx_bits):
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

    last = time.monotonic()
    started = False

    
    print("Started listening")
    with sdrRx() as bob:
        while received < N_PACKETS:
            limit = IDLE_TIMEOUT if started else START_TIMEOUT
            if time.monotonic() - last > limit:
                break
            
            bits = bob.listen(timeout=10.0)
            if bits is None:
                continue
            
            started = True
            last = time.monotonic()
            received += 1
            print(f"Received {received}")
            errs = count_bit_errors(bits, tx_bits)
            bit_errors += errs
            exact += (errs == 0)

    total_bits = received * len(tx_bits)
    print(f"Received {received}/{N_PACKETS}")
    print(f"PER: {1 - received / N_PACKETS:.4f}")

    if received:
        print(f"BER: {bit_errors / total_bits:.4f}")
        print(f"Error-free packets: {exact}/{received}")
    else:
        print("BER: n/a (no packets received)")


def main():
    rx_test()


if __name__ == "__main__":
    main()