import time
from alice.scenarios.send_n_packets import N_PACKETS, MESSAGE, build_message_samples
from bob.sdrRx import sdrRx
from common.codebook_link import decode_buffer

START_TIMEOUT = 80.0
IDLE_TIMEOUT = 10.0

def rx_test():
    buf_size = 4 * len(build_message_samples())   # must hold a full frame
    received = 0     # sync found and decoded
    correct = 0      # decoded message equals MESSAGE
    last = time.monotonic()
    started = False

    print("Started listening")
    with sdrRx() as bob:
        bob.sdr.rx_buffer_size = buf_size
        while received < N_PACKETS:
            limit = IDLE_TIMEOUT if started else START_TIMEOUT
            if time.monotonic() - last > limit:
                break

            text, quality = decode_buffer(bob.sdr.rx())
            if text is None:
                continue

            started = True
            last = time.monotonic()
            received += 1
            correct += (text == MESSAGE)
            print(f"Received {received}: {text!r} (sync quality {quality:.1f})")

    print(f"Received {received}/{N_PACKETS}")
    print(f"PER (missed): {1 - received / N_PACKETS:.4f}")
    if received:
        print(f"Correct messages: {correct}/{received}")
        print(f"Packet success rate: {correct / N_PACKETS:.4f}")

def main():
    rx_test()

if __name__ == "__main__":
    main()