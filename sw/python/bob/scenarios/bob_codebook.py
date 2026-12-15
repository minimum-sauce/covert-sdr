import numpy as np

from bob.sdrRx import sdrRx
from common.codebook_link import decode_buffer, FRAME_LEN

RX_BUFFER_SIZE = 65536


def main():
    rx = sdrRx()
    rx.init(
        uri="ip:ant.local",
        buffer_size=RX_BUFFER_SIZE
    )
    rx.setup()

    overlap = np.empty(0, dtype=np.complex64)

    print("Bob listening...")

    try:
        while True:
            samples = rx.sdr.rx()

            if isinstance(samples, (list, tuple)):
                samples = samples[0]

            samples = np.asarray(samples, dtype=np.complex64).ravel()

            # Preserve samples from the previous buffer.
            window = np.concatenate((overlap, samples))
            overlap = window[-(FRAME_LEN - 1):].copy()

            result = decode_buffer(window)

            if result is not None:
                text, quality = result

                if text is not None:
                    print(
                        f"Received: {text!r} "
                        f"(sync quality {quality:.1f})",
                        flush=True
                    )

    except KeyboardInterrupt:
        print("\nStopped")

    finally:
        rx.close()


if __name__ == "__main__":
    main()