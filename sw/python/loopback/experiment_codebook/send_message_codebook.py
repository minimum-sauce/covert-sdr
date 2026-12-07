import adi
from common.config import SDR1_IP, FC, MESSAGES, SYMBOL_RATE
from alice.settings import FS, TX_GAIN, DAC_SCALE, GAP_SYMBOLS
from alice.sdr_tx import SdrTx
from bob.sdrRx import sdrRx
from common.codebook_link import codebook_to_samples, decode_buffer

MESSAGE = "Hello"


def main():
    if MESSAGE not in MESSAGES:
        raise ValueError(f"{MESSAGE!r} is not in common.config.MESSAGES")

    dev = adi.ad9361(uri=f"ip:{SDR1_IP}")
    dev.tx_enabled_channels = [0]
    dev.rx_enabled_channels = [0]
    dev.loopback = 0

    samples = codebook_to_samples(MESSAGE, FS, SYMBOL_RATE, DAC_SCALE, GAP_SYMBOLS)

    rx = sdrRx()
    rx.init(uri=f"ip:{SDR1_IP}", buffer_size=2 * len(samples))
    rx.setup()

    try:
        with SdrTx(SDR1_IP, FC, FS, TX_GAIN, sdr=dev) as tx:
            tx.send(samples, cyclic=True)
            print(
                f"Sending {MESSAGE!r} continuously | TX buffer {getattr(dev, '_tx_buffer_size', '?')} | "
                f"TX gain {dev.tx_hardwaregain_chan0} dB | "
                f"RX gain {rx.sdr.rx_hardwaregain_chan0} dB | "
                f"TX port {dev._get_iio_attr_str('voltage0', 'rf_port_select', True)} | "
                f"RX port {dev._get_iio_attr_str('voltage0', 'rf_port_select', False)}"
            )
            while True:
                text, quality = decode_buffer(rx.sdr.rx())
                if text is not None:
                    print(f"Received: {text!r} (sync quality {quality:.1f})", flush=True)
    finally:
        rx.close()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped")