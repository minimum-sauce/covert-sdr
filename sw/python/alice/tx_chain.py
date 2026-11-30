import numpy as np
from common.config import SYMBOL_RATE, MODULATION, ROLLOFF, RRC_SPAN, USE_DSSS, SPS, SPC
from common.modulation import modulate
from common.rrc import rrc_taps, pulse_shape
from common.dsss import spread_symbols, SPREAD_CODE      # or spread_symbols, if you renamed it
from alice.settings import DAC_SCALE, GAP_SYMBOLS

def to_samples(packet_bits: np.ndarray, fs: int, gap_symbols: int = GAP_SYMBOLS) -> np.ndarray:
    if fs % SYMBOL_RATE != 0:
        raise ValueError(f"fs={fs} must be an integer multiple of SYMBOL_RATE={SYMBOL_RATE}")
    
    sps = SPC if USE_DSSS else SPS
    symbols = modulate(packet_bits, MODULATION)
    taps = rrc_taps(beta=ROLLOFF, span=RRC_SPAN, sps=sps)

    if USE_DSSS:
        shaped = pulse_shape(spread_symbols(symbols), taps, sps)
    else:
        shaped = pulse_shape(symbols, taps, sps)

    gap = np.zeros(gap_symbols * SPS, dtype=complex)  
    samples = np.concatenate([gap, shaped, gap])

    return samples / np.max(np.abs(samples)) * DAC_SCALE