"""Codebook link helpers: TX sample builder and RX decoder.

Frame on air: [gap | keyed sync | keyed Gaussian codeword | gap]
The message is an INDEX into common.config.MESSAGES.

Alice and Bob must import this module so they use the same parameters.
"""
import numpy as np

from common.config import MESSAGES
from common.keyed import Codebook, gaussian_codeword

# ---------------- shared parameters (TX and RX must match) ----------------
KEY = bytes(range(32))        # DEV ONLY. Generate once with os.urandom(32) and copy to both sides.
N = 1000                      # samples per codeword
N_SYNC = 500                  # samples in the keyed sync sequence
PF = 1.0                      # baseband variance of the codeword symbols
SYNC_INDEX = 2**31            # reserved index, never collides with a message index
SLOT = 0                      # fixed for cyclic loopback ONLY (it repeats the slot, so not covert)

# ---------------- tuning ----------------
PAPR_BACKOFF = 4.5            # headroom between RMS and DAC full scale for Gaussian peaks
SYNC_QUALITY_MIN = 8.0        # peak/median ratio needed to accept a sync hit (tune it)

FRAME_LEN = N_SYNC + N


def make_codebook() -> Codebook:
    return Codebook(KEY, N, PF, len(MESSAGES))


def sync_sequence(slot: int = SLOT) -> np.ndarray:
    return gaussian_codeword(KEY, slot, SYNC_INDEX, N_SYNC, 1.0)


def codebook_to_samples(message: str, fs: int, symbol_rate: int, dac_scale: float,
                        gap_symbols: int, slot: int = SLOT) -> np.ndarray:
    """Full chain: index -> [sync | codeword] -> constant-RMS scaling -> zero gaps."""
    if fs % symbol_rate != 0:
        raise ValueError(f"fs={fs} must be an integer multiple of symbol_rate={symbol_rate}")
    sps = fs // symbol_rate

    m = MESSAGES.index(message)
    frame = np.concatenate([sync_sequence(slot), make_codebook().encode(slot, m)])

    # Constant RMS (not peak-normalized) so average power does not depend on the message.
    frame = frame / np.sqrt(np.mean(np.abs(frame) ** 2)) * (dac_scale / PAPR_BACKOFF)
    peak = np.max(np.abs(frame))
    if peak > dac_scale:                       # very rare for Gaussian samples
        frame = frame * (dac_scale / peak)

    gap = np.zeros(gap_symbols * sps, dtype=complex)
    return np.concatenate([gap, frame, gap])


def decode_noncoherent(cb: Codebook, slot: int, y: np.ndarray) -> int:
    """Pick the codeword with the largest |correlation| (robust to unknown channel phase)."""
    scores = [np.abs(np.vdot(cb.encode(slot, m), y)) for m in range(cb.K)]
    return int(np.argmax(scores))


def decode_buffer(y: np.ndarray, slot: int = SLOT):
    """Find the keyed sync in a raw RX buffer, then decode the codeword after it.

    Returns (message_or_None, quality). The buffer must hold at least one full frame;
    with a cyclic TX a buffer of 2 * len(tx_samples) always does.
    """
    y = np.asarray(y)
    if len(y) < FRAME_LEN:
        return None, 0.0

    # np.correlate conjugates its second argument for complex input
    corr = np.abs(np.correlate(y, sync_sequence(slot), mode="valid"))
    corr = corr[: len(y) - FRAME_LEN + 1]          # only starts that have a full frame after them
    i = int(np.argmax(corr))
    quality = float(corr[i] / (np.median(corr) + 1e-12))
    if quality < SYNC_QUALITY_MIN:
        return None, quality

    cw = y[i + N_SYNC: i + FRAME_LEN]
    m_hat = decode_noncoherent(make_codebook(), slot, cw)
    return MESSAGES[m_hat], quality