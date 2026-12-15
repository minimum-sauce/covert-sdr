import hmac, hashlib
import numpy as np
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms

def _keystream(key: bytes, slot: int, label: bytes, nbytes: int) -> bytes:
    # unique subkey per (slot, label), then ChaCha20 as the CSPRNG
    sub = hmac.new(key, label + slot.to_bytes(8, "big"), hashlib.sha256).digest()
    enc = Cipher(algorithms.ChaCha20(sub, bytes(16)), mode=None).encryptor()
    return enc.update(bytes(nbytes))

# Option B: keyed scrambler (+-1 chips)
def scrambler(key, slot, n):
    raw = _keystream(key, slot, b"scr", (n + 7) // 8)
    bits = np.unpackbits(np.frombuffer(raw, np.uint8))[:n].astype(np.float32)
    return 1.0 - 2.0 * bits

# Option A: paper-style Gaussian codeword number m
def gaussian_codeword(key, slot, m, n, Pf):
    raw = _keystream(key, slot, b"cw" + m.to_bytes(4, "big"), 16 * n)
    u = (np.frombuffer(raw, np.uint64) >> 11) / 2.0**53
    r = np.sqrt(-Pf * np.log(np.maximum(u[:n], 1e-300)))  # E|f|^2 = Pf
    return r * np.exp(2j * np.pi * u[n:])

class Codebook:
    def __init__(self, key, n, Pf, K):
        self.key, self.n, self.Pf, self.K = key, n, Pf, K
    def encode(self, slot, m):
        return gaussian_codeword(self.key, slot, m, self.n, self.Pf)
    def decode(self, slot, y):
        scores = [np.real(np.vdot(self.encode(slot, m), y)) for m in range(self.K)]
        return int(np.argmax(scores))