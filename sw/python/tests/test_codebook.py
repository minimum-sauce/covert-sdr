import numpy as np
import pytest
from common.keyed import _keystream, scrambler, gaussian_codeword, Codebook

KEY = bytes(range(32))
OTHER_KEY = bytes(range(1, 33))
N, PF, K = 1000, 1.0, 16
MESSAGES = ["Hi", "Hello", "How are you?", "Yes", "No", "Help", "OK", "Bye"]


def cn(rng, shape, power):
    """Complex Gaussian noise with the given variance."""
    return np.sqrt(power / 2) * (rng.standard_normal(shape) + 1j * rng.standard_normal(shape))


# ---------- keystream ----------
def test_keystream_deterministic_and_length():
    a = _keystream(KEY, 3, b"x", 100)
    assert a == _keystream(KEY, 3, b"x", 100)
    assert len(a) == 100

def test_keystream_changes_with_key_slot_label():
    base = _keystream(KEY, 3, b"x", 64)
    assert base != _keystream(OTHER_KEY, 3, b"x", 64)
    assert base != _keystream(KEY, 4, b"x", 64)
    assert base != _keystream(KEY, 3, b"y", 64)


# ---------- scrambler ----------
def test_scrambler_values_and_length():
    s = scrambler(KEY, 0, 1001)          # not a multiple of 8
    assert len(s) == 1001
    assert set(np.unique(s)) <= {-1.0, 1.0}

def test_scrambler_deterministic_and_slot_dependent():
    assert np.array_equal(scrambler(KEY, 0, 512), scrambler(KEY, 0, 512))
    assert not np.array_equal(scrambler(KEY, 0, 512), scrambler(KEY, 1, 512))

def test_scrambler_balanced():
    s = scrambler(KEY, 0, 20000)
    assert abs(s.mean()) < 0.03

def test_scrambler_roundtrip():
    bits = np.random.default_rng(0).choice([-1.0, 1.0], 256)
    s = scrambler(KEY, 7, 256)
    assert np.array_equal(bits * s * s, bits)


# ---------- gaussian codeword ----------
def test_codeword_shape_dtype_deterministic():
    f = gaussian_codeword(KEY, 0, 5, N, PF)
    assert f.shape == (N,) and np.iscomplexobj(f)
    assert np.array_equal(f, gaussian_codeword(KEY, 0, 5, N, PF))

def test_codeword_differs_by_message_slot_key():
    f = gaussian_codeword(KEY, 0, 5, N, PF)
    assert not np.allclose(f, gaussian_codeword(KEY, 0, 6, N, PF))
    assert not np.allclose(f, gaussian_codeword(KEY, 1, 5, N, PF))
    assert not np.allclose(f, gaussian_codeword(OTHER_KEY, 0, 5, N, PF))

def test_codewords_nearly_orthogonal():
    a = gaussian_codeword(KEY, 0, 1, 5000, PF)
    b = gaussian_codeword(KEY, 0, 2, 5000, PF)
    corr = abs(np.vdot(a, b)) / (np.linalg.norm(a) * np.linalg.norm(b))
    assert corr < 0.05

@pytest.mark.parametrize("pf", [0.5, 1.0, 4.0])
def test_codeword_power_and_gaussian_stats(pf):
    f = gaussian_codeword(KEY, 0, 0, 50000, pf)
    assert np.mean(np.abs(f) ** 2) == pytest.approx(pf, rel=0.05)   # E|f|^2 = Pf
    assert abs(np.mean(f)) < 0.05 * np.sqrt(pf)                      # zero mean
    # circular: real and imag have equal variance
    assert np.var(f.real) == pytest.approx(np.var(f.imag), rel=0.05)
    # Gaussianity: E|f|^4 = 2 (E|f|^2)^2 for complex Gaussian
    p = np.abs(f) ** 2
    assert np.mean(p ** 2) / np.mean(p) ** 2 == pytest.approx(2.0, rel=0.1)

def test_codeword_has_no_nan_or_inf():
    f = gaussian_codeword(KEY, 0, 0, 100000, PF)
    assert np.all(np.isfinite(f))


# ---------- codebook ----------
def test_decode_noiseless_all_messages():
    cb = Codebook(KEY, N, PF, K)
    for m in range(K):
        assert cb.decode(0, cb.encode(0, m)) == m

def test_decode_with_noise_and_random_jammer():
    rng = np.random.default_rng(1)
    cb = Codebook(KEY, N, PF, K)
    errors = 0
    trials = 100
    for t in range(trials):
        m = int(rng.integers(K))
        pj = rng.uniform(0, 2.0)                       # jammer power per slot
        y = cb.encode(t, m) + cn(rng, N, pj) + cn(rng, N, 1.0)
        errors += cb.decode(t, y) != m
    assert errors <= 2

def test_decode_fails_with_wrong_key_or_slot():
    rng = np.random.default_rng(2)
    bob_wrong_key = Codebook(OTHER_KEY, N, PF, K)
    alice = Codebook(KEY, N, PF, K)
    trials = 200
    hits_key = hits_slot = 0
    for t in range(trials):
        m = int(rng.integers(K))
        y = alice.encode(t, m) + cn(rng, N, 1.0)
        hits_key += bob_wrong_key.decode(t, y) == m
        hits_slot += alice.decode(t + 1, y) == m
    # chance level is 1/K = 6%; allow generous margin
    assert hits_key / trials < 0.2
    assert hits_slot / trials < 0.2

def test_message_list_roundtrip():
    cb = Codebook(KEY, N, PF, len(MESSAGES))
    rng = np.random.default_rng(3)
    for slot, text in enumerate(MESSAGES):
        y = cb.encode(slot, MESSAGES.index(text)) + cn(rng, N, 1.0)
        assert MESSAGES[cb.decode(slot, y)] == text

def test_decode_output_range():
    cb = Codebook(KEY, N, PF, K)
    y = cn(np.random.default_rng(4), N, 1.0)           # pure noise
    assert 0 <= cb.decode(0, y) < K