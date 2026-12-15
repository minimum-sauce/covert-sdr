import numpy as np
import adi
import time

from common.config import *
from common.rrc import rrc_taps
from common.modulation import modulate
from common.dsp import preamble_bits
from bob.rxChain import process
from bob.helper import read_samples


class sdrRx:
    def __init__(self, uri=SDR1_IP, buffer_size=2**19):
        self.uri = uri
        self.buffer_size = buffer_size
        self.sps = SPS
        self.spc = SPC
        self.taps = rrc_taps(ROLLOFF, RRC_SPAN, self.spc if USE_DSSS else self.sps)
        self.preamble = modulate(preamble_bits(), MODULATION)
        self.overlap = int(OVERLAP_S * FS)
        self._tail = np.zeros(0, dtype=complex)
        self.sdr = None


    def setup(self):
<<<<<<< HEAD
        self.sdr = adi.Pluto(uri=self.uri)  # TODO: Pluto, kortet har bara en kanal
=======
        self.sdr = adi.Pluto(uri=self.uri)
>>>>>>> main
        self.sdr.sample_rate = FS
        self.sdr.rx_lo = FC
        self.sdr.rx_rf_bandwidth = RF_BANDWIDTH
        self.sdr.rx_enabled_channels = [0]
        self.sdr.rx_buffer_size = self.buffer_size
        self.sdr.rx_cyclic_buffer = False
        self.sdr.gain_control_mode_chan0 = "manual"
        self.sdr.rx_hardwaregain_chan0 = 50
        return self
    
    
    def close(self):
        if self.sdr is not None:
            self.sdr.rx_destroy_buffer()
            self.sdr = None


    def __enter__(self):
        return self.setup()


    def __exit__(self, *exc):
        self.close()


    def listen(self, timeout=None):
        deadline = None if timeout is None else time.monotonic() + timeout
        
        while True:
            new = read_samples(self.sdr)
            window = np.concatenate([self._tail, new])
            self._tail = new[-self.overlap:]
            bits = process(self, window)

            if bits is not None:
                return bits
            
            if deadline is not None and time.monotonic() >= deadline:
                return None
            