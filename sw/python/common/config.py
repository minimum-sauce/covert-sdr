from common.rrc import rrc_taps

## SDR IP addresses
SDR1_IP = "ip:192.168.1.10"
SDR2_IP = "ip:192.168.2.1"

## TX and RX common parameter
FC = int(868e6)# 868Mhz
FS = int(4.064e6)  
SYMBOL_RATE   = 8000      # symbols/s
SPS = FS // SYMBOL_RATE
RF_BANDWIDTH = 2_000_000

MODULATION    = "BPSK"       # "BPSK" or "QPSK"
ROLLOFF       = 0.35         # RRC roll-off
RRC_SPAN      = 10

PREAMBLE_THRESH = 0.7    
PREAMBLE_LEN  = 64           # symbols
PREAMBLE_SEED = 1234         # Seed 

# Counts how many bytes can be sent.
HEADER_BITS = 8
MAX_PAYLOAD_BYTES = 32
MAX_PACKET_S = (PREAMBLE_LEN + HEADER_BITS + 8 * MAX_PAYLOAD_BYTES) / SYMBOL_RATE
# Gold code generation
STAGES = 7

FEEDBACK_TAPS_1 = [7, 6] 
INITIAL_STATE_1 = [1, 1, 1, 1, 1, 1, 1]

FEEDBACK_TAPS_2 = [7, 3]
INITIAL_STATE_2 = [1, 0, 1, 0, 1, 0, 1]


# DSSS parameters
USE_DSSS = True
CODE_LEN = 2**STAGES - 1              
CHIP_RATE = SYMBOL_RATE * CODE_LEN         
SPC = FS // CHIP_RATE 

DETECT_THRESH = 2.0
OVERLAP_S = 1.2 * MAX_PACKET_S


MESSAGES = ["Hello", "Bye", "How are you?", "Fortnite Davis"]

