import time, adi
from jammer_willie.willie_and_jammer import configure, willie_rx, buffer_stat_db

dev = adi.ad9361(uri="ip:ant.local")
configure(dev)
temp = dev._ctrl.find_channel("temp0")

t0 = time.time()
while time.time() - t0 < 600:
    dev.rx_destroy_buffer()                 # get fresh samples
    y = willie_rx(dev)
    y = y - y.mean()
    print(f"{time.time()-t0:6.1f} s  {buffer_stat_db(y):.2f} dB  "
          f"gain {dev.rx_hardwaregain_chan0}  temp {int(temp.attrs['input'].value)/1000:.1f} C")
    time.sleep(1)