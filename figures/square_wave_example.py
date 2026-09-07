import numpy as np
import matplotlib.pyplot as plt
from scipy.signal.windows import hamming
from scipy.signal import detrend
from scipy import signal

fps = 27
sampling_period = 30
min_rr = 4
max_rr = 30

bpm = 12          # Breaths per minute
f_sq = bpm/60.0     # Frequency of the square wave (Hz)
timestamps = np.linspace(0, sampling_period, fps*sampling_period, endpoint=False)
data = signal.square(2 * np.pi * f_sq * timestamps)*-1

N = int(fps*sampling_period)

#data = detrend(data)
t_new = np.linspace(0, sampling_period, N)
values = np.interp(t_new, timestamps, data)
dt = t_new[1] - t_new[0]

f_min, f_max = min_rr/60, max_rr/60

fourier_transform = np.fft.rfft(values*hamming(values.size, sym=False), n=25000)

amplitude_spectrum = np.abs(fourier_transform) * 2 / N

frequencies = np.fft.rfftfreq(25000, dt)

range_mask = (frequencies >= f_min) & (frequencies <= f_max)

masked_fft = amplitude_spectrum[range_mask]
masked_freqs = frequencies[range_mask]




# 4. Visualization
plt.figure(figsize=(10, 6))

plt.subplot(2, 1, 1)
plt.plot(timestamps, data)
plt.title(f"Simulated Respiratory Signal ({bpm} breaths/min, {f_sq} Hz)")
plt.xlabel("Time (s)")
plt.ylabel("Amplitude")

ax = plt.subplot(2, 1, 2)
plt.plot(frequencies, amplitude_spectrum)
plt.xlim(0, 5)  # Zoom in on first few harmonics
#plt.ylim(0, 1)
plt.title("Frequency Spectrum (FFT)")
plt.xlabel("Frequency (Hz)")
plt.ylabel("Magnitude")

import matplotlib.patches as patches
y = np.argmax(amplitude_spectrum)
y2 = np.max(amplitude_spectrum)
x = frequencies[y]

print(x, y2)

#rect = patches.Rectangle((x-0.01, y2-0.01), 0.02, 0.02, linewidth=2, edgecolor='r', facecolor='none')
#ax.add_patch(rect)

# xy = target point (arrow tip), xytext = where text is placed
ax.annotate(f'Largest peak at {x:.1f} Hz', 
            xy=(x, y2),          # The point to annotate
            xytext=(x+1, y2-0.1),    # The position of the text
            arrowprops=dict(facecolor='red', shrink=0.05))
plt.tight_layout()
plt.show()

