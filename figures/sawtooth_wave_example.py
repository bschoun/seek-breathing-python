import numpy as np
import matplotlib.pyplot as plt
from scipy import signal

# Time vector
t = np.linspace(0, 30, 1000, endpoint=False)

# Generate waves
#triangle = signal.sawtooth(2 * np.pi * 5 * t, 0.5)
sine = 0.75*np.sin(0.25 * np.pi * t) + 0.25# 1.0 amplitude

start_times = []
starts = []
end_times = []
ends = []

exhale_times = []
exhale_points = []

exhaling = False

tmp_times = []
tmp_points = []

for i, s in enumerate(sine):
    if i > 0:
        if sine[i-1] < 0.5 and sine[i] >= 0.5 and sine[i-1] < sine[i]:
            exhaling = True
            start_times.append(t[i])
            starts.append(s)
        if sine[i-1] > -0.25 and sine[i] <= -0.25 and sine[i-1] > sine[i]:
            exhaling = False
            exhale_times.append(tmp_times.copy())
            tmp_times.clear()
            exhale_points.append(tmp_points.copy())
            tmp_points.clear()
            end_times.append(t[i])
            ends.append(s)
        if exhaling:
            tmp_times.append(t[i])
            tmp_points.append(s)

# Combine waves
combined = sine#triangle + sine



# Plotting

fig, ax = plt.subplots(layout='constrained', figsize=(10, 5))

ax.axhline(y=0.5, color='blue', linestyle='--', label='start threshold')
ax.axhline(y=0, color='black')
ax.axhline(y=-0.25, color='green', linestyle='--', label='end threshold')

ax.plot(t, combined, label="diff midrange")

for i in range(len(exhale_points)):
    if i == 0:
        ax.plot(exhale_times[i], exhale_points[i], '-', label="exhale", linewidth=4.0, color='tab:blue')
    else:
        ax.plot(exhale_times[i], exhale_points[i], '-', linewidth=4.0, color='tab:blue')
#ax.plot(exhale_times, exhale_points, '-', label="exhale", linewidth=4.0, color='tab:blue')
ax.plot(start_times, starts, 'o', label="starts")
ax.plot(end_times, ends, 'o', label="ends", color="tab:red")

ax.set_title("Simulated Exhale Detection")
plt.grid(True)
ax.set_xlabel('Time [s]')
ax.set_ylabel('Temperature [°C]')
ax.set_ylim(-0.75, 1.25)
ax.legend(loc='upper center', ncols=6)
fig.tight_layout()
plt.show()


'''import numpy as np
import matplotlib.pyplot as plt
from scipy import signal

# Parameters
frequency = 5      # 5 Hz
duration = 1       # 1 second
sampling_rate = 1000 

# Time array
t = np.linspace(0, duration, sampling_rate)

# Generate triangle wave (width=0.5 makes it a triangle)
triangle_wave = signal.sawtooth(2 * np.pi * frequency * t, width=0.1)

# Plotting
plt.figure(figsize=(10, 4))
plt.plot(t, triangle_wave)
plt.title('Triangle Wave (5 Hz)')
plt.xlabel('Time [s]')
plt.ylabel('Amplitude')
plt.grid(True)
plt.show()'''