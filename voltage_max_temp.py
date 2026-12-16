import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from sklearn.metrics import r2_score

# 1. Define data points (X = Voltage/Speed, Y = Avg Max Temp)
x = np.array([3.75, 4, 5, 6, 7, 8, 9, 10, 11, 12, 12.6])
y = np.array([4.0, 3.79, 3.9, 3.5, 3.2, 2.97, 2.56, 2.52, 2.5, 2.49, 2.42])

# 2. Define the Exponential Decay Function
def exp_func(x, a, b, c):
    return a * np.exp(-b * x) + c

# Fit the curve to the data (p0 provides initial guesses for a, b, c)
popt, _ = curve_fit(exp_func, x, y, p0=[2, 0.1, 2])
y_pred = exp_func(x, *popt)

# Calculate R-squared
r2 = r2_score(y, y_pred)
print(f"Exponential R-squared: {r2:.4f}")

# 3. Create a smooth line for the plot
x_plot = np.linspace(min(x), max(x), 100)
y_plot = exp_func(x_plot, *popt)

# 4. Generate the Plot
plt.figure(figsize=(9, 5))

# Plot the actual data points
plt.scatter(x, y, color='black', label='Observed Data (Avg Peak Temp)', zorder=5)

# Plot the exponential regression curve
equation_label = f'Exponential Fit: $y={popt[0]:.2f}e^{{{-popt[1]:.2f}x}} + {popt[2]:.2f}$\n($R^2={r2:.3f}$)'
plt.plot(x_plot, y_plot, color='teal', linewidth=2.5, label=equation_label)

# Add labels and formatting
plt.title("Gale Strength Simulation: Fan Voltage vs. Peak Medium Temperature", fontsize=13, fontweight='bold')
plt.xlabel("Simulated Exhale Force (Fan Voltage)", fontsize=11)
plt.ylabel("Average Peak Temperature (°C)", fontsize=11)
plt.legend(loc='upper right', fontsize=10)
plt.grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()

# Save and show
plt.savefig('gale_strength_exponential_regression.png', dpi=300)
plt.show()