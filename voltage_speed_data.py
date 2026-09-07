import matplotlib.pyplot as plt
import numpy as np

# 1. Define data points (X and Y coordinates)
# Old anemometer
#x = np.array([3.75, 4.5, 5, 6, 7, 8, 9, 10, 11, 12, 12.6])
#y = np.array([1.2, 1.65, 1.9, 2.25, 2.5, 2.7, 3.05, 3.3, 3.5, 3.8, 4.0])
# New anemometer
x = np.array([3.75, 3.75, 3.75,
              4,4,4,
              5,5,5,
              6,6,6,
              7,7,7,
              8,8,8,
              9,9,9,
              10,10,10,
              11,11,11,
              12,12,12,
              12.6,12.6,12.6])

y = np.array([4.8, 4.42, 4.81,
              5.1,5.2,5.05,
              6.45,6.48,6.9,
              8.3,8.3, 8.1,
              9.55,9.3,9.68,
              10.3, 10.6, 10.6,
              11.5, 11.9, 11.35,
              14.15, 14.3, 14.3,
              15.6, 15.2, 15.3,
              16.6, 17.7, 16.2,
              18.8, 18.5, 18.1])

# Perform linear regression (degree 1)
slope, intercept = np.polyfit(x, y, 1)

# Display the final linear equation
print(f"Linear Equation: y = {slope:.2f}x + {intercept:.2f}")

# Calculate the line values and plot the trendline
y_pred = slope * x + intercept
plt.plot(x, y_pred, color='red', label=f'y = {slope:.2f}x + {intercept:.2f}')

# 2. Create the line plot
plt.plot(x, y, marker='o', color='blue', linestyle='-')

# 3. Add labels and a title
plt.title("Voltage vs. Wind Speed")
plt.xlabel("Voltage (V)")
plt.ylabel("Wind speed (m/s)")

# 4. Display the graph window
plt.show()
