import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

loaded_df = pd.read_csv('thermal_speed_data.csv')


x=loaded_df["std_temp"]
#x = loaded_df["mean_frequency"]
#x = loaded_df["median_velocity"]
            #]]
y = loaded_df["speed_ms"]

# Perform linear regression (degree 1)
#slope, intercept = np.polyfit(x, y, 1)
a, b, c = np.polyfit(x, y, 2)



# Display the final linear equation
#print(f"Linear Equation: y = {slope:.2f}x + {intercept:.2f}")
print("Fitted Equation: y = {:.2f}x² + {:.2f}x + {:.2f}".format(a, b, c))

# Calculate the line values and plot the trendline
#y_pred = slope * x + intercept
y_pred = a * x**2 + b * x + c
plt.plot(x, y_pred, color='red', label="predicted")#f'y = {slope:.2f}x + {intercept:.2f}')

# 2. Create the line plot
plt.scatter(x, y, marker='o', color='blue', linestyle='-')

# 3. Add labels and a title
plt.title("Median velocity vs. Wind Speed")
plt.xlabel("Median velocity")
plt.ylabel("Wind speed (m/s)")

# 4. Display the graph window
plt.show()
