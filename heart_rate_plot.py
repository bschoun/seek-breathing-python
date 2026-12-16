import pandas as pd
import matplotlib.pyplot as plt

def plot_heart_rate_simple(csv_file_path):
    # 1. Load the CSV file
    df = pd.read_csv(csv_file_path)
    
    # 2. Extract the first column by its position (Index 0)
    # This ignores the column name entirely and grabs whatever is in column 1
    heart_rate_data = df.iloc[:, 1]
    
    # 3. Create the plot
    plt.figure(figsize=(12, 6))
    
    # Plotting the data points sequentially
    plt.plot(heart_rate_data, 
             color='#d62728', 
             linewidth=1.5, 
             label='Heart Rate')
    
    # 4. Chart Formatting
    plt.title('Heart Rate (Sequential Measurements)', fontsize=14, pad=15)
    plt.xlabel('Data Point Index (Sequence)', fontsize=12)
    plt.ylabel('Heart Rate (BPM)', fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.legend()
    
    plt.tight_layout()
    plt.show()

# Example usage:
# Replace 'heart_data.csv' with your actual file name
plot_heart_rate_simple('heartrate_christie.csv')
