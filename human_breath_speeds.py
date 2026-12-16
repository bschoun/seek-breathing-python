import matplotlib.pyplot as plt

# 1. Define the data
categories = ['Light Gale', 'Moderate Gale', 'Forceful Gale']
temperatures = [3.23, 2.00, 1.76]

# 2. Set up the figure
fig, ax = plt.subplots(figsize=(8, 5))

# 3. Create the bar chart
bars = ax.bar(categories, temperatures, color='teal', width=0.5, edgecolor='black', alpha=0.85)

# 4. Add data labels on top of each bar
for bar in bars:
    height = bar.get_height()
    ax.text(
        bar.get_x() + bar.get_width() / 2, 
        height + 0.05,
        f'{height:.2f}°C',
        ha='center', 
        va='bottom', 
        fontsize=11, 
        fontweight='bold'
    )

# 5. Format axes and labels
ax.set_title('Human Gale Validation: Exhalation Force vs. Peak Temperature', fontsize=13, fontweight='bold')
ax.set_xlabel('Exhalation Force Category', fontsize=11)
ax.set_ylabel('Average Peak Temperature (°C)', fontsize=11)
ax.set_ylim(0, 4.0) # Set a fixed y-limit to give the labels room to breathe
ax.grid(axis='y', linestyle='--', alpha=0.5)

# 6. Save and display
plt.tight_layout()
plt.savefig('human_gale_validation_bar_chart.png', dpi=300)
plt.show()