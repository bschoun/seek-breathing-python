"""

Calm mouth - lower temperatures, higher spread
Light gale - higher temperature (for gale), lower spread (less turbulent)
Forceful gale - lower temperature (for gale), higher spread (more turbulent)
Waft - highest temperatures, high spread (more turbulent)

Turbulence seems to be apparent in the difference image


How do we examine turbulence?
- Fluctuations in surface temperature caused by heat-induced fluid movement
Idea: 
    - Sum positive difference pixels
    - Sum negative difference pixels

Can we adjust to the user's exhales as the application goes on (simple logic maybe?)

What if we use the position of the max pixel for the breath, calculate the spread distance?

Another approach - power spectral density?

"""

import numpy as np
import matplotlib.pyplot as plt
from common import *
from skimage.feature import hog    
import warnings

warnings.filterwarnings(
    "ignore", 
    message="X does not have valid feature names, but StandardScaler was fitted with feature names"
)
warnings.filterwarnings(
    "ignore", 
    message="X does not have valid feature names, but RandomForestRegressor was fitted with feature names"
)
warnings.filterwarnings(
    "ignore", 
    message="X does not have valid feature names, but LinearRegression was fitted with feature names"
)


files  = [
    "data/data_final/center_gale1",
    "data/data_final/waft1",
    "data/data_final/nose1",
    "data/data_final/calm_mouth1",
]

extension = ".npz"

# Create a 2x4 grid, sharing the X axis across columns and Y axis across rows
fig, axes = plt.subplots(2, 4, figsize=(12, 6), sharex='col', sharey='row')

titles = ['center_gale1', 'waft1', 'nose1', 'calm_mouth1']


# Load the recorded data
for fidx, f in enumerate(files):
    print(f)
    breathing_state = TTMI()

    # Reset exhale_type
    breathing_state.reset()

    # Load the data
    frames, timestamps, exhaling_data = load_data(f + extension)

    max_values = []
    upper_fence_values = []

    # Iterate through every frame
    for idx, img in enumerate(frames):

        breathing_state.on_new_frame(img, timestamps[idx])#, train=train_model, ground_truth_exhaling=exhaling_data[idx])#, ground_truth_class=ground_truth_class)

        upper_fence_values.append(breathing_state.diff_exhale_features.upper)
        max_values.append(breathing_state.diff_exhale_features.max)

    # --- Top Row: Midrange vs Upper Fence ---
    ax_top = axes[0, fidx]
    ax_top.plot(timestamps, max_values, label='max', color='#1f77b4') # Blue
    ax_top.plot(timestamps, upper_fence_values, label='upper fence', color='#ff7f0e')     # Orange
    ax_top.set_title(titles[fidx], fontsize=12)
    ax_top.grid(True, linestyle='-', alpha=0.6)
    
    if fidx == 0:
        ax_top.set_ylabel('temperature (°C)')
        
    # --- Bottom Row: The Differential Signal ---
    ax_bot = axes[1, fidx]
    # FIXED LABEL: changed 'upper - mid' to 'upper - max' to match your math!
    ax_bot.plot(timestamps, np.array(upper_fence_values) - np.array(max_values), label='upper - max', color='#2ca02c') # Green
    ax_bot.grid(True, linestyle='--', alpha=0.6)
    ax_bot.set_xlabel('time (seconds)')
    
    if fidx == 0:
        ax_bot.set_ylabel('temperature (°C)')
        
    # Standardize X-axis to 30 seconds
    ax_bot.set_xlim(0, 30)

# --- Formatting the Global Legend ---
# Extract handles and labels from the first column to make one global legend at the top
handles_top, labels_top = axes[0, 0].get_legend_handles_labels()
handles_bot, labels_bot = axes[1, 0].get_legend_handles_labels()

# 1. Place the legend slightly lower so it stays within the new safe zone
fig.legend(handles_top + handles_bot, 
            labels_top + labels_bot, 
            loc='lower center', 
            ncol=3, 
            bbox_to_anchor=(0.5, 0.90),
            frameon=False,
            fontsize=11)

# 2. Place the title at the very top of the canvas
plt.suptitle("Exhale Gesture Processing", y=0.98, fontsize=15, fontweight='bold')

# 3. THE FIX: Tell tight_layout to compress the plots into the bottom 88% of the figure 
# (rect=[left, bottom, right, top]), leaving the top 12% empty for the legend & title!
plt.tight_layout(rect=[0, 0, 1, 0.90])
plt.subplots_adjust(wspace=0.1, hspace=0.15) 

# Save and show
plt.savefig('exhale_gesture_processing_fig319.png', dpi=300, bbox_inches='tight')
plt.show()