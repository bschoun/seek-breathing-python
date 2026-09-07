import numpy as np
import cv2
import os.path
import matplotlib.pyplot as plt

import math
from scipy.signal import detrend
from common import *


#files = ["center_gale1", "center_gale1", "center_gale3", "center_gale4", "left_gale1", "right_gale1", "left_gale2", "right_gale2","left_gale3", "right_gale3"]#, "directional_gale1", "directional_gale2"]

# Each of these is 5 seconds inhale, 5 seconds exhale (6 bpm)
#files = ["baseline", "gale_varied_strength"]

#folder = "./data/"
#files = ["gale_varied_strength"]
#titles = ["gale"]
#SECONDS = 120

# Each of these is 4 seconds inhale, 4 seconds exhale (7.5 bpm)
folder = "./data/data_final/"
files = ["center_gale1", "waft1", "nose1", "calm_mouth1"]
titles = ["Gale", "Waft", "Nose", "Calm mouth"]
SECONDS = 30

output_folder = "./images/"

extension = ".npz"

plot_breathing = True
show_video = False

FPS = 27
HISTORY_SECONDS = 1
IMAGE_SIZE = (320, 240)

ROWS = math.ceil(len(files)/2.0)
COLS = 2
Y_OFFSET = int((IMAGE_SIZE[0] - IMAGE_SIZE[1])/2)

f = (7,1.5+1.75*ROWS)
if ROWS == 1:
    f = (7,3)
elif ROWS == 2:
    f = (7,6)
elif ROWS == 5:
    f = (7,10)

# Create a figure with a 2x2 grid of subplots
fig, axes = plt.subplots(nrows=ROWS, ncols=COLS, figsize=f, sharex=True, sharey=True)
handles = []

wait_ms = 10

history_alpha = 1/(HISTORY_SECONDS*FPS)

# Masking
mask = cv2.imread("mask.jpg", 0)
_ret, mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
mask_rect = mask[Y_OFFSET:IMAGE_SIZE[1]+Y_OFFSET, :]


# Load the recorded data
for fidx, f in enumerate(files):

    print("loading data %s" % f)

    frames, timestamps, exhaling_data = load_data(folder + f + extension)

    # Get the number of seconds of the sample
    SECONDS = timestamps[-1]

    moving_avg = None # 

    initialized = False

    max_diffs = []
    averages = []
    midranges = []
    max_values = []

    # Iterate through every frame
    for i, img in enumerate(frames):

        # Mask the image
        img = preprocess_img(img, mask_rect)

        # Get the masked values
        img_m = img[np.where(mask_rect==255)]

        # Calculate midrange
        midrange = (np.max(img_m) + np.min(img_m))/2.0
        midranges.append(midrange)

        averages.append(np.mean(img_m))

        # Scale image
        scaled_orig = scale_image(img, 0, 10)
        scaled_orig[np.where(mask_rect==0)] = 0

        if not initialized:
            moving_avg = img.copy()
            initialized = True
            
        diff = img-moving_avg
        diff_m = diff[np.where(mask_rect==255)]

        
        # IQR of the diff image
        q1, q3 = np.percentile(diff_m, [25, 75])
        iqr = q3 - q1
        upper = q3 + (1.5*(iqr))
        iqr_max_diff = upper - midrange

        max_diffs.append(iqr_max_diff)

        max_values.append(np.max(img_m))

        moving_avg = cv2.accumulateWeighted(img, moving_avg, 1/(HISTORY_SECONDS*27))
        #moving_avg[np.where(mask_rect==0)] = 0

        if show_video:

            cv2.imshow("Original", scaled_orig)
            
            #cv2.imshow("Moving average", scale_image(moving_avg, 0, 10))

            # Exit on pressing 'q'
            if cv2.waitKey(wait_ms) & 0xFF == ord('q'): # the 'q' key to break the loop
                break

    #plt.plot(timestamps, midranges)
    #plt.plot(timestamps, max_values)
    #plt.show()

    rr = get_respiratory_rate(max_values, timestamps, SECONDS, FPS)
    if rr is None:
        print("No frequency found in the range.")
    else:
        print(f"Strongest frequency in range: {rr:.4f} Hz or {rr*60:.4f} BPM")

    # Draw a horizontal black line at y=0
    x = int(fidx/COLS)
    y = fidx%COLS
    a = 0.25
    if ROWS == 1:
        ax = axes[y]
    elif COLS == 1:
        ax = axes[x]
    else:
        ax = axes[x,y]

    ax.axhline(0.0, color='black')

    #handle, = ax.plot(timestamps, np.array(midranges), label='diff midrange')
    #handle, = ax.plot(timestamps, np.array(iqr_max_diffs), color='C2',  label='iqr upper - mid')
    handle, = ax.plot(timestamps, np.array(max_values), label='max values')
    #handle, = ax.plot(frequencies*60, amplitude_spectrum, label='hamming')
    #handle, = ax.plot(t_new, np.array(values), label='values')

    # Display labels, show
    #if y == 0:
    #    ax.set_ylabel("temperature (°C)")
    if x == ROWS - 1:
        ax.set_xlabel("time (seconds)")
    ax.set_title(titles[fidx])
    #if plot_identified_gestures:
    #    ax.set_ylim(-2, 5)
    #elif plot_exhales_detected:
    #    ax.set_ylim(-2, 4)
    #ax.set_ylim(-1,2)
    ax.set_xlim(0, SECONDS)
    #if fidx == 1:
    #    axes[x, y].legend()
    #axes[x, y].grid()

# Collect handles and labels from all relevant axes
fig.suptitle("Exhale Signal")
handles, labels = [], []
for i, ax in enumerate(fig.get_axes()):
    h, l = ax.get_legend_handles_labels()
    for idx, label in enumerate(l):
        if not label in labels:
            labels.append(label)
            handles.append(h[idx])
#fig.legend(handles, labels, loc='upper right')#, ncols=5, bbox_to_anchor=(0, -0.06, 1, 1))


'''fig2, ax2 = plt.subplots()
#ax2.plot(frequencies*60, amplitude_spectrum2, '.-', label='boxcar')
#ax2.plot(frequencies*60, amplitude_spectrum, '.-', label='hamming')
ax2.plot(frequencies*60, amplitude_spectrum, label='hamming')
ax2.set_xlim(0, 30)
ax2.legend()'''


plt.show()