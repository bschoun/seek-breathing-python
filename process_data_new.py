import numpy as np
import cv2
import os.path
import matplotlib.pyplot as plt
import math
from common import *
from scipy.signal import detrend

folder = "data/data_final/"
#folder = "./data/"
#files = ["center_gale1", "center_gale1", "center_gale3", "center_gale4", "left_gale1", "right_gale1", "left_gale2", "right_gale2","left_gale3", "right_gale3"]#, "directional_gale1", "directional_gale2"]
#files = ["baseline", "gale_varied_strength"]
#files = ["gale_varied_strength"]
files = ["center_gale1", "waft1", "nose1", "calm_mouth1"]
#files = ["left_gale1", "center_gale1", "right_gale1"]
#files = ["left_gale1", "center_gale1", "right_gale1", "waft1", "nose1", "calm_mouth1"]
#files = ["center_gale1"]
start_delays = {"gale":np.array([]), "waft":np.array([]), "calm_mouth":np.array([]), "nose":np.array([])}
end_delays = {"gale":np.array([]), "waft":np.array([]), "calm_mouth":np.array([]), "nose":np.array([])}

output_folder = "./images/"

extension = ".npz"
cnn_early_end = False
plot_exhale_cues = False
plot_exhales_detected = False
plot_identified_gestures = False
plot_directional_gale = False
plot_delay = False
if plot_delay:
    plt.rcParams.update({'font.size': 24})
plot_breathing = True
show_video = False

gale_left_accurate = 0
gale_left_false = 0
gale_left_total = 0
gale_right_accurate = 0
gale_right_false = 0
gale_right_total = 0
gale_center_accurate = 0
gale_center_false = 0
gale_center_total = 0

''' CONSTANTS '''
SECONDS = 30
COLS = 4
ROWS = math.ceil(len(files)/float(COLS))*2 # TODO: Remove the *2 if we only want single row, go back to normal

IMAGE_SIZE = (320, 240)
Y_OFFSET = int((IMAGE_SIZE[0] - IMAGE_SIZE[1])/2)
WIDTH = 10
f = (WIDTH,(WIDTH/(COLS+1.5))+(WIDTH/(COLS+1.5)*ROWS))
#if ROWS == 1:
#    f = (WIDTH,4)
#elif ROWS == 2:
#    f = (WIDTH,8)
#elif ROWS == 5:
#    f = (WIDTH,13)

# Create a figure with a 2x2 grid of subplots
fig, axes = plt.subplots(nrows=ROWS, ncols=COLS, figsize=f, sharex=True, sharey=True)
handles = []

mask = cv2.imread("mask.jpg", 0)
_ret, mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
mask = mask[Y_OFFSET:IMAGE_SIZE[1]+Y_OFFSET, :]

breathing_state = TTMI(mask)#, "./model/converted_tflite/model_unquant.tflite")

wait_ms = 1

def on_exhale_start():
    print("exhale start")
    exhale_starts.append(breathing_state.current_timestamp)

def on_exhale_type(data):
    print("exhale type", data)
    if data == ExhaleType.GALE:
        gesture_gale_starts.append(breathing_state.current_timestamp)
    elif data == ExhaleType.WAFT:
        gesture_waft_starts.append(breathing_state.current_timestamp)

def on_exhale_end(data, direction):
    print("exhale end", data)
    exhale_ends.append(breathing_state.current_timestamp)
    if data == ExhaleType.GALE:
        gesture_gale_ends.append(breathing_state.current_timestamp)
    elif data == ExhaleType.WAFT:
        gesture_waft_ends.append(breathing_state.current_timestamp)

    if direction == DirectionType.LEFT:
        gesture_gale_left_ends.append(breathing_state.current_timestamp)
    elif direction  == DirectionType.RIGHT:
        gesture_gale_right_ends.append(breathing_state.current_timestamp)
    elif direction  == DirectionType.CENTER:
        gesture_gale_center_ends.append(breathing_state.current_timestamp)

def on_exhale_direction(old_data, data):
    print("exhale direction", data)
    if old_data == DirectionType.LEFT:
        gesture_gale_left_ends.append(breathing_state.current_timestamp)
    elif old_data == DirectionType.RIGHT:
        gesture_gale_right_ends.append(breathing_state.current_timestamp)
    elif old_data == DirectionType.CENTER:
        gesture_gale_center_ends.append(breathing_state.current_timestamp)

    if data == DirectionType.LEFT:
        gesture_gale_left_starts.append(breathing_state.current_timestamp)
    elif data == DirectionType.RIGHT:
        gesture_gale_right_starts.append(breathing_state.current_timestamp)
    elif data == DirectionType.CENTER:
        gesture_gale_center_starts.append(breathing_state.current_timestamp)

breathing_state.subscribe("exhale_start", on_exhale_start)
breathing_state.subscribe("exhale_end", on_exhale_end)
breathing_state.subscribe("exhale_type", on_exhale_type)
breathing_state.subscribe("exhale_direction", on_exhale_direction)

# Load the recorded data
for fidx, f in enumerate(files):

    #white_image = np.ones((240, 320, 3), dtype=np.uint8) * 255

    # Reset exhale_type
    breathing_state.reset()

    exhale_actual_starts = []
    exhale_actual_ends = []

    # Load the data
    frames, timestamps, exhaling_data = load_data(folder + f + extension)

    moving_avg = None # 

    # Diff (historical) values
    midranges = []
    uppers = []
    iqr_max_diffs = []

    # Singular image values
    max_values = []
    max_values_after = []
    max_mags = []
    min_values = []
    mean_values = []
    mean_values_after = []
    midrange_values_after = []
    #gradient_magnitudes = []

    # Exhales and gestures
    exhale_starts = []
    exhale_ends = []

    
    gesture_gale_starts = []
    gesture_gale_left_starts = []
    gesture_gale_center_starts = []
    gesture_gale_right_starts = []
    gesture_waft_starts = []
    gesture_gale_ends = []
    gesture_gale_left_ends = []
    gesture_gale_center_ends = []
    gesture_gale_right_ends = []
    gesture_waft_ends = []


    # Iterate through every frame
    for i, img in enumerate(frames):

        # Update TTMI
        breathing_state.on_new_frame(img, timestamps[i])

        max_values.append(np.max(breathing_state.masked_orig[np.where(breathing_state.mask > 0)]))
        min_values.append(np.min(breathing_state.masked_orig[np.where(breathing_state.mask > 0)]))
        #max_values_after.append(np.max(breathing_state.data))
        mean_values.append(np.mean(breathing_state.masked_orig[np.where(breathing_state.mask > 0)]))
        #mean_values_after.append(np.mean(breathing_state.data))
        midrange_values_after.append((np.max(breathing_state.data) + np.min(breathing_state.data))/2.0)

        # Collect some statistics after the frame is processed
        midranges.append(breathing_state.midrange)
        uppers.append(breathing_state.upper)
        iqr_max_diffs.append(breathing_state.iqr_max_diff)

        if show_video:

            cv2.imshow("Original", scale_image(breathing_state.data, 0, 10))
            cv2.imshow("Moving average", scale_image(breathing_state.moving_average, 0, 10))
            diff_scaled = scale_image(breathing_state.diff, -3, 5)
            diff_scaled[np.where(mask==0)] = 0
            cv2.imshow("Diff", diff_scaled)
            #cv2.imwrite(output_folder + "diff" + str(i) + ".jpg", diff_scaled)
            gradient_magnitude_display = cv2.normalize(breathing_state.magnitude, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
            sobel_mag =  cv2.normalize(breathing_state.gradient_mag, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
            cv2.imshow('Sobel Magnitude',sobel_mag)
            #cv2.imwrite(output_folder + "sobel" + str(i) + ".jpg", sobel_mag)
            cv2.imshow('Sobel diff magnitude', gradient_magnitude_display)

            # Exit on pressing 'q'
            if cv2.waitKey(wait_ms) & 0xFF == ord('q'): # the 'q' key to break the loop
                break
        
        # Store data for plotting
        if i > 0:
            if exhaling_data[i] != exhaling_data[i-1]:
                if exhaling_data[i] == True:
                    exhale_actual_starts.append(timestamps[i])
                else:
                    exhale_actual_ends.append(timestamps[i])


    if len(exhale_ends) < len(exhale_starts):
        exhale_ends.append(timestamps[i])
    if len(exhale_actual_ends) < len(exhale_actual_starts):
        exhale_actual_ends.append(timestamps[i])
    if len(gesture_gale_ends) < len(gesture_gale_starts):
        gesture_gale_ends.append(timestamps[i])
    if len(gesture_waft_ends) < len(gesture_waft_starts):
        gesture_waft_ends.append(timestamps[i])
    if len(gesture_gale_left_ends) < len(gesture_gale_left_starts):
        gesture_gale_left_ends.append(timestamps[i])
    if len(gesture_gale_right_ends) < len(gesture_gale_right_starts):
        gesture_gale_right_ends.append(timestamps[i])
    if len(gesture_gale_center_ends) < len(gesture_gale_center_starts):
        gesture_gale_center_ends.append(timestamps[i])

    t_cue_end_indices = np.array([j for j in exhale_actual_ends])
    t_cue_start_indices = np.array([j for j in exhale_actual_starts])

    if len(exhale_starts) > len(exhale_actual_starts):
        exhale_start_tmp = []
        exhale_end_tmp = []
    
        for tidx, t in enumerate(exhale_starts):
            if tidx == 0:
                exhale_start_tmp.append(t)
                exhale_end_tmp.append(exhale_ends[tidx])
            else:
                if exhale_starts[tidx] - exhale_start_tmp[-1] > 27 and (exhale_ends[tidx] - exhale_starts[tidx] > 27*2 or tidx == len(exhale_starts)-1):
                    exhale_start_tmp.append(t)
                    exhale_end_tmp.append(exhale_ends[tidx])
        
        exhale_starts = exhale_start_tmp
        exhale_ends = exhale_end_tmp


    t_end_indices = np.array([j for j in exhale_ends])
    t_start_indices = np.array([j for j in exhale_starts])

    category = 'gale'
    if 'waft' in f:
        category = 'waft'
    elif 'nose' in f:
        category = 'nose'
    elif 'mouth' in f:
        category = 'calm_mouth'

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
        ax2 = axes[x+1,y] # Remove when we don't want 2nd row
    # Plot the exhale starts and ends
    t_end_indices = [j for j in exhale_actual_ends]
    t_start_indices = [j for j in exhale_actual_starts]
    
    if plot_exhale_cues:
        for j, t in enumerate(exhale_actual_starts):
            c = '#888888'
            #if exhale_types[j] == 'W':
            #    c = 'cyan'
            if (j==0):
                ax.axvspan(t_start_indices[j], t_end_indices[j], color=c, alpha=a, hatch=r'\\\\', label="exhale cue")
            else:
                ax.axvspan(t_start_indices[j], t_end_indices[j], color=c, alpha=a, hatch=r'\\\\')

    if plot_exhales_detected:
        t_end_indices = [j for j in exhale_ends]
        t_start_indices = [j for j in exhale_starts]
        for j, t in enumerate(exhale_starts):
            c = "#00FF00"
            #if exhale_types[j] == 'W':
            #    c = 'cyan'
            if (j==0):
                ax.axvspan(t_start_indices[j], t_end_indices[j], color=c, hatch=r'////', alpha=a, label="detected exhale")
            else:
                ax.axvspan(t_start_indices[j], t_end_indices[j], color=c, hatch=r'////', alpha=a)

    if plot_identified_gestures:
        # Plot the gesture starts and ends
        t_end_indices = [j for j in gesture_gale_ends]
        t_start_indices = [j for j in gesture_gale_starts]
        print(t_end_indices, t_start_indices)
        for j, t in enumerate(gesture_gale_starts):
            c = "#00FFFF"
            #if exhale_types[j] == 'W':
            #    c = 'cyan'
           
            if (j==0):
                ax.axvspan(t_start_indices[j], t_end_indices[j], color=c, hatch=r'////', alpha=a, label="gale")
            else:
                ax.axvspan(t_start_indices[j], t_end_indices[j], color=c, hatch=r'////', alpha=a)

        # Plot the gesture starts and ends
        t_end_indices = [j for j in gesture_waft_ends]
        t_start_indices = [j for j in gesture_waft_starts]
        for j, t in enumerate(gesture_waft_starts):
            
            c = "#FF00FF"
            if j == 0:
                ax.axvspan(t_start_indices[j], t_end_indices[j], hatch=r'////', color=c, alpha=a, label="waft")
            else:
                ax.axvspan(t_start_indices[j], t_end_indices[j], hatch=r'////', color=c, alpha=a)

    if plot_directional_gale:
        # Plot the gesture starts and ends
        t_end_indices = [j for j in gesture_gale_left_ends]
        t_start_indices = [j for j in gesture_gale_left_starts]
        for j, t in enumerate(gesture_gale_left_starts):
            c = "#FF0000"
            #if exhale_types[j] == 'W':
            #    c = 'cyan'
            if (j==0):
                ax.axvspan(t_start_indices[j], t_end_indices[j], color=c, hatch=r'////', alpha=a, label="left")
            else:
                ax.axvspan(t_start_indices[j], t_end_indices[j], color=c, hatch=r'////', alpha=a)

        # Plot the gesture starts and ends
        t_end_indices = [j for j in gesture_gale_center_ends]
        t_start_indices = [j for j in gesture_gale_center_starts]
        
        for j, t in enumerate(gesture_gale_center_starts):
            c = "#00FF00"
            if (j==0):
                ax.axvspan(t_start_indices[j], t_end_indices[j], color=c, hatch=r'////', alpha=a, label="center")
            else:
                ax.axvspan(t_start_indices[j], t_end_indices[j], color=c, hatch=r'////', alpha=a)

        # Plot the gesture starts and ends
        t_end_indices = [j for j in gesture_gale_right_ends]
        t_start_indices = [j for j in gesture_gale_right_starts]
        for j, t in enumerate(gesture_gale_right_starts):
            c = "#0000FF"
            if (j==0):
                ax.axvspan(t_start_indices[j], t_end_indices[j], color=c, hatch=r'////', alpha=a, label="right")
            else:
                ax.axvspan(t_start_indices[j], t_end_indices[j], color=c, hatch=r'////', alpha=a)
    
    #ax.axhline(0.0, color='black') # line at 0
    if plot_exhales_detected:
        ax.axhline(breathing_state.EXHALE_START_THRESHOLD, color='blue', linestyle='--', label="start threshold")
        ax.axhline(breathing_state.EXHALE_END_THRESHOLD, color='green', linestyle='--', label="end threshold")
    
    #handle, = ax.plot(timestamps, np.array(midranges), label='diff midrange')
    #if plot_identified_gestures:
    #    handle, = ax.plot(timestamps, np.array(iqr_max_diffs), color='C2',  label='iqr upper - mid')
    
    
    # Normalization.png figure
    #handle, = ax.plot(timestamps, np.array(max_values), label='max')
    #handle, = ax.plot(timestamps, np.array(min_values), label='min')
    #handle, = ax.plot(timestamps, np.array(max_values) - np.array(min_values), label='max - min')

    # Detrended signals
    #handle, = ax.plot(timestamps, detrend(np.array(max_values) - np.array(min_values)))

    handle, = ax.plot(timestamps, midranges, label='diff midrange')
    handle, = ax.plot(timestamps, uppers, label='upper fence')
    handle, = ax2.plot(timestamps, iqr_max_diffs, label='upper - mid', color="tab:green")

    #handle, = ax.plot(timestamps, np.array(gradient_magnitudes), label='grad mags')

    #handle, = ax.plot(timestamps, np.array(mean_values_after), label='normalized mean')
    #handle, = ax.plot(timestamps, np.array(midrange_values_after), label='normalized midrange')
    #handle, = ax.plot(timestamps, np.array(max_mags), label='max_mags')

    #f1 = plt.figure()
    #ax1 = f1.add_subplot(111)
    #ax1.plot(timestamps, max_values, label="max")
    #ax1.plot(timestamps, min_values, label="min")
    #ax1.plot(timestamps, mean_values, label="mean")
    #ax1.plot(timestamps, midranges, label="midrange")
    #ax1.legend()
    #ax1.show()

    #print(fft_max_vals)
    #print(fft_min_vals)
    #print(fft_mean_vals)
    #handle, = ax.plot(timestamps, np.array(fft_max_vals), label='fft')

    # Display labels, show
    if y == 0:
        ax.set_ylabel("temperature (°C)")
        ax2.set_ylabel("temperature (°C)")
    #if x == ROWS - 1:
    #    ax.set_xlabel("time (seconds)")
    ax2.set_xlabel("time (seconds)")
    ax.set_title(f)
    ax.grid(True)
    ax2.grid(True)
    #if plot_identified_gestures:
    #    ax.set_ylim(-2, 5)
    #elif plot_exhales_detected:
    #    ax.set_ylim(-2, 4)
    #ax.set_ylim(-1,2)
    ax.set_xlim(0, SECONDS)
    #if fidx == 1:
    #    axes[x, y].legend()
    #axes[x, y].grid()'''

if plot_breathing:

    title = ""

    if plot_identified_gestures:
        title += "Exhale Gesture Signals"
        if cnn_early_end:
            title += " (CNN early end)"

    elif plot_exhales_detected:
        title += "Exhale Detection" 
        if cnn_early_end:
            title += " (CNN early end)"

    elif plot_directional_gale:
        title += "Directional Gale"

    else:
        #title += "Data Normalization"
        #title += "Exhale Signal"
        title += "Exhale Gesture Processing"

    fig.suptitle(title)

    # Collect handles and labels from all relevant axes
    handles, labels = [], []
    for i, ax in enumerate(fig.get_axes()):
        h, l = ax.get_legend_handles_labels()
        for idx, label in enumerate(l):
            if not label in labels:
                labels.append(label)
                handles.append(h[idx])

    print(labels)

    fig.legend(handles, labels, loc='upper center', ncols=5, bbox_to_anchor=(0, -0.06, 1, 1))

    if (plot_directional_gale):
        if gale_center_total > 0:
            print("GALE CENTER Accuracy: %.4f False positive: %.4f" % (gale_center_accurate/gale_center_total, gale_center_false/gale_center_total))
        else:
            print("GALE CENTER Accuracy: None detected")
        if gale_right_total > 0:
            print("GALE RIGHT Accuracy: %.4f False positive: %.4f" % (gale_right_accurate/gale_right_total, gale_right_false/gale_right_total))
        else:
            print("GALE RIGHT Accuracy: None detected")
        if gale_left_accurate > 0:
            print("GALE LEFT Accuracy: %.4f False positive: %.4f" % (gale_left_accurate/gale_left_total, gale_left_false/gale_left_total))
        else:
            print("GALE LEFT Accuracy: None detected")

    plt.tight_layout(rect=[0, 0, 1, 0.95]) # Adjust layout to make space for the legend
    #plt.tight_layout()

    plt.show()

if plot_delay:

    delay_type = ("Exhale start", "Exhale end")
    exhale_means = {'gale':(round(np.mean(start_delays["gale"]),2), round(np.mean(end_delays["gale"]),2)),
                    'waft': (round(np.mean(start_delays["waft"]),2), round(np.mean(end_delays['waft']),2)),
                    'calm mouth': (round(np.mean(start_delays["calm_mouth"]),2), round(np.mean(end_delays['calm_mouth']),2)),
                    'nose': (round(np.mean(start_delays["nose"]),2), round(np.mean(end_delays['nose']),2))}

    x = np.arange(len(delay_type))  # the label locations
    width = 0.2  # the width of the bars
    multiplier = 0

    fig, ax = plt.subplots(layout='constrained', figsize=(16, 8))

    for attribute, measurement in exhale_means.items():
        offset = width * multiplier
        rects = ax.bar(x + offset, measurement, width, label=attribute)
        ax.bar_label(rects, padding=3)
        multiplier += 1

    # Add some text for labels, title and custom x-axis tick labels, etc.
    ax.set_ylabel('Delay (seconds)')
    title = 'Exhale Detection Delay'
    if cnn_early_end:
        title += " (CNN early end)"
    else:
        title += " (statistics only)"
    ax.set_title(title)
    ax.set_xticks(x + width*1.5, delay_type)
    ax.legend(loc='upper left', ncols=4)
    ax.set_ylim(0, 0.6)
    plt.show()