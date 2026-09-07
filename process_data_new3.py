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
import cv2
import os.path
import matplotlib.pyplot as plt
import math
from common import *

folder = "./data/data_2026-06-21_breathing_strength/"

#folder = "data/data_final/"
#files = {"waft1": 0, "waft2": 0, "waft3": 0, "waft4": 0}
#files = {"calm_mouth1":0, "center_gale1": 0, "waft1": 0, "calm_mouth2":0,"center_gale2": 0, "waft2": 0, "calm_mouth3":0, "center_gale3": 0, "waft3": 0, "calm_mouth4":0, "center_gale4": 0, "waft4": 0}

files = {"human_light_60s_5s": 0, "human_medium_60s_5s": 0, "human_forceful_60s_5s": 0}

'''files = {"simulated_heat10V_fan3.75V_60s_5s": 3.75, 
         "simulated_heat10V_fan5V_60s_5s": 5, 
         "simulated_heat10V_fan6V_60s_5s": 6, 
         "simulated_heat10V_fan8V_60s_5s": 8,
         "simulated_heat10V_fan9V_60s_5s": 9,
         "simulated_heat10V_fan10V_60s_5s": 10,
         "simulated_heat10V_fan11V_60s_5s": 11, 
         "simulated_heat10V_fan12V_60s_5s": 12,
         "simulated_heat10V_fan12.6V_60s_5s": 12.6}'''

'''files = {"simulated_heat9V_fan3.75V_60s_5s": 3.75, 
         "simulated_heat9V_fan5V_60s_5s": 5, 
         "simulated_heat9V_fan6V_60s_5s": 6, 
         "simulated_heat9V_fan7V_60s_5s": 7, 
         "simulated_heat9V_fan8V_60s_5s": 8,
         "simulated_heat9V_fan9V_60s_5s": 9,
         "simulated_heat9V_fan10V_60s_5s": 10,
         "simulated_heat9V_fan11V_60s_5s": 11, 
         "simulated_heat9V_fan12V_60s_5s": 12,}
         #"simulated_heat9V_fan12.6V_60s_5s": 12.6}'''

'''files = {"simulated_heat10V_fan3.75V_60s_5s": 1.2, 
         "simulated_heat10V_fan5V_60s_5s": 1.9, 
         "simulated_heat10V_fan6V_60s_5s": 2.25, 
         "simulated_heat10V_fan8V_60s_5s": 2.7,
         "simulated_heat10V_fan9V_60s_5s": 3.05,
         "simulated_heat10V_fan10V_60s_5s": 3.3,
         "simulated_heat10V_fan11V_60s_5s": 3.5, 
         "simulated_heat10V_fan12V_60s_5s": 3.8,
         "simulated_heat10V_fan12.6V_60s_5s": 4.0,
         "simulated_heat9V_fan3.75V_60s_5s": 1.2, 
         "simulated_heat9V_fan5V_60s_5s": 1.9, 
         "simulated_heat9V_fan6V_60s_5s": 2.25, 
         "simulated_heat9V_fan7V_60s_5s": 2.5, 
         "simulated_heat9V_fan8V_60s_5s": 2.7,
         "simulated_heat9V_fan9V_60s_5s": 3.05,
         "simulated_heat9V_fan10V_60s_5s": 3.3,
         "simulated_heat9V_fan11V_60s_5s": 3.5, 
         "simulated_heat9V_fan12V_60s_5s": 3.8,}
'''

x = np.array([3.75, 4.5, 5, 6, 7, 8, 9, 10, 11, 12, 12.6])
y = np.array([1.2, 1.65, 1.9, 2.25, 2.5, 2.7, 3.05, 3.3, 3.5, 3.8, 4.0])

# From voltage_speed_data.py, we know that the our linear equation mapping voltage to wind speed is y = 0.29x + 0.35
m = 0.29
b = 0.35

extension = ".npz"

show_video = True
plot_data = False

''' CONSTANTS '''
IMAGE_SIZE = (320, 240)
Y_OFFSET = int((IMAGE_SIZE[0] - IMAGE_SIZE[1])/2)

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

pred_speed = [0, 0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4]


# Load the recorded data
for f, v in files.items():

    max_above_prev = []
    midrange_above_prev = []
    mean_above_prev = []
    median_above_prev = []
    uppers_above_prev = []
    wind_speeds = []

    # 3. Create a resizable window object
    #cv2.namedWindow("Original", cv2.WINDOW_NORMAL)

    # 4. Enforce your exact target dimensions (Width, Height)
    #cv2.resizeWindow("Original", 320, 240)

    # Reset exhale_type
    breathing_state.reset()

    # Load the data
    frames, timestamps, exhaling_data = load_data(folder + f + extension)

    max_values = []
    sum_values = []
    min_values = []
    mean_values = []
    median_values = []
    midrange_values = []
    upper_values = []
    diff_midranges = []
    diff_uppers = []
    iqr_max_diffs = []

    prev = None


    # Exhales and gestures

    exhale_actual_starts = []
    exhale_actual_ends = []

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

    gesture_gale_starts_new = []
    gesture_waft_starts_new = []
    gesture_gale_ends_new = []
    gesture_waft_ends_new = []

    positive_turbulence = []
    negative_turbulence = []
    turbulence = []

    times = []

    exhale_count = 0
    #start_timestamp = None

    expected_delay = 0.5

    state = "None"

    # 1. Create a resizable window BEFORE showing the image
    #cv2.namedWindow("Original", cv2.WINDOW_NORMAL)

    # 2. Set the desired width and height (e.g., 800x600)
    #cv2.resizeWindow("Original", 640, 480)



    # Iterate through every frame
    for i, img in enumerate(frames):

        if prev is None:
            prev = np.zeros_like(img)

        #img = cv2.medianBlur(img, 5)

        # Update TTMI
        breathing_state.on_new_frame(img, timestamps[i])

        # Calculate Farneback Dense Optical Flow
        '''flow = cv2.calcOpticalFlowFarneback(
            prev=breathing_state.moving_average, 
            next=breathing_state.data, 
            flow=None, 
            pyr_scale=0.8,   # Image scale to build pyramids (0.5 = classical pyramid)
            levels=2,        # Number of pyramid layers
            winsize=3,       # Averaging window size (higher = robust to noise, more blur) (orig 15)
            iterations=3,    # Number of iterations at each pyramid level
            poly_n=3,        # Size of pixel neighborhood for polynomial expansion
            poly_sigma=1.2,  # Gaussian standard deviation for smoothing derivatives
            flags=0
        )


        # Compute magnitude and angle of the 2D flow vectors
        magnitude, angle = cv2.cartToPolar(flow[..., 0], flow[..., 1])#, angleInDegrees=True)

        cv2.imshow("magnitude", magnitude)
        a = scale_image(angle, 0, 360)
        cv2.imshow("angle", a)

        # Create an HSV mask container for visualization
        # Hue: direction, Saturation: maxed out, Value: motion magnitude
        hsv_mask = np.zeros_like(cv2.merge([a, a, a]))
        hsv_mask[..., 1] = 255
        
        # Set hue according to the optical flow direction (convert radians to degrees)
        hsv_mask[..., 0] = angle * 180 / np.pi / 2
        
        # Set value according to the optical flow magnitude (normalized to 0-255)
        hsv_mask[..., 2] = cv2.normalize(magnitude, None, 0, 255, cv2.NORM_MINMAX)
        
        # Convert HSV mapping back to BGR to display properly
        rgb_representation = cv2.cvtColor(hsv_mask, cv2.COLOR_HSV2BGR)

        gray = scale_image(breathing_state.data, 0, 10)
        
        # Combine original frame and optical flow overlay side-by-side
        combined_view = np.hstack((cv2.merge([gray, gray, gray]), rgb_representation))
        
        cv2.imshow('Dense Optical Flow (Original vs Flow)', combined_view)'''

        # This is a difference image between the current data and a moving average of one second before the exhale started
        diff_new = breathing_state.data - prev

        # Let's scale this data between 0-255 to normalize for PSD evaluation
        scaled_diff_new_pos = scale_image(diff_new, 0, np.max(diff_new))
        scaled_diff_new_neg = scale_image(diff_new*-1, 0, np.min(diff_new)*-1)

        # Experiment with PIV
        if i > 0:# and exhaling_data[i]:
            piv = compute_piv(prev_diff_new, diff_new, 5)
            cv2.imshow("PIV", piv)
        #    piv_img = compute_piv(breathing_state.moving_average, breathing_state.data)
        #    cv2.imshow("PIV", piv_img)

        if exhaling_data[i] and not exhaling_data[i-1]:
            exhale_count += 1
            #start_timestamp = timestamps[i]

        # exhale_count > 1 lets us disregard the first breath, which always seems to be problematic
        # we have some delay in starting the exhale and actually detecting it. Previous research puts this number somewhere between 0.12s to 0.39s. Using 0.12 for now
        if exhaling_data[i] and exhale_count > 0 and breathing_state.state.exhaling:# and breathing_state.state.exhale_type is ExhaleType.GALE:#timestamps[i] > start_timestamp + expected_delay:

            prev_d = prev[np.where(breathing_state.mask > 0)]
            mean_above_prev.append(np.mean(breathing_state.data_m) - np.mean(prev_d))
            median_above_prev.append(np.median(breathing_state.data_m) - np.median(prev_d))
            max_above_prev.append(np.max(breathing_state.data_m) - np.max(prev_d))
            midrange_above_prev.append(np.max(breathing_state.data_m)/2.0 - np.max(prev_d)/2.0)
            wind_speeds.append(v)
            times.append(timestamps[i])


            upper = get_upper(breathing_state.data_m)
            prev_upper = get_upper(prev_d)
            uppers_above_prev.append(upper - prev_upper)

        else:
            mean_above_prev.append(0)
            median_above_prev.append(0)
            max_above_prev.append(0)
            uppers_above_prev.append(0)
            midrange_above_prev.append(0)
            wind_speeds.append(v)
            times.append(timestamps[i])


        m = np.max(breathing_state.data_m)
        max_values.append(m)
        sum_values.append(np.sum(breathing_state.data_m)/breathing_state.data_m.shape[0])
        #min_values.append(np.min(breathing_state.masked_orig[np.where(breathing_state.mask > 0)]))
        #max_values_after.append(np.max(breathing_state.data))
        mean_values.append(np.max(breathing_state.data_m))
        median = np.median(breathing_state.data_m)
        median_values.append(median)

        #mean_values_after.append(np.mean(breathing_state.data))
        midrange_values.append((np.max(breathing_state.data_m) + np.min(breathing_state.data_m))/2.0)
        u = get_upper(breathing_state.data_m)
        upper_values.append(u)

        # Experiment in turbulence

        # Just summing doesn't remove the temperature changes from exhale speed as a variable (higher speed -> cooler temperatures). Can we normalize this?
        #positive_turbulence.append(np.sum(breathing_state.diff_m[breathing_state.diff_m > 0]))
        #negative_turbulence.append(np.sum(breathing_state.diff_m[breathing_state.diff_m < 0]))

        # Normalizing by the max temperature maybe?
        # We expect to see turbulence increase with increased exhale speeds
        
        positive_turbulence.append(np.sum(breathing_state.diff_m[breathing_state.diff_m > 0])/breathing_state.iqr)
        negative_turbulence.append(np.sum(breathing_state.diff_m[breathing_state.diff_m < 0])/breathing_state.iqr)
        #turbulence.append(np.sum(breathing_state.diff[breathing_state.mask > 0])/np.sum(breathing_state.diff2[breathign_sta]))

        # Collect some statistics after the frame is processed
        diff_midranges.append(breathing_state.midrange)
        diff_uppers.append(breathing_state.upper)
        iqr_max_diffs.append(breathing_state.iqr_max_diff)

        
            

        if show_video:
            display_img = scale_image(breathing_state.data, 0, 10)
            cv2.imshow("Diff new pos", scaled_diff_new_pos)
            cv2.imshow("Diff new neg", scaled_diff_new_neg)
            pos_diff = breathing_state.diff.copy()
            pos_diff[breathing_state.mask == 0] = 0
            pos_diff2 = breathing_state.diff2.copy()
            pos_diff2[breathing_state.mask == 0] = 0

            neg_diff = breathing_state.diff.copy()
            pos_diff[breathing_state.diff<0] = 0
            pos_diff2[breathing_state.diff2<0] = 0
            neg_diff[breathing_state.diff>0] = 0
            neg_diff*=-1

            pos_d = pos_diff*pos_diff2
            pos_diff = scale_image(pos_diff, 0, 5)#m*breathing_state.iqr)
            pos_diff2 = scale_image(pos_diff2, 0, 2.5)
            pos_d = scale_image(pos_d, 0, 5)
            
            neg_diff = scale_image(neg_diff, 0, 5)#m*breathing_state.iqr)

            horizontal_stack = cv2.hconcat([display_img, pos_diff, pos_diff2, pos_d])

            cv2.imshow("Derivatives", horizontal_stack)
            
            #cv2.imshow("Original", display_img)
            #cv2.imshow("Positive Diff", pos_diff)
            #cv2.imshow("Positive Diff 2", pos_diff2)
            #cv2.imshow("Negative Diff", neg_diff)
            #cv2.imshow("Moving average", scale_image(breathing_state.moving_average, 0, 10))
            #diff_scaled = scale_image(breathing_state.diff, -3, 5)
            #diff_scaled[np.where(mask==0)] = 0
            #cv2.imshow("Diff", diff_scaled)
            
            #gradient_magnitude_display = cv2.normalize(breathing_state.magnitude, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
            #sobel_mag =  cv2.normalize(breathing_state.gradient_mag, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
            #cv2.imshow('Sobel Magnitude',sobel_mag)
            #cv2.imshow('Sobel diff magnitude', gradient_magnitude_display)

            key = cv2.waitKey(wait_ms) & 0xFF
            # Exit on pressing 'q'
            if key == ord('q'): # the 'q' key to break the loop
                break
            elif key == ord('r'): # resume
                wait_ms = 1
            elif key == ord(' '): # pause, iterate by space bar
                wait_ms = 0

            
        
        # If we're transitioning from inhaling/breath holding to exhaling, save the moving average as a comparison
        if not exhaling_data[i]:
            prev = breathing_state.moving_average.copy()

        # Store data for plotting
        if i > 0:
            if exhaling_data[i] != exhaling_data[i-1]:
                if exhaling_data[i] == True:
                    exhale_actual_starts.append(timestamps[i])
                else:
                    exhale_actual_ends.append(timestamps[i])

        prev_diff_new = diff_new.copy()

    if plot_data:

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


        if len(gesture_gale_ends_new) < len(gesture_gale_starts_new):
            gesture_gale_ends_new.append(timestamps[i])
        if len(gesture_waft_ends_new) < len(gesture_waft_starts_new):
            gesture_waft_ends_new.append(timestamps[i])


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


        t_end_indices = [j for j in exhale_actual_ends]
        t_start_indices = [j for j in exhale_actual_starts]
        a = 0.25
        for j, t in enumerate(exhale_actual_starts):
            c = '#888888'
            #if exhale_types[j] == 'W':
            #    c = 'cyan'
            if (j==0):
                plt.axvspan(t_start_indices[j], t_end_indices[j], color=c, alpha=a, hatch=r'\\\\', label="exhale cue")
            else:
                plt.axvspan(t_start_indices[j], t_end_indices[j], color=c, alpha=a, hatch=r'\\\\')

        t_end_indices = [j for j in exhale_ends]
        t_start_indices = [j for j in exhale_starts]
        for j, t in enumerate(exhale_starts):
            c = "#00FF00"
            #if exhale_types[j] == 'W':
            #    c = 'cyan'
            if (j==0):
                plt.axvspan(t_start_indices[j], t_end_indices[j], color=c, hatch=r'////', alpha=a, label="detected exhale")
            else:
                plt.axvspan(t_start_indices[j], t_end_indices[j], color=c, hatch=r'////', alpha=a)

        # Plot the gesture starts and ends
        '''t_end_indices = [j for j in gesture_gale_ends]
        t_start_indices = [j for j in gesture_gale_starts]
        print(t_end_indices, t_start_indices)
        for j, t in enumerate(gesture_gale_starts):
            c = "#00FFFF"
            #if exhale_types[j] == 'W':
            #    c = 'cyan'
            
            if (j==0):
                plt.axvspan(t_start_indices[j], t_end_indices[j], color=c, hatch=r'////', alpha=a, label="gale")
            else:
                plt.axvspan(t_start_indices[j], t_end_indices[j], color=c, hatch=r'////', alpha=a)

        # Plot the gesture starts and ends
        t_end_indices = [j for j in gesture_waft_ends]
        t_start_indices = [j for j in gesture_waft_starts]
        for j, t in enumerate(gesture_waft_starts):
            
            c = "#FF00FF"
            if j == 0:
                plt.axvspan(t_start_indices[j], t_end_indices[j], hatch=r'////', color=c, alpha=a, label="waft")
            else:
                plt.axvspan(t_start_indices[j], t_end_indices[j], hatch=r'////', color=c, alpha=a)'''

        
        #plt.scatter(voltages, median_above_prev, label="Median above prev")
        #plt.scatter(voltages, mean_above_prev, label="Mean above prev")
        #plt.plot(times, max_above_prev, label="Max above prev")

        #plt.plot(timestamps, max_values, label="max")
        #plt.plot(timestamps, median_values, label="median")
        #plt.plot(timestamps, np.array(max_values)/np.array(median_values), label="max/med")
        #plt.plot(timestamps, np.array(sum_values)/np.array(max_values))
        #plt.plot(timestamps, iqr_max_diffs, label="max diff")
        plt.plot(timestamps, np.array(positive_turbulence)+(np.array(negative_turbulence)*-1), label="turb")

        #plt.plot(timestamps, negative_turbulence, label="negative turb")
        #plt.plot(timestamps, midrange_above_prev, label="Midrange above prev")
        #plt.plot(timestamps, uppers_above_prev, label="Uppers above prev")

        #plt.plot(timestamps, max_values, label="max")
        #plt.plot(timestamps, upper_values, label="iqr upper bound")
        #plt.axhline(y=1, color='blue', linestyle='--', linewidth=2)
        #plt.axhline(y=0.75, color='red', linestyle='--', linewidth=2)
        #plt.plot(timestamps, np.array(upper_values)/np.array(max_values), label="upper-max")

        #plt.plot(timestamps, diff_uppers, label="Diff Uppers")
        #plt.plot(timestamps, diff_midranges, label="Diff Midranges")



        #plt.plot(timestamps, min_values)
        #plt.ylim(-5,5)
        #plt.ylim(0, 150000)
        #plt.ylim(0,14) # Human breath tends to be 6-14
        plt.legend()
        plt.title(f) 
        plt.show()

'''plt.scatter(max_above_prev, wind_speeds, label="Max above prev")

pred_temp = [0,1,2,3,4,5,6,7]

# Perform linear regression (degree 1)
slope, intercept = np.polyfit(max_above_prev, wind_speeds, 1)

# Display the final linear equation
print(f"Linear Equation: y = {slope:.2f}x + {intercept:.2f}")

# Calculate the line values and plot the trendline
y_pred = slope * np.array(pred_temp) + intercept
plt.plot(pred_temp, y_pred, color='red', label=f'y = {slope:.2f}x + {intercept:.2f}')

plt.legend()

# 3. Add labels and a title
plt.title("Relative Max Temp vs. Wind Speed")
plt.xlabel("Relative Max Temp")
plt.ylabel("Wind speed (m/s)")

# 4. Display the graph window
plt.show()'''