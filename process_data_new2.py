import numpy as np
import cv2
import os.path
import matplotlib.pyplot as plt
import math
from common import *
from scipy.signal import detrend

def compute_piv(img1, img2, window_size=5):
    if img1 is None or img2 is None:
        raise ValueError("Image frames could not be loaded. Check file paths.")

    # 2. Compute Dense Optical Flow using Farneback Method
    # Parameters: pyr_scale, levels, winsize, iterations, poly_n, poly_sigma, flags
    flow = cv2.calcOpticalFlowFarneback(
        img1, img2, None, 
        pyr_scale=0.5, levels=3, winsize=window_size, 
        iterations=3, poly_n=3, poly_sigma=1.2, flags=0
    )
    
    '''# 3. Downsample the vector field for PIV window visualization
    h, w = img1.shape
    y, x = np.mgrid[window_size//2:h:window_size, window_size//2:w:window_size].reshape(2, -1)
    
    # Extract velocity vectors (u = dx, v = dy)
    u = flow[y, x, 0]
    v = flow[y, x, 1]
    
    return x, y, u, v, img1'''
    # 3. Create a BGR copy of the background image for drawing colored arrows
    #vis_output = cv2.cvtColor(img1, cv2.COLOR_GRAY2BGR)
    vis_output = scale_image(img1, 20, 30)
    vis_output = cv2.cvtColor(vis_output, cv2.COLOR_GRAY2BGR)
    
    h, w = img1.shape
    scale_factor = 2.0  # Amplify vector length for visual clarity
    
    # 4. Loop through the grid and draw velocity arrows manually
    for y in range(window_size // 2, h, window_size):
        for x in range(window_size // 2, w, window_size):
            # Extract displacement vector components
            dx = flow[y, x, 0]
            dy = flow[y, x, 1]
            
            # Calculate endpoint coordinates
            start_point = (x, y)
            end_point = (int(x + dx * scale_factor), int(y + dy * scale_factor))
            
            # Skip drawing if there is negligible motion
            #if abs(dx) < 0.1 and abs(dy) < 0.1:
            #    continue
                
            # Draw vector arrow on the image copy (Color: Red, Thickness: 1, Tip Length: 30%)
            vis_output = cv2.arrowedLine(vis_output, start_point, end_point, (0, 0, 255), 1, tipLength=0.3)
            
    return vis_output

folder = "./data/data_2026-06-21_breathing_strength/"

#files = ["human_light_60s_5s", "human_medium_60s_5s", "human_forceful_60s_5s"]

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
         "simulated_heat9V_fan12V_60s_5s": 12,
         "simulated_heat9V_fan12.6V_60s_5s": 12.6}'''

# From voltage_speed_data.py, we know that the our linear equation mapping voltage to wind speed is y = 0.29x + 0.35
m = 0.29
b = 0.35


extension = ".npz"
show_video = False

''' CONSTANTS '''
SECONDS = 60
COLS = 4
ROWS = math.ceil(len(files)/float(COLS))*2 # TODO: Remove the *2 if we only want single row, go back to normal

IMAGE_SIZE = (320, 240)
Y_OFFSET = int((IMAGE_SIZE[0] - IMAGE_SIZE[1])/2)

mask = cv2.imread("mask.jpg", 0)
_ret, mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
mask = mask[Y_OFFSET:IMAGE_SIZE[1]+Y_OFFSET, :]

breathing_state = TTMI(mask)#, "./model/converted_tflite/model_unquant.tflite")

wait_ms = 1

# 3. Create a resizable window object
#cv2.namedWindow("Original", cv2.WINDOW_NORMAL)

# 4. Enforce your exact target dimensions (Width, Height)
#cv2.resizeWindow("Original", 320, 240)

# Load the recorded data
for fidx, f in enumerate(files):

    # Reset exhale_type
    breathing_state.reset()

    # Load the data
    frames, timestamps, exhaling_data = load_data(folder + f + extension)

    max_values = []
    min_values = []
    mean_values = []
    median_values = []
    midrange_values_after = []
    midranges = []
    uppers = []
    iqr_max_diffs = []

    prev = None

    max_above_prev = []
    mean_above_prev = []
    median_above_prev = []
    # Iterate through every frame
    for i, img in enumerate(frames):

        #img = cv2.medianBlur(img, 5)

        # Update TTMI
        breathing_state.on_new_frame(img, timestamps[i])

        # Experiment with PIV
        #if i > 0:# and exhaling_data[i]:
        #    piv_img = compute_piv(breathing_state.moving_average, breathing_state.data)
        #    cv2.imshow("PIV", piv_img)

        

        if exhaling_data[i]:
            mean_above_prev.append(np.mean(breathing_state.data_m) - np.mean(prev[np.where(breathing_state.mask > 0)]))
            median_above_prev.append(np.median(breathing_state.data_m) - np.median(prev[np.where(breathing_state.mask > 0)]))
            max_above_prev.append(np.max(breathing_state.data_m) - np.max(prev[np.where(breathing_state.mask > 0)]))
        else:
            mean_above_prev.append(0)
            median_above_prev.append(0)
            max_above_prev.append(0)


        max_values.append(np.max(breathing_state.masked_orig[np.where(breathing_state.mask > 0)]))
        min_values.append(np.min(breathing_state.masked_orig[np.where(breathing_state.mask > 0)]))
        #max_values_after.append(np.max(breathing_state.data))
        mean_values.append(np.mean(breathing_state.masked_orig[np.where(breathing_state.mask > 0)]))
        median_values.append(np.median(breathing_state.masked_orig[np.where(breathing_state.mask > 0)]))
        #mean_values_after.append(np.mean(breathing_state.data))
        midrange_values_after.append((np.max(breathing_state.data) + np.min(breathing_state.data))/2.0)

        # Collect some statistics after the frame is processed
        midranges.append(breathing_state.midrange)
        uppers.append(breathing_state.upper)
        iqr_max_diffs.append(breathing_state.iqr_max_diff)

        if show_video:
            display_img = scale_image(breathing_state.data, 5, 10)
            
            cv2.imshow("Original", display_img)
            #cv2.imshow("Moving average", scale_image(breathing_state.moving_average, 0, 10))
            #diff_scaled = scale_image(breathing_state.diff, -3, 5)
            #diff_scaled[np.where(mask==0)] = 0
            #cv2.imshow("Diff", diff_scaled)
            
            #gradient_magnitude_display = cv2.normalize(breathing_state.magnitude, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
            #sobel_mag =  cv2.normalize(breathing_state.gradient_mag, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
            #cv2.imshow('Sobel Magnitude',sobel_mag)
            #cv2.imshow('Sobel diff magnitude', gradient_magnitude_display)

            # Exit on pressing 'q'
            if cv2.waitKey(wait_ms) & 0xFF == ord('q'): # the 'q' key to break the loop
                break
        
        # If we're transitioning from inhaling/breath holding to exhaling, save the moving average as a comparison
        if not exhaling_data[i]:
            prev = breathing_state.moving_average.copy()

    normalized_max = np.array(max_values)-np.array(min_values)
    normalized_mean = np.array(mean_values)-np.array(min_values)
    normalized_median = np.array(median_values)-np.array(min_values)
    #plt.plot(timestamps, normalized_max, label="Normalized max")
    #plt.plot(timestamps, normalized_mean, label="Normalized mean")
    #plt.plot(timestamps, normalized_median, label="Normalized median")
    #plt.plot(timestamps[1:], np.diff(normalized), label="Diff")
    #plt.plot(timestamps, uppers, label="Uppers")
    plt.plot(timestamps, median_above_prev, label="Median above prev")
    plt.plot(timestamps, mean_above_prev, label="Mean above prev")
    #plt.plot(timestamps, min_values)
    #plt.ylim(-5,5)
    #plt.ylim(0, 10)
    plt.ylim(0,3)
    plt.legend()
    plt.title(f) 
    plt.show()