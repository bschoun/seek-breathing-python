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

show_video = False
train_model = False
plot_data = True
use_human_data = False

#if not train_model and use_human_data:
#folder = "./data/data_2026-06-21_breathing_strength/"
#files = {"human_light_60s_5s": 10, "human_medium_60s_5s": 20, "human_forceful_60s_5s": 30} 

'''files = {"simulated_heat10V_fan3.75V_60s_5s": 1.2, 
         "simulated_heat10V_fan5V_60s_5s": 1.9, 
         "simulated_heat10V_fan6V_60s_5s": 2.25, 
         "simulated_heat10V_fan8V_60s_5s": 2.7,
         "simulated_heat10V_fan9V_60s_5s": 3.05,
         "simulated_heat10V_fan10V_60s_5s": 3.3,
         "simulated_heat10V_fan11V_60s_5s": 3.5, 
         "simulated_heat10V_fan12V_60s_5s": 3.8,
         "simulated_heat10V_fan12.6V_60s_5s": 4.0}'''

# Videos with fan speeds in m/s
'''files = {"simulated_heat9V_fan3.75V_60s_5s": 1.2, 
         "simulated_heat9V_fan5V_60s_5s": 1.9, 
         "simulated_heat9V_fan6V_60s_5s": 2.25, 
         "simulated_heat9V_fan7V_60s_5s": 2.5, 
         "simulated_heat9V_fan8V_60s_5s": 2.7,
         "simulated_heat9V_fan9V_60s_5s": 3.05,
         "simulated_heat9V_fan10V_60s_5s": 3.3,
         "simulated_heat9V_fan11V_60s_5s": 3.5, 
         "simulated_heat9V_fan12V_60s_5s": 3.8,}'''
'''
files = {"simulated_heat10V_fan3.75V_60s_5s": 1.2, 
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
'''if train_model or (not train_model and not use_human_data):
    folder = "./data/data_2026-06-30_breathing_strength/"
    files = {"simulated_3.75": 3.75, 
            "simulated_4": 4,
            "simulated_5": 5,
            "simulated_6": 6,
            "simulated_7": 7,
            "simulated_8": 8,
            "simulated_9": 9,
            "simulated_10": 10,
            "simulated_11": 11,
            "simulated_12": 12,
            "simulated_12.6": 12.6}'''
    

files = {"./data/data_2026-06-21_breathing_strength/human_light_60s_5s": 10, 
         "./data/data_2026-06-21_breathing_strength/human_medium_60s_5s": 20, 
         "./data/data_2026-06-21_breathing_strength/human_forceful_60s_5s": 30,}
         #"./data/data_2026-06-30_breathing_strength/simulated_3.75": 4.618, 
         #"./data/data_2026-06-30_breathing_strength/simulated_4": 4.99,
         #"./data/data_2026-06-30_breathing_strength/simulated_5": 6.49,
         #"./data/data_2026-06-30_breathing_strength/simulated_6": 7.99,
         #"./data/data_2026-06-30_breathing_strength/simulated_7": 9.49,
         #"./data/data_2026-06-30_breathing_strength/simulated_8": 10.99,
         #"./data/data_2026-06-30_breathing_strength/simulated_9": 12.49,
         #"./data/data_2026-06-30_breathing_strength/simulated_10": 13.99,
         #"./data/data_2026-06-30_breathing_strength/simulated_11": 15.49,
         #"./data/data_2026-06-30_breathing_strength/simulated_12": 16.99,
         #"./data/data_2026-06-30_breathing_strength/simulated_12.6": 17.89}

# OLD: From voltage_speed_data.py, we know that the our linear equation mapping voltage to wind speed is y = 0.29x + 0.35
#m = 0.29
#b = 0.35

#NEW: Linear Equation: y = 1.50x + -1.01
#m = 1.5
#b = -1.01

extension = ".npz"






# Let's not overwrite our model
if not train_model:
    train_model = False
    import joblib
    from sklearn.linear_model import LinearRegression

    # --- 1. Load the assets from your disk ---
    # Load Random Forest
    loaded_rf_model = joblib.load('airflow_rf_model.joblib')

    # Load SVR and its dependent scaler
    loaded_svr_model = joblib.load('airflow_svr_model.joblib')
    loaded_scaler = joblib.load('airflow_scaler.joblib')

    loaded_lin_model = joblib.load('airflow_lin_model.joblib')

    print("All machine learning assets loaded successfully.")

    # 1. Instantiate an empty model
    #lin_model = LinearRegression()

    # 2. Manually define the known parameters
    # Note: coef_ must be a NumPy array matching the number of features
    #lin_model.coef_ = np.array([-4.0790696])
    #lin_model.intercept_ = 11.051217079162598

#Intercept: 11.051217079162598
#Coefficients: [-4.0790696]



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

data = []


# Load the recorded data
for f, v in files.items():
    print(f)

    # Reset exhale_type
    breathing_state.reset()

    # Load the data
    #frames, timestamps, exhaling_data = load_data(folder + f + extension)
    frames, timestamps, exhaling_data = load_data(f + extension)

    prev = None
    diff_new2 = None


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
    times = []

    # Predictions vs actual speed
    rf_speed_predictions = []
    lin_predictions = []
    svr_speed_predictions = []
    actual_speeds = []

    features_list = []
    targets_list = []

    est_speeds_std = []
    est_speeds_max_diff = []
    est_speeds_std_diff = []
    est_speeds_iqr = []

    # 1. Create a resizable window BEFORE showing the image
    #cv2.namedWindow("Original", cv2.WINDOW_NORMAL)

    # 2. Set the desired width and height (e.g., 800x600)
    #cv2.resizeWindow("Original", 640, 480)

    start = 0

    #exhale_timestamps = []

    # Iterate through every frame
    for i, img in enumerate(frames):
        

        #img = cv2.medianBlur(img, 5)

        if prev is None:
            prev = np.zeros_like(img)
            diff_new_prev = np.zeros_like(img)

        # Update TTMI
        breathing_state.on_new_frame(img, timestamps[i])

        exhaling_data[i] = breathing_state.state.exhaling
        if i > 0:
            if exhaling_data[i] is not exhaling_data[i-1]:
                start = timestamps[i]

        # This is the (positive) difference image between the current data and a moving average of one second before the exhale started
        diff_new = breathing_state.data - prev


        #vx, vy, magnitude, angle = compute_gradient_optical_flow(prev, breathing_state.data)
        #features = extract_optical_flow_features(vx, vy, magnitude, angle)

        # get location of max value
        # was breathing_state.data
        #min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(diff_new, breathing_state.mask)


        '''temp_mask = np.zeros((IMAGE_SIZE[1], IMAGE_SIZE[0]), dtype=np.uint8)
        temp_mask2 = np.zeros_like(temp_mask)
        temp_mask3 = np.zeros_like(temp_mask)
        temp_mask4 = np.zeros_like(temp_mask)
        temp_mask5 = np.zeros_like(temp_mask)

        cv2.circle(temp_mask, max_loc, 25, 255, thickness=-1)
        cv2.circle(temp_mask2, max_loc, 50, 255, thickness=-1)
        cv2.circle(temp_mask2, max_loc, 25, 0, thickness=-1)
        cv2.circle(temp_mask3, max_loc, 75, 255, thickness=-1)
        cv2.circle(temp_mask3, max_loc, 50, 0, thickness=-1)
        cv2.circle(temp_mask4, max_loc, 100, 255, thickness=-1)
        cv2.circle(temp_mask4, max_loc, 75, 0, thickness=-1)
        cv2.circle(temp_mask5, max_loc, 125, 255, thickness=-1)
        cv2.circle(temp_mask5, max_loc, 100, 0, thickness=-1)

        temp_mask[breathing_state.mask==0] = 0
        temp_mask2[breathing_state.mask==0] = 0
        temp_mask3[breathing_state.mask==0] = 0
        temp_mask4[breathing_state.mask==0] = 0
        temp_mask5[breathing_state.mask==0] = 0

        # Was breathing_state.data, now diff_new
        mean_1 = np.mean(breathing_state.data[temp_mask == 255])
        mean_2 = np.mean(breathing_state.data[temp_mask2 == 255])
        mean_3 = np.mean(breathing_state.data[temp_mask3 == 255])
        mean_4 = np.mean(breathing_state.data[temp_mask4 == 255])
        mean_5 = np.mean(breathing_state.data[temp_mask5 == 255])

        val_1 = breathing_state.data[temp_mask == 255]
        val_2 = breathing_state.data[temp_mask2 == 255]
        val_3 = breathing_state.data[temp_mask3 == 255]
        val_4 = breathing_state.data[temp_mask4 == 255]

        circle1 = np.max(val_1)-np.min(val_1)
        circle2 = np.max(val_2)-np.min(val_2)
        circle3 = np.max(val_3)-np.min(val_3)
        circle4 = np.max(val_4)-np.min(val_4)

        diff_new1 = diff_new[temp_mask == 255]
        diff_new2 = diff_new[temp_mask2 == 255]
        diff_new3 = diff_new[temp_mask3 == 255]
        diff_new4 = diff_new[temp_mask4 == 255]
        diff_new5 = diff_new[temp_mask5 == 255]

        diff_circle1 = np.max(diff_new1)-np.min(diff_new1)
        diff_circle2 = np.max(diff_new2)-np.min(diff_new2)
        diff_circle3 = np.max(diff_new3)-np.min(diff_new3)
        diff_circle4 = np.max(diff_new4)-np.min(diff_new4)'''

        q1, q3 = np.percentile(breathing_state.data_m, [25, 75])
        q1d, q3d = np.percentile(diff_new[breathing_state.mask==255], [25, 75])
        iqr = q3 - q1
        iqrd = q3d - q1d

        #dft_features = get_dft_features(diff_new)
        
        
        #if features_orig is not None and features_deriv1 is not None and features_deriv2 is not None:
        if train_model:
            if exhaling_data[i] and timestamps[i]-start > 0.5:
            #if breathing_state.state.exhaling:
                speed = v
                scaling_factor = 1.0 - math.exp((-1*(timestamps[i]-start))/0.5)
                # Let's only train for data we know is an exhale, see how that changes the model
                data.append({"speed_ms": speed, 
                             #"max_temp": np.max(breathing_state.data_m),
                             "max_diff_temp": np.max(diff_new[breathing_state.mask==255]),
                             #"mean_temp": np.mean(breathing_state.data_m),
                             #"mean_diff_temp": np.mean(diff_new[breathing_state.mask==255]),
                             #"median_temp": np.median(breathing_state.data_m),
                             #"median_diff_temp": np.median(diff_new[breathing_state.mask==255]),
                             "std_temp": np.std(breathing_state.data_m),#*scaling_factor,
                             "std_diff_temp": np.std(diff_new[breathing_state.mask==255]),
                             "iqr_temp": iqr,
                             #"iqr_diff_temp": iqrd,
                             #"total_energy": dft_features["total_energy"],
                             #"mean_frequency": dft_features["mean_frequency"],
                             #"spectral_width": dft_features["spectral_width"],
                             #"spectral_slope": dft_features["spectral_slope"]
                             })

            #else:
            #    speed = 0
            #features_list.append(dft_features)
            #targets_list.append(speed)
            #exhale_timestamps.append(timestamps[i])
            
        
        
        if not train_model:
            
            # --- 2. Predict using your brand new thermal video metrics ---
            # Extracted vector format: [[total_energy, mean_frequency, spectral_width, spectral_slope]]

            if breathing_state.state.exhaling:
                speed = v
            else:
                speed = 0
            #exhale_timestamps.append(timestamps[i])
            new_video_data = np.array([[#np.max(breathing_state.data_m),
                                        np.max(diff_new[breathing_state.mask==255]),
                                        #np.mean(breathing_state.data_m),
                                        #np.mean(diff_new[breathing_state.mask==255]),
                                        #np.median(breathing_state.data_m),
                                        #np.median(diff_new[breathing_state.mask==255]),
                                        np.std(breathing_state.data_m),
                                        np.std(diff_new[breathing_state.mask==255]),
                                        iqr,
                                        #iqrd,
                                        #dft_features["total_energy"],
                                        #dft_features["mean_frequency"],
                                        #dft_features["spectral_width"],
                                        #dft_features["spectral_slope"]
                                        ]])
            #np.array([[iqr, features["total_energy"], features["mean_frequency"], features["spectral_width"], features["spectral_slope"]]])#timestamps[i] - start]])

            # Execute prediction with Random Forest (Direct calculation)
            if breathing_state.state.exhaling:
                scaling_factor = 1.0 - math.exp((-1*(timestamps[i]-start))/0.33)
                x = np.std(breathing_state.data_m)
                std_val = 8.97*(x**2) -40.10*x + 49.80
                #std_val = -10.75*np.std(breathing_state.data_m) + 26.93
                est_speeds_std.append(std_val*scaling_factor)


                est_speeds_max_diff.append(-4.19*np.max(diff_new[breathing_state.mask==255]) + 25.03)


                est_speeds_std_diff.append(-16.30*np.std(diff_new[breathing_state.mask==255]) + 22.70)




                est_speeds_iqr.append(-7.04*iqr + 24.33)
            else:
                est_speeds_std.append(0)
                est_speeds_max_diff.append(0)
                est_speeds_std_diff.append(0)
                est_speeds_iqr.append(0)
            actual_speeds.append(speed)

            # Execute prediction with SVR (Must scale the raw inputs first!)
            scaled_new_data = loaded_scaler.transform(new_video_data)
            #scaled_new_data = loaded_scaler.transform([dft_features])

            #rf_speed_prediction = loaded_rf_model.predict(new_video_data)[0]
            rf_speed_prediction = loaded_rf_model.predict(scaled_new_data)[0]
            rf_speed_predictions.append(rf_speed_prediction)

            svr_speed_prediction = loaded_svr_model.predict(scaled_new_data)[0]
            svr_speed_predictions.append(svr_speed_prediction)

            #lin_prediction = loaded_lin_model.predict(new_video_data)[0]
            lin_prediction = loaded_lin_model.predict(scaled_new_data)[0]
            lin_predictions.append(lin_prediction)


            # --- 3. Display the results ---
            #print(f"\n--- Airflow Estimation Results ---")
            #print(f"Random Forest Predicted Speed: {rf_speed_prediction:.2f} m/s")
            #print(f"SVR Predicted Speed:           {svr_speed_prediction:.2f} m/s")
            #print(f"Linear Predicted Speed:        {lin_prediction:.2f} m/s")

            
        if show_video:
            

            #cv2.imshow('diff new', diff_new)
            display_img = scale_image(breathing_state.data, 0, 10)

            diff_new_scaled = scale_image(diff_new, np.min(diff_new), np.max(diff_new))
            fd, hog_image = hog(
                cv2.merge([display_img, display_img, display_img]),
                orientations=8,
                pixels_per_cell=(64, 64),
                cells_per_block=(1, 1),
                visualize=True,
                channel_axis=-1,
            )
            cv2.imshow("HOG", hog_image)


            sobel_mag = calculate_sobel(diff_new, 5)
            #diff_pos = scale_image(diff_pos, 0, 1)
            #diff_neg = scale_image(diff_neg, 0, 1)

            horizontal_stack = cv2.hconcat([display_img, diff_new_scaled, cv2.convertScaleAbs(sobel_mag)])

            cv2.imshow("Derivatives", horizontal_stack)
            #cv2.imshow("mask", cv2.hconcat([temp_mask, temp_mask2, temp_mask3, temp_mask4]))

            #psd_log_display = 10 * np.log10(psd_normalized + 1)
            #cv2.imshow("PSD", psd_log_display)
            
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
                exit()
            #elif key == ord('r'): # resume
            #    wait_ms = 1
            elif key == ord(' '): # pause, iterate by space bar
                #wait_ms = 0
                break # Move to next

            
        
        # If we're transitioning from inhaling/breath holding to exhaling, save the moving average as a comparison
        #if not exhaling_data[i]:
        # Only update prev on the switches
        if exhaling_data[i-1] is not exhaling_data[i]:
            prev = breathing_state.moving_average.copy()
        diff_new_prev = diff_new.copy()

        # Store data for plotting
        if i > 0:
            if exhaling_data[i] != exhaling_data[i-1]:
                if exhaling_data[i] == True:
                    exhale_actual_starts.append(timestamps[i])
                else:
                    exhale_actual_ends.append(timestamps[i])

    

    if not train_model and plot_data:

        #fig, axs = plt.subplots(2, 2, figsize=(8, 8))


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
        

        #plt.plot(timestamps, rf_speed_predictions, label="rf prediction")
        #plt.plot(timestamps, svr_speed_predictions, label="svr prediction")
        #plt.plot(timestamps, lin_predictions, label="linear prediction")

        plt.plot(timestamps, actual_speeds, label="ground truth")
        plt.plot(timestamps, est_speeds_std, label="std")
        #plt.plot(timestamps, est_speeds_max_diff, label="max diff")
        #plt.plot(timestamps, est_speeds_std_diff, label="std diff")
        #plt.plot(timestamps, est_speeds_iqr, label="iqr")
        
        plt.xlabel("Time (s)")
        plt.ylabel("Wind speed (m/s)")
        plt.ylim(-1,20)
        plt.legend()
        plt.show()

if train_model:

    import numpy as np
    import pandas as pd
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVR
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.linear_model import LinearRegression
    from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

    # --- 1. Mock Data Setup (Replace this with your actual extracted features DataFrame) ---
    # Each row represents one video clip (averaged across its frames)

    df = pd.DataFrame(data)

    df.to_csv("thermal_speed_data.csv", index=False)

    mat = df[["speed_ms",
              #"max_temp",
              "max_diff_temp",
              #"mean_temp",
              #"mean_diff_temp",
              #"median_temp",
              #"median_diff_temp",
              "std_temp",
              "std_diff_temp",
              "iqr_temp",
              #"iqr_diff_temp",
              #"total_energy",
              #"mean_frequency",
              #"spectral_width",
              #"spectral_slope"
            ]]

    # Compute Pearson Correlation Matrix
    corr_matrix = mat.corr()

    print("Correlation with speed:\n", corr_matrix['speed_ms'])

    # Let's visualize the correlation matrix, see which things are correlated
    # Need to also look out for multicollinearity

    import matplotlib.pyplot as plt
    import seaborn as sns

    plt.figure(figsize=(6, 4))
    sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', vmin=-1, vmax=1)
    plt.show()


    #corr_matrix = df[['speed_ms', 'iqr']].corr()
    

    # Separate input features (X) from the target velocity (y)
    #X = df[["total_energy0",
    #        "mean_frequency0", 
    #        "spectral_width0", 
    #        "spectral_slope0",]]
    #X = np.array(features_list)
    X=df[[#"max_temp",
          "max_diff_temp",
          #"mean_temp",
          #"mean_diff_temp",
          #"median_temp",
          #"median_diff_temp",
          "std_temp",
          "std_diff_temp",
          "iqr_temp",
          #"iqr_diff_temp",
          #"total_energy",
          #"mean_frequency",
          #"spectral_width",
          #"spectral_slope"
          ]]
    y = df["speed_ms"]
    #y = np.array(targets_list)

    # Split data: 80% for training, 20% for testing
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # --- 2. Feature Scaling (Mandatory for SVR) ---
    scaler_X = StandardScaler()
    X_train = scaler_X.fit_transform(X_train)
    X_test = scaler_X.transform(X_test)

    lin_model = LinearRegression()
    lin_model.fit(X_train, y_train)
    y_pred_lin = lin_model.predict(X_test)

    # 3. Extract parameters and predict
    print(f"Intercept: {lin_model.intercept_}")
    print(f"Coefficients: {lin_model.coef_}")

    # Initialize SVR with an RBF kernel
    # C: Regularization parameter (higher = less training error, but risks overfitting)
    # epsilon: Threshold where no penalty is given to errors
    svr_model = SVR(kernel='rbf', C=10.0, epsilon=0.1)

    # Train the model using the SCALED data
    svr_model.fit(X_train, y_train)

    # Predict airflow speeds for the test set
    y_pred_svr = svr_model.predict(X_test)

    # Random Forest Regressor
    rf_model = RandomForestRegressor(n_estimators=100, random_state=42)

    # Train the model (unscaled or scaled data works fine; we'll use raw X_train)
    rf_model.fit(X_train, y_train)

    # Predict airflow speeds for the test set
    y_pred_rf = rf_model.predict(X_test)


    def print_performance(model_name, y_true, y_pred):
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        mae = mean_absolute_error(y_true, y_pred)
        r2 = r2_score(y_true, y_pred)
        
        print(f"=== {model_name} Performance ===")
        print(f"Root Mean Squared Error (RMSE): {rmse:.3f} m/s")
        print(f"Mean Absolute Error (MAE):     {mae:.3f} m/s")
        print(f"R-squared Score (R2):          {r2:.3f}\n")

    print_performance("Support Vector Regressor (RBF)", y_test, y_pred_svr)
    print_performance("Random Forest Regressor", y_test, y_pred_rf)
    print_performance("Linear Regression", y_test, y_pred_lin)

    # --- Pro Tip: Check Random Forest Feature Importance ---
    importances = rf_model.feature_importances_
    for feature, importance in zip(X.columns, importances):
        print(f"Feature Importance [{feature}]: {importance:.2%}")


    import joblib

    # --- Option A: Saving your Random Forest Pipeline (No Scaler Needed) ---
    # Save the model directly to disk
    joblib.dump(rf_model, 'airflow_rf_model.joblib')
    print("Random Forest model successfully saved to disk.")


    # --- Option B: Saving your SVR Pipeline (MUST Save Scaler Together) ---
    # Save both components so they stay paired perfectly
    joblib.dump(svr_model, 'airflow_svr_model.joblib')
    joblib.dump(scaler_X, 'airflow_scaler.joblib')
    print("SVR model and its corresponding scaler successfully saved to disk.")

    joblib.dump(lin_model, "airflow_lin_model.joblib")
    print("Linear model successfully saved to disk.")
