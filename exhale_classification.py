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
import seaborn as sns
import warnings
import joblib
from sklearn.metrics import ConfusionMatrixDisplay
from matplotlib.backends.backend_agg import FigureCanvasAgg
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

'''fig, ax = plt.subplots(figsize=(6, 4), dpi=100)
canvas = FigureCanvasAgg(fig)'''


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
classify = True
plot_events = True
save_plot = True
show_plot = False

if show_video:
    plot_events = False
    save_plot = False
    show_plot = False

start = 0
end = None

'''
files = ["waft_gale",
         "waft_gale_fast",
         "data/data_final/calm_mouth1", 
         "data/data_final/calm_mouth2", "data/data_final/calm_mouth3", 
         "data/data_final/calm_mouth4",
         "data/data_final/center_gale1", 
         "data/data_final/center_gale2", 
         "data/data_final/center_gale3", "data/data_final/center_gale4", # GOOD

         "christie_gale", 
         "christie_waft",
         
         "gale_and_gusts",



         "data/data_final/directional_gale1", 
         "data/data_final/directional_gale2", # This one is a bit problematic
         "data/data_final/left_gale1", "data/data_final/left_gale2", "data/data_final/left_gale3",
         "data/data_final/nose1", 
         "data/data_final/nose2", 
         "data/data_final/nose3", "data/data_final/nose4",
         "data/data_final/right_gale1",

         "data/data_final/right_gale2", 
         "data/data_final/right_gale3", 
         "stephen_natural1",
         "stephen_natural2", 
         "stephen_gale", 
         "stephen_waft",
         "data/data_final/waft1", "data/data_final/waft2", "data/data_final/waft3", "data/data_final/waft4",
         "data/data_2026-06-21_breathing_strength/human_gale_light_60s_5s",
         "data/data_2026-06-21_breathing_strength/human_gale_medium_60s_5s",
         "data/data_2026-06-21_breathing_strength/human_gale_forceful_60s_5s",
         #"data/data_2026-06-30_breathing_strength/simulated_3.75",
         #"data/data_2026-06-30_breathing_strength/simulated_4",
         #"data/data_2026-06-30_breathing_strength/simulated_5",
         #"data/data_2026-06-30_breathing_strength/simulated_6",
         #"data/data_2026-06-30_breathing_strength/simulated_7",
         #"data/data_2026-06-30_breathing_strength/simulated_8",
         #"data/data_2026-06-30_breathing_strength/simulated_9",
         #"data/data_2026-06-30_breathing_strength/simulated_10",
         #"data/data_2026-06-30_breathing_strength/simulated_11",
         #"data/data_2026-06-30_breathing_strength/simulated_12",
         #"data/data_2026-06-30_breathing_strength/simulated_12.6"
        ]
'''
#files = ["data/data_final/calm_mouth1", "data/data_final/center_gale1", "data/data_final/waft1"]
'''files = ["waft_gale",
         "waft_gale_fast",
         "data/data_final/calm_mouth1", "data/data_final/calm_mouth2", "data/data_final/calm_mouth3", "data/data_final/calm_mouth4",
         "data/data_final/center_gale1", "data/data_final/center_gale2", "data/data_final/center_gale3", "data/data_final/center_gale4", # GOOD

         "christie_gale", 
         "christie_waft",
         
         "gale_and_gusts",
         "nose_long",
         "nose_long_light",

         "data/data_final/directional_gale1", 
         "data/data_final/directional_gale2", # This one is a bit problematic
         "data/data_final/left_gale1", "data/data_final/left_gale2", "data/data_final/left_gale3",
         "data/data_final/nose1", "data/data_final/nose2", "data/data_final/nose3", "data/data_final/nose4",
         "data/data_final/right_gale1", "data/data_final/right_gale2", "data/data_final/right_gale3", 
         "stephen_natural1",
         "stephen_natural2", 
         "stephen_gale", 
         "stephen_waft",
         "data/data_final/waft1", "data/data_final/waft2", "data/data_final/waft3", "data/data_final/waft4",
         "data/data_2026-06-21_breathing_strength/human_gale_light_60s_5s",
         "data/data_2026-06-21_breathing_strength/human_gale_medium_60s_5s",
         "data/data_2026-06-21_breathing_strength/human_gale_forceful_60s_5s",
         #"data/data_2026-06-30_breathing_strength/simulated_3.75",
         #"data/data_2026-06-30_breathing_strength/simulated_4",
         #"data/data_2026-06-30_breathing_strength/simulated_5",
         #"data/data_2026-06-30_breathing_strength/simulated_6",
         #"data/data_2026-06-30_breathing_strength/simulated_7",
         #"data/data_2026-06-30_breathing_strength/simulated_8",
         #"data/data_2026-06-30_breathing_strength/simulated_9",
         #"data/data_2026-06-30_breathing_strength/simulated_10",
         #"data/data_2026-06-30_breathing_strength/simulated_11",
         #"data/data_2026-06-30_breathing_strength/simulated_12",
         #"data/data_2026-06-30_breathing_strength/simulated_12.6"
        ]'''
files  = [
    "data/data_2026-06-21_breathing_strength/human_gale_light_60s_5s",
    "data/data_2026-06-21_breathing_strength/human_gale_medium_60s_5s",
    "data/data_2026-06-21_breathing_strength/human_gale_forceful_60s_5s",
    "data/data_2026-06-30_breathing_strength/simulated_3.75",
    "data/data_2026-06-30_breathing_strength/simulated_4",
    "data/data_2026-06-30_breathing_strength/simulated_5",
    "data/data_2026-06-30_breathing_strength/simulated_6",
    "data/data_2026-06-30_breathing_strength/simulated_7",
    "data/data_2026-06-30_breathing_strength/simulated_8",
    "data/data_2026-06-30_breathing_strength/simulated_9",
    "data/data_2026-06-30_breathing_strength/simulated_10",
    "data/data_2026-06-30_breathing_strength/simulated_11",
    "data/data_2026-06-30_breathing_strength/simulated_12",
    "data/data_2026-06-30_breathing_strength/simulated_12.6"
]

extension = ".npz"

event_labels = {"None": 0,
                "Exhaling": 1}


exhale_type = None
wait_ms = 1

START = 0
END = 1


def thresh_morph(image, temp, kernel):
    
    _, thresh = cv2.threshold(image, temp, 255, cv2.THRESH_BINARY)
    thresh = cv2.dilate(thresh, kernel, iterations=1)
    thresh = cv2.erode(thresh, kernel, iterations=1)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=2)
    return thresh.astype(np.uint8)

def watershed(depth_img):

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15,15))

    # Convert to 3-channel BGR image required by cv2.watershed
    img_bgr = cv2.cvtColor(depth_img, cv2.COLOR_GRAY2BGR)

    # 2. Threshold to get a binary mask of objects at desired depth
    #_, thresh = cv2.threshold(depth_img, int(255/4), 255, cv2.THRESH_BINARY_INV)
    _, thresh = cv2.threshold(depth_img, int(255/4), 255, cv2.THRESH_BINARY)
    thresh = cv2.dilate(thresh, kernel, iterations=1)
    thresh = cv2.erode(thresh, kernel, iterations=1)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=2)

    #thresh = thresh.astype(np.uint8)

    # 3. Noise removal using morphological opening
    kernel = np.ones((3, 3), np.uint8)
    opening = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=2)

    # 4. Sure background area via dilation
    sure_bg = cv2.dilate(opening, kernel, iterations=3)

    # 5. Finding sure foreground area using distance transform
    dist_transform = cv2.distanceTransform(opening, cv2.DIST_L2, 5)
    _, sure_fg = cv2.threshold(
        dist_transform, 0.5 * dist_transform.max(), 255, 0
    )

    # 6. Finding unknown region (boundaries)
    sure_fg = np.uint8(sure_fg)
    unknown = cv2.subtract(sure_bg, sure_fg)

    # 7. Marker labeling for connected components in the sure foreground
    _, markers = cv2.connectedComponents(sure_fg)

    # Add one to all labels so that sure background is not 0, but 1
    markers = markers + 1

    # Mark the region of unknown with zero
    markers[unknown == 255] = 0

    # 8. Apply Watershed Algorithm
    markers = cv2.watershed(img_bgr, markers)

    # Boundaries will be marked with -1
    img_bgr[markers == -1] = [0, 0, 255]  # Paint boundaries red
    return img_bgr


# Load the recorded data
for f in files:
    print(f)
    breathing_state = TTMI()
    #if train_model:
    breathing_state.EXHALE_MIN_TIME = 2.0
    plot_values = {}

    def on_exhale_start():
        print("exhale start")
        global exhale_started
        event_data["exhale"][START].append(breathing_state.current_timestamp)

    def on_exhale_type(old_type, new_type):
        print("exhale type", new_type)

        if old_type == ExhaleType.WAFT:
            _end_waft()
        elif old_type == ExhaleType.GALE:
            _end_gale()
        if new_type == ExhaleType.GALE:
            _start_gale()
        elif new_type == ExhaleType.WAFT:
            _start_waft()

    def on_exhale_end(data):#, direction):
        print("exhale end", data)
        event_data["exhale"][END].append(breathing_state.current_timestamp)
        for key in event_data:
            if len(event_data[key][1]) < len(event_data[key][0]):
                event_data[key][1].append(breathing_state.current_timestamp)

    def _end_gale():#direction):
        event_data["gale"][END].append(breathing_state.current_timestamp)

    def _end_waft():
        event_data["waft"][END].append(breathing_state.current_timestamp)

    def _start_gale():
        event_data["gale"][START].append(breathing_state.current_timestamp)

    def _start_waft():
        event_data["waft"][START].append(breathing_state.current_timestamp)


    breathing_state.subscribe("exhale_start", on_exhale_start)
    breathing_state.subscribe("exhale_end", on_exhale_end)
    breathing_state.subscribe("exhale_type", on_exhale_type)


    '''if "gale" in f:
        exhale_type = ExhaleType.GALE.value
    elif "waft" in f:
        exhale_type = ExhaleType.WAFT.value
    elif "simulated" in f: # For our simulated exhales, all currently gales
        exhale_type = ExhaleType.GALE.value
    elif "calm_mouth" in f:
        exhale_type = ExhaleType.NONE.value
    elif "nose" in f:
        exhale_type = ExhaleType.NONE.value
    else:
        print(f"Can't categorize {f}")
        continue'''

    # Reset exhale_type
    breathing_state.reset()

    # Load the data
    frames, timestamps, exhaling_data = load_data(f + extension)


    frame_data = {}
    frame_labels = []

    event_data = {"gale": [[],[]],
                  "waft": [[],[]],
                  "exhale_ground_truth": [[],[]],
                  "exhale": [[],[]],
                    }

    start = 0
    end = 0

    ground_truth_class = ExhaleType.NONE

    event_data["exhale_ground_truth"][START] = list(timestamps[np.where((exhaling_data[:-1] == 0) & (exhaling_data[1:] == 1))[0] + 1])
    event_data["exhale_ground_truth"][END] = list(timestamps[np.where((exhaling_data[:-1] == 1) & (exhaling_data[1:] == 0))[0] + 1])
    if len(event_data["exhale_ground_truth"][END]) < len(event_data["exhale_ground_truth"][START]):
        event_data["exhale_ground_truth"][END].append(timestamps[-1])

    initialized = False

    mean_energies = []
    std_energies = []
    max_energies = []

    dfe_max = []
    midrange = []
    signal = []
    fg_avg = []
    fg_event_avg = []
    speed = []
    fg = []
    avg = []
    f025s = []
    max = []
    max_foreground = []
    min_foreground = []
    avg_foreground = []
    avg_foreground_decrease = []
    std_foreground = []
    avg_background = []
    area_foreground = []
    area_foreground_decrease = []
    iqr_foreground = []
    iqr = []
    median_foreground = []
    max_moving = []
    median_backgorund = []
    mean_foreground = []
    future_median_foreground = []
    upper_iqr = []
    upper_std = []
    iqr_max_diff = []
    hu_h1 = []
    hu_h2 = []
    hu_h3 = []
    hu_h4 = []

    future_diffs = []

    detector = CoolingPixelDetector(fps=27.0, k_cooling=0.1, temp_noise_floor=0.3)

    export_folder = "results/" + f.split("/")[-1] + "/"
    if not os.path.exists(export_folder):
        os.makedirs(export_folder)


    # Iterate through every frame
    for i, img in enumerate(frames):

        # Training should align with our detected exhales
        if i > 0:
            if exhaling_data[i] != exhaling_data[i-1]:
                if exhaling_data[i]:
                    start = timestamps[i]
                else:
                    end = timestamps[i]

        
        
        breathing_state.on_new_frame(img, timestamps[i], train=train_model, ground_truth_exhaling=exhaling_data[i], ground_truth_class=ground_truth_class)

        
        if breathing_state.state.exhaling:
            cv2.imwrite(export_folder + str(i) + ".jpg", scale_image(breathing_state.diff_exhale, 0, 5))

        speed.append(breathing_state.speed)
        signal.append(breathing_state.increase_decrease)
        #avg_background.append(breathing_state.diff_background_features.mean)
        std_foreground.append(breathing_state.diff_exhale_foreground_features.std)
        avg_foreground.append(breathing_state.diff_exhale_foreground_features.mean)
        area_foreground.append(breathing_state.diff_exhale_foreground_features.non_zero/breathing_state.mask_pixels)
        median_foreground.append(breathing_state.diff_exhale_foreground_features.median)
        max_moving.append((np.max(breathing_state.diff_moving)+np.min(breathing_state.diff_moving))/2.0)
        median_backgorund.append(breathing_state.diff_exhale_background_features.median)
        mean_foreground.append(breathing_state.diff_exhale_foreground_features.mean)
        min_foreground.append(breathing_state.diff_exhale_background_features.min)
        hu_h1.append(breathing_state.hu_moments_log[0][0])
        hu_h2.append(breathing_state.hu_moments_log[1][0])
        hu_h3.append(breathing_state.hu_moments_log[2][0])
        hu_h4.append(breathing_state.hu_moments_log[3][0])
        #future_median_foreground.append(breathing_state.future_median)
        #area_foreground_decrease.append(breathing_state.diff_foreground_decreasing_features.non_zero/breathing_state.mask_pixels)
        max_foreground.append(breathing_state.diff_exhale_foreground_features.max)
        #midrange.append(breathing_state.diff_moving_features.midrange)
        iqr_foreground.append(breathing_state.diff_exhale_foreground_features.iqr)
        iqr.append(breathing_state.diff_exhale_features.iqr)
        upper_iqr.append(breathing_state.diff_exhale_features.upper)
        max.append(breathing_state.diff_exhale_features.max)
        upper_std.append(breathing_state.diff_exhale_features.mean + breathing_state.diff_exhale_features.std*3)
        #fg_avg.append(breathing_state.fg_avg)
        iqr_max_diff.append(breathing_state.diff_exhale_features.iqr_max_diff)
        #fg_event_avg.append(breathing_state.fg_event_avg)
        if not initialized:
            #frame_labels = list(breathing_state.features.keys())
            #for l in frame_labels:
            #    frame_data[l] = []
            initialized = True
            # First frame initializes buffer
            _ = detector.get_cooling_mask(breathing_state.masked_orig, ambient_temp=22)

        # Second frame outputs cooling mask
        cooling_mask = detector.get_cooling_mask(breathing_state.masked_orig, ambient_temp=22)

        

        '''if train_model:
            # Train on data where we've both detected the start of an exhale and were cued to exhale
            if breathing_state.state.exhaling and exhaling_data[i]:# and timestamps[i] - start <= breathing_state.MAX_ID_DELAY:

                ground_truth_class = exhale_type

                features_all = breathing_state.features
                #features = {k: features_all[k] for k in breathing_state.limited_feature_names}
                
                #feature_values = list(features.values())
                feature_values = list(features_all.values())
                X_classify.append(feature_values)
                y_classify.append(exhale_type)
            else:
                features_all = breathing_state.features
                feature_values = list(features_all.values())
                X_classify.append(feature_values)
                y_classify.append(ExhaleType.NONE.value)'''



        '''feature_values = breathing_state.features
        for l in frame_labels:
            frame_data[l].append(feature_values[l])'''

        '''mean_v, std_v, max_v = extract_circular_fourier_features(breathing_state.diff_event, int(320/2), int(240/2), 120, target_size=(240,240))
        mean_energies.append(mean_v)
        std_energies.append(std_v)
        max_energies.append(max_v)'''
        if show_video:
            cv2.imshow('cooling mask', cooling_mask)
            #cv2.imshow('diff moving', scale_image(breathing_state.diff_moving_increasing, 0, 5))

            cv2.imshow('foreground', np.hstack([breathing_state.foreground_moving_mask, breathing_state.foreground_exhale_mask, breathing_state.background_exhale_mask]))#, breathing_state.foreground_increasing]))

            frame_0s = breathing_state.masked_orig.copy().astype(np.float64)

            # Predict what the frame will look like in 0.5 seconds if the heat source was removed (Newton's Law of Cooling)
            frame_05s = predict_future_thermal_frame(frame_0s, breathing_state.ambient, k_cooling=0.1, dt_seconds=0.5)

            frame_1s = predict_future_thermal_frame(frame_0s, breathing_state.ambient, k_cooling=0.1, dt_seconds=1.0)

            frame_2s = predict_future_thermal_frame(frame_0s, breathing_state.ambient, k_cooling=0.1, dt_seconds=2.0)

            #cv2.imshow('diff_moving_increasing', scale_image(breathing_state.diff_moving_increasing, 0, 5))
            


            # Get the background image, which is the background of the last 0.5 seconds of images
            bg = breathing_state.subtractor_exhale.getBackgroundImage().astype(np.float64) + breathing_state.ambient


            #cv2.imshow('foreground_diff', np.hstack([breathing_state.foreground, breathing_state.background]))

            #cv2.imshow('cooling_mask', cooling_mask)
            #print(np.max(bg))
            # Our frame 0.5s in the future. Comparing with the background since the medium is not thermally opaque
            

            #print(np.max(frame_2s), np.min(frame_2s))
            #print(np.max(frame_0s), np.min(frame_0s))
            #frame_2s = cv2.max(frame_2s, bg)
            #print()
            #frame_05s -= bg
            frame_0s = breathing_state.mask_data(frame_0s)
            frame_1s = breathing_state.mask_data(frame_1s)
            frame_2s = breathing_state.mask_data(frame_2s)

            #frame_1s = cv2.max(frame_1s, bg)

            # Subtract the background from the original frame and mask it (we basically just get breathing_state.diff)
            #frame_0s -= bg

            #bg -= AMBIENT
            diff1 = breathing_state.masked_orig.astype(np.float64) - bg
            diff1[diff1 < 0] = 0

            m = np.min(frame_2s[breathing_state.mask > 0])
            
            n = np.min(breathing_state.masked_orig.astype(np.float64)[breathing_state.mask > 0])
            #print(m, n)

            diff2 = breathing_state.masked_orig.astype(np.float64) - frame_05s - bg
            #d2min = np.min(diff2[breathing_state.mask > 0])
            diff2[diff2 < np.min(diff2[breathing_state.mask > 0])] = 0
            #diff[breathing_state.diff < 0.5] = 0
            #print(np.max(diff))

            d = frame_05s - bg

            d_mask = np.zeros_like(breathing_state.mask)
            d_mask[d<0] = 255
            d_mask[d>0] = 255
            cv2.imshow('dmask', d_mask)

            

            #future_diff = breathing_state.masked_orig - frame_1s

            future_diff = frame_1s
            future_diff = cv2.bitwise_and(future_diff, future_diff, mask=breathing_state.mask)
            future_diffs.append(future_diff)
            if len(future_diffs) > 14:
                future_diffs.pop(0)
            
            fd = breathing_state.masked_orig - future_diffs[0]
            fd_inc = np.zeros_like(breathing_state.mask)
            fd_inc[fd>0] = 255
            fd_dec = np.zeros_like(breathing_state.mask)
            fd_dec[fd<0] = 255
           
            #print(np.min(fd), np.max(fd))

            #print(np.max(frame_0s), np.min(frame_0s), np.max(frame_2s), np.min(frame_2s))

            h = np.hstack([scale_image(breathing_state.masked_orig, 22, 34), scale_image(bg, 22, 34), scale_image(breathing_state.diff_exhale, 0, 5)])#, scale_image(future_diffs[0], 22, 34)])
            cv2.imshow('inc dec', np.hstack([fd_inc, fd_dec]))
            #h = np.hstack([scale_image(frame_0s, 22, 34), scale_image(bg, 22, 34), scale_image(frame_05s, 22, 34), scale_image(diff1, 0, 5), scale_image(diff2, 0, 5)])#, scale_image(diff, 0, 5), scale_image(breathing_state.diff, 0, 2.5)])
            #h = np.hstack([scale_image(frame_05s, 20, 30), scale_image(frame_1s, 20, 30)])
            #h = np.hstack([scale_image(something2, 0, 2.5), scale_image(something1, 0, 2.5)])

            cv2.imshow('h', h)


            segmented_thresholds = []
            segmented_thresholds_relative = []
        
            #if breathing_state.state.exhaling:
            for i in range(6):
                
                # Thresholds self.diff_event at progressively higher temperatures in half degree iterations
                # 0.5, 1, 1.5, 2, 2.5, 3
                t = breathing_state.thresh(breathing_state.diff_exhale, (i+1)/2.0, breathing_state.kernel)
                #t = self.thresh(self.data, (i+1)*2, self.kernel)

                n = cv2.countNonZero(t)

                # If we have no white pixels, don't add this threshold image
                if n == 0:
                    break
                
                else:
                    parent = None
                    if len(segmented_thresholds) > 0:
                        parent=segmented_thresholds[-1]
                    segmented_thresholds.append(SegmentedThreshold(t, parent))
    
            percentages = [0.25, 0.35, 0.45, 0.55, 0.65, 0.75]
            #if breathing_state.state.exhaling:
            maxv = np.max(breathing_state.diff_exhale)
            for i in percentages:#range(6):
                
                # Thresholds self.diff_event at progressively higher temperatures in half degree iterations
                # 0.5, 1, 1.5, 2, 2.5, 3
                t = breathing_state.thresh(breathing_state.diff_exhale, i*maxv, breathing_state.kernel)

                n = cv2.countNonZero(t)

                # If we have no white pixels, don't add this threshold image
                if n == 0:
                    break
                
                else:
                    parent = None
                    if len(segmented_thresholds_relative) > 0:
                        parent=segmented_thresholds_relative[-1]
                    segmented_thresholds_relative.append(SegmentedThreshold(t, parent))
            

            '''labels = []
            # Go through each SegmentedThreshold in reverse order
            for j in reversed(breathing_state.segmented_thresholds):
                if len(j.area_labels) > 0:
                    labels.append(j.area_labels)
            print(labels)'''
            scaled = scale_image(breathing_state.diff_exhale, 0, 4)
            #cv2.imshow('watershed', watershed(scaled))#watershed(scaled))
            rgb = [scaled.copy(), scaled.copy(), scaled.copy()]
            rgb_relative = [scaled.copy(), scaled.copy(), scaled.copy()]

            #cv2.imshow("fg_mask",np.hstack([breathing_state.fg_mask])
            
            # Colors from coolest (purple) to hottest (red)
            colors = [[1,0,1],[1,0,0], [1,1,0], [0,1,0], [0,1,1], [0,0,1]]

            draw_color = True

            
            if len(segmented_thresholds) > 0:
                
                for index, item in reversed(list(enumerate(segmented_thresholds))):
                    for cidx, c in reversed(list(enumerate(colors[index]))):
                        img = item.image.copy()
                        if index < len(segmented_thresholds) - 1:
                            img = cv2.bitwise_xor(item.image, segmented_thresholds[index+1].image)
                        rgb[cidx][img > 0] *= c
                        #final_mask = item.final_mask
                        #if index < len(breathing_state.segmented_thresholds) - 1:
                        #    final_mask = cv2.bitwise_xor(item.final_mask, breathing_state.segmented_thresholds[index+1].final_mask)
                        #rgb[cidx][final_mask > 0] *= c 

            if len(segmented_thresholds_relative) > 0:
                
                for index, item in reversed(list(enumerate(segmented_thresholds_relative))):
                    for cidx, c in reversed(list(enumerate(colors[index]))):
                        img = item.image.copy()
                        if index < len(segmented_thresholds_relative) - 1:
                            img = cv2.bitwise_xor(item.image, segmented_thresholds_relative[index+1].image)
                        rgb_relative[cidx][img > 0] *= c


                # Drawing!
                '''for l in range(1, item.num_labels):get
                    if (index < len(breathing_state.segmented_thresholds) - 1):
                        if l not in claimed_indices[index+1]:
                            mask[item.labels == l] = 255
                            mask = cv2.bitwise_xor(mask, breathing_state.segmented_thresholds[index+1].image)
                            # Set this mask to a color
                            for cidx, c in reversed(list(enumerate(colors[index]))):
                                rgb[cidx][mask > 0] *= c 
                    else:
                        mask[item.labels == l] = 255
                        for cidx, c in reversed(list(enumerate(colors[index]))):
                            rgb[cidx][mask > 0] *= c '''


                #parent_labels_to_draw = []
                # If it's the final image, just color in all areas
                '''if len(item.area_parents) > 0:
                    for l in item.area_l:
                        parent_labels_to_draw.append[l[1]]
                        print(l)
                if index < len(breathing_state.segmented_thresholds) - 1:
                    mask = cv2.bitwise_xor(item.image, breathing_state.segmented_thresholds[index+1].image)

                    # Iterate through each label for this segmented thresh
                    #for label in item.area_labels:
                    #    print(label)

                # Set this mask to a color
                for cidx, c in reversed(list(enumerate(colors[index]))):
                    rgb[cidx][mask > 0] *= c 

                #diff_event_color[item.image > 0] *= colors[index]
                #combined[item.image > 0] = colors[index]'''

            diff_color = cv2.merge(rgb)
            diff_relative = cv2.merge(rgb_relative)
            cv2.imshow('combined', np.hstack([diff_color, diff_relative])) 

            b = breathing_state.diff_exhale.copy()
            b[breathing_state.foreground_exhale_mask == 0] = 0

            cv2.imshow('diff', np.hstack([scale_image(breathing_state.diff_exhale, 0, 5), scale_image(b, 0, 5)]))

            
            

            #display = scale_image(breathing_state.diff_inhale_thresh, 0, 5)
            display = scale_image(breathing_state.data, 0, 10)
            #short_moving = scale_image(breathing_state.moving_average, 0, 10)
            #event_moving = scale_image(breathing_state.prev_event_avg, 0, 10)
            #d = np.hstack([display, short_moving, event_moving])
            #cv2.imshow("display", d)

            t1 = scale_image(breathing_state.diff_moving, -5, 5)
            ret, t1 = cv2.threshold(t1, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

            #_, significant_mask = cv2.threshold(breathing_state.mag, 0.5, 255, cv2.THRESH_BINARY)
            #significant_mask = significant_mask.astype(np.uint8)

            thresh_images = []
            
            
            # Break loop if 'q' key is pressed (handles window events)
            if cv2.waitKey(10) & 0xFF == ord('q'):
                break

    if not train_model and plot_events:

        for key in event_data:
            if len(event_data[key][1]) < len(event_data[key][0]):
                event_data[key][1].append(timestamps[i])

        def plot_events(data_pair, color, label):
            t_end_indices = [j for j in data_pair[1]]
            t_start_indices = [j for j in data_pair[0]]
            a = 0.25
            for j, t in enumerate(data_pair[0]):
                c = color
                if (j==0):
                    plt.axvspan(t_start_indices[j], t_end_indices[j], color=c, alpha=a, hatch=r'\\\\', label=label)
                else:
                    plt.axvspan(t_start_indices[j], t_end_indices[j], color=c, alpha=a, hatch=r'\\\\')

        def plot_data(data_name):
            plt.plot(timestamps, frame_data[data_name], label=data_name)

        print(event_data['exhale'])

        plot_events(event_data["exhale_ground_truth"], '#888888', "exhale cue")
        plot_events(event_data["exhale"], "#00FF00", "detected exhale")
        plot_events(event_data["gale"], "#00FFFF", "gale")
        plot_events(event_data["waft"], "#FF00FF", "waft")

        #plt.plot(timestamps, upper_iqr, label='upper')
        #plt.plot(timestamps, max_foreground, label='max')
        
        #plt.plot(timestamps, avg_foreground, label='avg')

        '''plt.plot(timestamps, max_foreground, label='max foreground')
        plt.plot(timestamps, mean_foreground, label='mean foreground')

        #plt.plot(timestamps, median_backgorund, label='mean background')
        plt.plot(timestamps, upper_iqr, label='upper')
        plt.plot(timestamps, std_foreground, label='std foreground')
        plt.plot(timestamps, area_foreground, label='area foreground')
        plt.plot(timestamps, max_moving, label='median moving')'''


        #plt.plot(timestamps, median_backgorund, label='med background')
        #plt.plot(timestamps, iqr_foreground, label='iqr foreground')
        '''plt.plot(timestamps, hu_h4, label='h4')
        plt.plot(timestamps, hu_h3, label='h3')
        plt.plot(timestamps, hu_h2, label='h2')
        plt.plot(timestamps, hu_h1, label='h1')
        '''




        #plt.plot(timestamps, upper_iqr, label='upper')
        #plt.plot(timestamps, np.array(upper_iqr) - np.array(max_foreground), label='upper')
        #plt.plot(timestamps, iqr_foreground, label='iqr foreground')
        #plt.plot(timestamps, iqr, label='iqr')
        #plt.plot(timestamps, np.array(median_foreground) - np.array(future_median_foreground), label='future_med')
        #plt.plot(timestamps, iqr_max_diff, label='iqr max diff')
        #plt.plot(timestamps, std_foreground, label='std')
        #plt.plot(timestamps, area_foreground, label='area')
        #plt.plot(timestamps, future_median_foreground, label='future med')
        #plt.plot(timestamps, np.array(median_foreground) - np.array(future_median_foreground), label='med_diff')

        #plt.axhline(y=-0.25, color='r', linestyle='--', label='Threshold')

        #plt.plot(timestamps, area_foreground, label='area')
        #plt.plot(timestamps, area_foreground_decrease, label='area dec')
        plt.plot(timestamps, speed, label='speed')
        #plt.plot(timestamps, avg, label='avg')
        #plt.plot(timestamps, np.gradient(max), label='max')
        
        # Average temperature + 3 stds * area of mask this takes up
        #plt.plot(timestamps, mean_energies, label='mean energy')
        #plt.plot(timestamps, std_energies, label='std energy')
        #plt.plot(timestamps, max_energies, label='max energy')
        #plt.plot(timestamps, np.array(frame_data['decrease_non_zero'])/np.array(frame_data['diff_non_zero']), label='d')
        #plt.plot(timestamps, np.array(frame_data['increase_exhale_mean']) + np.array(frame_data['decrease_exhale_iqr']), label="turbulence")
        #plt.plot(timestamps, np.array(frame_data['diff_decreasing_mean_temp'])*np.array(frame_data['diff_decreasing_area']), label="decreasing")
        #plt.plot(timestamps, np.array(frame_data['diff_range'])*np.array(frame_data['diff_midrange']), label="range*midrange")
        #plt.plot(timestamps)
        #plt.plot(timestamps, 1-(np.array(frame_data['increase_exhale_std'])-np.array(frame_data['decrease_exhale_std'])), label="speed")
    
        #plt.plot(timestamps, (np.array(frame_data['diff_mean'])+np.array(frame_data['diff_std'])*3)-np.array(frame_data['diff_max']), label="upper-max")

        plt.xlabel("Time (s)")
        plt.ylabel("Temp (C)")
        plt.title(f)
        plt.grid(True)
        #plt.ylim(-1, 6)
        plt.legend()
        # 2. Save the figure (Always call BEFORE plt.show())

        if save_plot:
            plt.savefig(f"results/{f.split('/')[-1]}.png")
            
        if show_plot:
            plt.show()

        plt.clf()
       

def train(X, y, labels, feature_names, save_name):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import accuracy_score, classification_report
    import joblib
    from skl2onnx import to_onnx

    X = np.array(X)
    y = np.array(y)

    # 4. Split Dataset (80% Training, 20% Testing)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # 4. Initialize the Random Forest Classifier
    # n_estimators controls the number of decision trees in the forest
    rf_model = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced')
    dt_model = DecisionTreeClassifier()

    # 5. Train the model using the training data
    rf_model.fit(X_train, y_train)

    # 6. Make predictions on the unseen test data
    y_pred = rf_model.predict(X_test)

    # 7. Evaluate the model performance
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Model Accuracy: {accuracy * 100:.2f}%\n")
    print("Detailed Classification Report:")
    print(classification_report(y_test, y_pred, target_names=labels))

    # 8. View feature importances
    print("Feature Importances:")
    for name, importance in zip(feature_names, rf_model.feature_importances_):
        print(f"- {name}: {importance:.4f}")

    # Save the trained model to a file
    joblib.dump(rf_model, f'{save_name}.joblib')

    # 2. Convert to ONNX format (pass a slice of training data for type inference)
    onnx_model = to_onnx(rf_model, X[:1])

    # 3. Save the serialized model file
    with open(f"{save_name}.onnx", "wb") as f:
        f.write(onnx_model.SerializeToString())

    # Decision Tree
    max_depth = 4
    # Initialize and train the Decision Tree Classifier
    clf = DecisionTreeClassifier(random_state=1, max_depth=max_depth)#, criterion='gini', max_depth=5, random_state=42)
    clf.fit(X_train, y_train)

    # 6. Make Predictions and Evaluate
    y_pred = clf.predict(X_test)
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print("\nClassification Report:\n", classification_report(y_test, y_pred))

    from sklearn.model_selection import GridSearchCV

    param_grid = {
        'max_depth': [max_depth],#range(1, 10, 1),
        'min_samples_leaf': [20],#range(1, 20, 2),
        'min_samples_split': [20],#range(2, 20, 2),
        'criterion': ["entropy", "gini"]
    }

    grid_search = GridSearchCV(estimator=clf, param_grid=param_grid, 
                            cv=5, verbose=True)
    grid_search.fit(X_train, y_train)

    print("best accuracy", grid_search.best_score_)
    print(grid_search.best_estimator_)

    from sklearn.tree import plot_tree
    import matplotlib.pyplot as plt
    
    tree_clf = grid_search.best_estimator_

    plt.figure(figsize=(18, 15))
    plot_tree(tree_clf, filled=True, feature_names=feature_names,
            class_names=classification_labels)
    plt.show()

if train_model:

    classification_labels = [member.name for member in ExhaleType]
    train(X_classify, y_classify, classification_labels, list(breathing_state.features.keys()), "exhale_classification")

