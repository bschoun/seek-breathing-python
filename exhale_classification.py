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

# Training data is some of the better-aligned data time-wise
train_files = ["data/data_final/calm_mouth1", "data/data_final/calm_mouth2", "data/data_final/calm_mouth3", # Training data
               "data/data_final/calm_mouth4", # Test
               "data/data_final/center_gale1", "data/data_final/center_gale2", "data/data_final/center_gale3", 
                "data/data_final/center_gale4", # GOOD
                "data/data_final/directional_gale1", 
                "data/data_final/directional_gale2", # This one is a bit problematic
                "data/data_final/left_gale1", "data/data_final/left_gale2", "data/data_final/left_gale3",
                
                "data/data_final/nose1", "data/data_final/nose2", "data/data_final/nose3", 
                "data/data_final/nose4", # Not a very clean set of data, leave out when training?
                
                "data/data_final/right_gale1", "data/data_final/right_gale2", "data/data_final/right_gale3", 
                "data/data_final/waft1", "data/data_final/waft2", 
                "data/data_final/waft3", "data/data_final/waft4", 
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

files = [#"data/data_final/calm_mouth1", "data/data_final/calm_mouth2", "data/data_final/calm_mouth3", "data/data_final/calm_mouth4",
         #"data/data_final/nose1", "data/data_final/nose2", "data/data_final/nose3", "data/data_final/nose4",
         "data/data_final/center_gale1", "data/data_final/center_gale2", "data/data_final/center_gale3", "data/data_final/center_gale4", # GOOD
         "data/data_final/directional_gale1", "data/data_final/directional_gale2", # This one is a bit problematic
         "data/data_final/left_gale1", "data/data_final/left_gale2", "data/data_final/left_gale3",
         "data/data_final/right_gale1", "data/data_final/right_gale2", "data/data_final/right_gale3", 
         "data/data_2026-06-21_breathing_strength/human_gale_light_60s_5s",
         "data/data_2026-06-21_breathing_strength/human_gale_medium_60s_5s",
         "data/data_2026-06-21_breathing_strength/human_gale_forceful_60s_5s",
         
         #"data/data_final/waft1", "data/data_final/waft2", "data/data_final/waft3", 
         #"data/data_final/waft4",
        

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

extension = ".npz"

event_labels = {"None": 0,
                "Exhaling": 1}


exhale_type = None
wait_ms = 1

START = 0
END = 1



X_event = []
y_event = []
X_classify = []
y_classify = []


# Use a subset of the dataset to train. This is the higher-quality data
if train_model:
    files = train_files
    classify = False


def extract_circular_fourier_features(img, cx, cy, r, target_size=(128, 128)):
    """
    Extracts Fourier features strictly from a circular ROI,
    applying a radial fade to completely drop background noise.
    """
        
    h, w = img.shape
    
    # 2. Crop to the square bounding box containing the circle
    # Adding padding boundaries to prevent crashing near image edges
    x_start = max(0, cx - r)
    x_end = min(w, cx + r)
    y_start = max(0, cy - r)
    y_end = min(h, cy + r)
    
    img_crop = img[y_start:y_end, x_start:x_end]
    
    # 3. Resize cropped region to a standardized square for fixed feature shapes
    img_resized = cv2.resize(img_crop, target_size, interpolation=cv2.INTER_LINEAR)
    th, tw = target_size
    
    # 4. Generate a 2D Radial Cosine (Hann) Window matching the circle
    # Create normalized grid coordinates ranging from -1.0 to 1.0
    y_grid, x_grid = np.ogrid[-1:1:complex(0, th), -1:1:complex(0, tw)]
    
    # Calculate distance from the center (0.0 at center, 1.0 at edge of circle)
    distance_from_center = np.sqrt(x_grid**2 + y_grid**2)
    
    # Define a smooth radial cosine taper
    # Pixels outside the radius (distance > 1) are forced smoothly to 0
    radial_window = np.where(
        distance_from_center < 1.0,
        0.5 * (1.0 + np.cos(np.pi * distance_from_center)),
        0.0
    )
    
    # 5. Apply the radial circular window to the standardized object
    img_ready = img_resized.astype(np.float32) * radial_window
    
    # 6. Compute DFT
    dft = cv2.dft(img_ready, flags=cv2.DFT_COMPLEX_OUTPUT)
    dft_shift = np.fft.fftshift(dft)
    
    # 7. Extract Magnitude Spectrum
    magnitude = cv2.magnitude(dft_shift[:, :, 0], dft_shift[:, :, 1])
    magnitude_log = np.log(magnitude + 1)
    
    # --- Classification Features ---
    # Scalar properties of the localized circular texture
    return np.mean(magnitude_log), np.std(magnitude_log), np.max(magnitude_log)

# Load the recorded data
for f in files:
    print(f)
    breathing_state = TTMI(classify)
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


    if "gale" in f:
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
        continue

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

        if not initialized:
            frame_labels = list(breathing_state.features.keys())
            for l in frame_labels:
                frame_data[l] = []
            initialized = True

        if train_model:
            # Train on data where we've both detected the start of an exhale and were cued to exhale
            if breathing_state.state.exhaling and exhaling_data[i]:# and timestamps[i] - start <= breathing_state.MAX_ID_DELAY:

                ground_truth_class = exhale_type

                features_all = breathing_state.features
                #features = {k: features_all[k] for k in breathing_state.limited_feature_names}
                
                #feature_values = list(features.values())
                feature_values = list(features_all.values())
                X_classify.append(feature_values)
                y_classify.append(exhale_type)
            '''else:
                features_all = breathing_state.features
                feature_values = list(features_all.values())
                X_classify.append(feature_values)
                y_classify.append(ExhaleType.NONE.value)'''



        feature_values = breathing_state.features
        for l in frame_labels:
            frame_data[l].append(feature_values[l])

        mean_v, std_v, max_v = extract_circular_fourier_features(breathing_state.diff_event, int(320/2), int(240/2), 120, target_size=(240,240))
        mean_energies.append(mean_v)
        std_energies.append(std_v)
        max_energies.append(max_v)
        if show_video:

            '''labels = []
            # Go through each SegmentedThreshold in reverse order
            for j in reversed(breathing_state.segmented_thresholds):
                if len(j.area_labels) > 0:
                    labels.append(j.area_labels)
            print(labels)'''
            scaled = scale_image(breathing_state.diff_event, 0, 4)
            rgb = [scaled.copy(), scaled.copy(), scaled.copy()]
            
            # Colors from coolest (purple) to hottest (red)
            colors = [[1,0,1],[1,0,0], [1,1,0], [0,1,0], [0,1,1], [0,0,1]]

            draw_color = True

            
            if len(breathing_state.segmented_thresholds) > 0:
                
                for index, item in reversed(list(enumerate(breathing_state.segmented_thresholds))):
                    for cidx, c in reversed(list(enumerate(colors[index]))):
                        img = item.image.copy()
                        if index < len(breathing_state.segmented_thresholds) - 1:
                            img = cv2.bitwise_xor(item.image, breathing_state.segmented_thresholds[index+1].image)
                        rgb[cidx][img > 0] *= c
                        #final_mask = item.final_mask
                        #if index < len(breathing_state.segmented_thresholds) - 1:
                        #    final_mask = cv2.bitwise_xor(item.final_mask, breathing_state.segmented_thresholds[index+1].final_mask)
                        #rgb[cidx][final_mask > 0] *= c 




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

            diff_event_color = cv2.merge(rgb)
            cv2.imshow('combined', diff_event_color) 
            

            #display = scale_image(breathing_state.diff_inhale_thresh, 0, 5)
            display = scale_image(breathing_state.data, 0, 10)
            long_moving = scale_image(breathing_state.long_moving_average, 0, 10)
            short_moving = scale_image(breathing_state.moving_average, 0, 10)
            event_moving = scale_image(breathing_state.prev_event_avg, 0, 10)
            d = np.hstack([display, short_moving, long_moving, event_moving])
            cv2.imshow("display", d)

            t1 = scale_image(breathing_state.diff_event, -5, 5)
            ret, t1 = cv2.threshold(t1, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

            _, significant_mask = cv2.threshold(breathing_state.mag, 0.5, 255, cv2.THRESH_BINARY)
            significant_mask = significant_mask.astype(np.uint8)

            thresh_images = []
            
            if breathing_state.state.exhaling:
                for i in breathing_state.segmented_thresholds:
                    thresh_images.append(i.final_mask)
                #thresh_images = breathing_state.thresh_images.copy()

            m = 6-len(thresh_images)
            for i in range(m):
                thresh_images.append(np.zeros_like(breathing_state.mask))

            #thresholds = np.hstack([breathing_state.increase_mask_e, breathing_state.decrease_mask_e, significant_mask])
            thresholds = np.hstack([thresh_images[0], thresh_images[1], thresh_images[2]])
            thresholds2 = np.hstack([thresh_images[3], thresh_images[4], thresh_images[5]])
            thresholds = np.vstack([thresholds, thresholds2])

            
            cv2.imshow('diff2', scale_image(breathing_state.diff2, -5, 5))

            cv2.imshow('thresholds', thresholds)
  
            # 2. Setup the HSV visualization mask
            hsv = np.zeros((breathing_state.mag.shape[0], breathing_state.mag.shape[1], 3), dtype=np.uint8)

            # Set the hue (0-180 for OpenCV) based on the angle
            hsv[..., 0] = breathing_state.angle / 2 

            # Set saturation to maximum
            hsv[..., 1] = 255 

            mag_norm = scale_image(breathing_state.mag, np.min(breathing_state.mag), np.max(breathing_state.mag))
            mag_norm[breathing_state.mag_mask==0] = 0

            hsv[..., 2] = mag_norm

            # 3. Convert HSV to BGR for visualization
            bgr_visualization = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


            # 4. Normalize magnitude to 0-255 for visibility
            magnitude = np.uint8(np.absolute(breathing_state.mag))

            # 5. Find the center using the Weighted Center of Gravity (Centroid)
            # This finds the exact center of mass for the gradient hill
            M = cv2.moments(magnitude)
            if M["m00"] != 0:
                cX = int(M["m10"] / M["m00"])
                cY = int(M["m01"] / M["m00"])
                cv2.circle(bgr_visualization, (cX, cY), 5, (0,255,0), thickness=None, lineType=None, shift=None)
            else:
                cX, cY = 0, 0


            # 4. Show the result using OpenCV
            cv2.imshow('Vector Visualization', bgr_visualization)
            cv2.imshow("mag_norm", mag_norm)

            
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
        
        # Average temperature + 3 stds * area of mask this takes up
        #plt.plot(timestamps, mean_energies, label='mean energy')
        #plt.plot(timestamps, std_energies, label='std energy')
        #plt.plot(timestamps, max_energies, label='max energy')
        #plt.plot(timestamps[1:], np.diff(frame_data['diff_event_increasing_area']), label="area d2")
        #plt.plot(timestamps, np.gradient(frame_data['diff_event_increasing_area']), label="area d22")
        #plt.plot(timestamps, np.array(frame_data['decrease_non_zero'])/np.array(frame_data['diff_non_zero']), label='d')
        #plt.plot(timestamps, np.array(frame_data['increase_exhale_mean']) + np.array(frame_data['decrease_exhale_iqr']), label="turbulence")
        #plt.plot(timestamps, np.array(frame_data['diff_decreasing_mean_temp'])*np.array(frame_data['diff_decreasing_area']), label="decreasing")
        #plt.plot(timestamps, np.array(frame_data['diff_range'])*np.array(frame_data['diff_midrange']), label="range*midrange")
        #plt.plot(timestamps, np.array(frame_data['diff_event_mean'])-np.array(frame_data['diff_event_std']), label="event std-mean")
        #plt.plot(timestamps)
        #plt.plot(timestamps, 1-(np.array(frame_data['increase_exhale_std'])-np.array(frame_data['decrease_exhale_std'])), label="speed")
    
        #plt.plot(timestamps, (np.array(frame_data['diff_mean'])+np.array(frame_data['diff_std'])*3)-np.array(frame_data['diff_max']), label="upper-max")

        plt.xlabel("Time (s)")
        plt.ylabel("Temp (C)")
        plt.title(f)
        #plt.ylim(0, 1)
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

