import cv2
import os.path
import numpy as np
import argparse
from enum import Enum
from scipy.stats import linregress
import math
import joblib
import onnxruntime as rt

class SegmentedThreshold():
    def __init__(self, image, parent=None):
        self.image = image
        # The final mask should originally be a copy of the original image, but then it will get whittled down to possibly all zeroes, depending
        self.final_mask = image.copy()
        self.parent = parent # The "parent" SegmentedThreshold, which is the SegmentedThreshold for the threshold 0.5C lower
        self.non_zeros = cv2.countNonZero(image)
        
        # Maps: child_label_id -> parent_label_id
        self.child_to_parent_map = {}
        self.num_labels, self.labels, self.stats, self.centroids = cv2.connectedComponentsWithStats(
            self.image, 
            connectivity=8, 
            ltype=cv2.CV_32S
        )
        #print("num labels", self.num_labels)
        self.final_labels = self.labels.copy()
        self.labels_by_area = np.zeros_like(self.image)

        # If we have a parent threshold image, find the parent labels
        if parent is None:
            self.lineage = []
            return

        # Loop through each CHILD label (skip 0, which is background)
        for child_id in range(1, self.num_labels):
            for parent_id in range(1, parent.num_labels):
                if self.is_area_subset(self.labels, child_id, parent.labels, parent_id):
                    # Found the lower-temperature encompassing component
                    self.child_to_parent_map[child_id] = parent_id
                    break  # A child can only have one direct parent, so stop searching
                    

    def get_indices_sorted_by_area(self):
        """ Indices sorted by area (largest to smallest) """
        return np.argsort(self.stats[1:, cv2.CC_STAT_AREA])[::-1] + 1

    def is_area_subset(self, labels_a, label_id_a, labels_b, label_id_b):
        # 2. Create boolean masks for the specific labels
        mask_a = (labels_a == label_id_a)
        mask_b = (labels_b == label_id_b)

        # 3. Check if mask_a is a subset of mask_b
        # This verifies that everywhere mask_a is True, mask_b is also True
        is_subset = np.all(mask_b[mask_a])

        return is_subset

    def get_label_lineage(self, label_id):
        """ 
        Recursive method to trace the lineage of a label up to the root parent.
        Returns a list of tuples: [(current_level_label), (parent_level_label), ...]
        """
        # Base Case 1: The label ID requested doesn't exist at this level
        if label_id not in self.child_to_parent_map:
            # If there is no parent image layer at all, this is the root base
            if self.parent is None:
                return [label_id]
            # If there IS a parent layer but this label isn't mapped, it's an isolated peak start
            return [label_id]
        
        # Recursive Case: Get the immediate parent ID
        parent_id = self.child_to_parent_map[label_id]
        
        # Ask the parent layer to recursively fetch its lineage, and append it
        return [label_id] + self.parent.get_label_lineage(parent_id)

class ExhaleType(Enum):
    NONE = 0
    GALE = 1
    WAFT = 2

class DirectionType(Enum):
    NONE = 0
    LEFT = 1
    CENTER = 2
    RIGHT = 3

class MatFeatures():
    def __init__(self, name, data, mask):
        self.name = name
        self.non_zero = cv2.countNonZero(mask)
        if self.non_zero == 0:
            self.min = 0
            self.max = 0
            self.std = 0
            self.range = 0
            self.midrange = 0
            self.mean = 0
            self.median = 0
            self.iqr = 0
            self.upper = 0
            self.lower = 0
            self.iqr_max_diff = 0
            self.iqr_min_diff = 0
            #self.increasing_area = 0
            #self.decreasing_area = 0
            #self.increasing_mean_temp = 0
            #self.decreasing_mean_temp = 0
            self.q1 = 0
            self.q3 = 0
            return
        data_m = data[np.where(mask==255)]
        self.min = np.min(data_m)
        # Active pixels threshold (1.0 degree above baseline/ambient)
        #self.increasing_area = np.count_nonzero(data_m > 1.0)/self.non_zero
        #self.decreasing_area = np.count_nonzero(data_m < -0.5)/self.non_zero
        #if self.increasing_area == 0:
        #    self.increasing_mean_temp = 0
        #else:
        #    self.increasing_mean_temp = np.mean(data_m[data_m > 1.0])
        #if self.decreasing_area == 0:
        #    self.decreasing_mean_temp = 0
        #else:
        #    self.decreasing_mean_temp = np.mean(data_m[data_m < -0.5])
        self.max = np.max(data_m)
        self.std = np.std(data_m)
        self.range = abs(self.max - self.min)
        self.midrange = (self.max + self.min)#/2.0
        self.mean = np.mean(data_m)
        self.q1, self.median, self.q3 = np.percentile(data_m, [25, 50, 75])
        self.iqr = self.q3 - self.q1
        self.upper = self.q3 + 1.5*self.iqr#self.mean + self.std*3#q3 + 1.5*self.iqr
        self.lower = self.q1 - 1.5*self.iqr#self.mean - self.std*3#q1 - 1.5*self.iqr
        self.iqr_max_diff = self.upper - self.max #max
        self.iqr_min_diff = self.lower - self.min
  

    def get_dictionary(self):
        results = {}
        results[self.name+'_min'] = self.min
        results[self.name+'_max'] = self.max
        results[self.name+'_std'] = self.std
        results[self.name+'_range'] = self.range
        results[self.name+'_midrange'] = self.midrange
        results[self.name+'_mean'] = self.mean
        results[self.name+'_non_zero'] = self.non_zero
        #results[self.name+'_increasing_area'] = self.increasing_area
        #results[self.name+'_decreasing_area'] = self.decreasing_area
        #results[self.name+'_increasing_mean_temp'] = self.increasing_mean_temp
        #results[self.name+'_decreasing_mean_temp'] = self.decreasing_mean_temp
        results[self.name+'_iqr'] = self.iqr
        results[self.name+'_median'] = self.median
        results[self.name+'_upper'] = self.upper
        results[self.name+'_lower'] = self.lower
        results[self.name+'_iqr_min_diff'] = self.iqr_min_diff
        results[self.name+'_iqr_max_diff'] = self.iqr_max_diff
        results[self.name+'_q3'] = self.q3
        return results

class BreathingState():
    """
    Keeps track of the breathing state of the individual.
    """
    EXHALE_MIN_TIME = 1.0               # Exhales should be this many seconds or longer
    EXHALE_TIMEOUT = 7                  # Exhales time out after this many seconds
    __exhaling = False                  # Whether user is exhaling
    __exhale_type = ExhaleType.NONE     # Type of exhale
    __direction = DirectionType.NONE    # Gale direction
    __respiratory_rate = 0              # Respiratory rate
    __exhale_start_time = 0             # Most recent exhale start
    __exhale_end_time = 0               # Most recent exhale end

    def __init__(self):
        self.peak_temp = 0
        self.peak_area = 0
    
    @property
    def exhaling(self):
        return self.__exhaling
    
    @property
    def exhale_type(self):
        return self.__exhale_type
    
    @property
    def direction(self):
        return self.__direction

    @property
    def start_time(self):
        return self.__exhale_start_time
    
    @property
    def respiratory_rate(self):
        return self.__respiratory_rate
    
    def start_exhale(self, timestamp):
        """ Start the exhale, calculate respiratory rate. """
        if self.__exhaling:
            print("Already exhaling")
            return

        # Save timestamps, calculate respiratory rate
        self.__exhaling = True
        if self.__exhale_start_time is not None:
            # Get the elapsed time
            seconds = timestamp - self.__exhale_start_time
            # Calculate and save the respiratory rate in breaths/min
            self.__respiratory_rate = 60/seconds
        self.__exhale_start_time = timestamp
        self.peak_area = 0
        self.peak_temp = 0

    def set_direction(self, direction):
        self.__direction = direction
    
    def set_exhale_type(self, exhale_type):
        self.__exhale_type = exhale_type
    
    def end_exhale(self, timestamp):
        """ End the exhale, calculate respiratory rate. """
        if not self.__exhaling:
            print("Not exhaling, can't end")
            return
        
        if self.__exhale_end_time is not None:
            # Get the elapsed time
            seconds = timestamp - self.__exhale_end_time
            # Calculate and save the respiratory rate in breaths/min
            self.__respiratory_rate = 60/seconds
        self.__exhale_end_time = timestamp
        self.__exhale_type = ExhaleType.NONE
        self.__exhaling = False
        self.__direction = DirectionType.NONE

    def reset(self):
        self.__exhale_type = ExhaleType.NONE
        self.__exhaling = False
        self.__direction = DirectionType.NONE
        self.__respiratory_rate = 0 
        self.__exhale_start_time = 0
        self.__exhale_end_time = None

    def is_exhale_timeout(self, timestamp):
        if not self.__exhaling:
            return False
        return timestamp - self.__exhale_start_time > self.EXHALE_TIMEOUT

    def can_check_for_end(self, timestamp):
        if not self.__exhaling:
            return False
        return timestamp - self.__exhale_start_time > self.EXHALE_MIN_TIME

    def can_switch(self, timestamp):
        if self.__exhaling:
            return timestamp - self.__exhale_start_time > self.EXHALE_MIN_TIME
        else:
            if self.__exhale_end_time is None:
                return True
            return timestamp - self.__exhale_end_time > self.EXHALE_MIN_TIME


class TTMI:
    """
    Extracts breathing data from thermal frames and tracking breathing state. 
    """

    EXHALE_START_THRESHOLD = 2.0#1.5 # All exhale events (gale/waft) should trigger this

    # Ending threshold should change based on the max value maybe? But generally this is the breakdown
    THRESHOLDS = {ExhaleType.NONE: -0.125, ExhaleType.GALE: -0.25, ExhaleType.WAFT: -0.5}
    EXHALE_END_THRESHOLD = -.25#THRESHOLDS[ExhaleType.NONE]
    WARMUP = 3.0
    GALE_THRESHOLD = -0.25
    WAFT_THRESHOLD = 2.0
    GALE_LEFT_X = 130
    GALE_RIGHT_X = 190
    RADIUS = 130 #140
    IMAGE_SIZE = (320, 240)
    Y_OFFSET = int((IMAGE_SIZE[0] - IMAGE_SIZE[1])/2)
    HISTORY_SECONDS = 0.5
    LONG_HISTORY_SECONDS = 10
    #MIN_ID_DELAY = 0.1
    MAX_ID_DELAY = 0.5# The maximum amount of time from the start of an exhale that an identification can take place
    FPS = 27
    #WARMUP = 2 # Number of seconds to warm up before beginning detection

    def __init__(self, classify=True):
        self._subscribers = {}
        self.orig = None
        self.classify = classify

        # Generated mask
        self.mask = np.zeros((self.IMAGE_SIZE[1], self.IMAGE_SIZE[0]), dtype=np.uint8)
        cv2.circle(self.mask, (int(self.IMAGE_SIZE[0]/2), int(self.IMAGE_SIZE[1]/2)), self.RADIUS, 255, thickness=-1)
        self.valid_pixels = cv2.countNonZero(self.mask)

        # Mask used when calculating magnitude
        self.mag_mask = np.zeros((self.IMAGE_SIZE[1], self.IMAGE_SIZE[0]), dtype=np.uint8)
        cv2.circle(self.mag_mask, (int(self.IMAGE_SIZE[0]/2), int(self.IMAGE_SIZE[1]/2)), int(self.RADIUS*0.9), 255, thickness=-1)

        self.state = BreathingState()

        self.warmup_elapsed = False

        # Images
        self.data = None
        self.diff = None
        self.diff2 = None
        self.long_moving_average = None
        self.moving_average = None
        self.prev_event_avg = None
        self.diff_event = None

        # Masked data
        self.data_m = None
        self.diff_m = None
        self.diff_event_m = None
        
        self._initialized = False
        self.current_timestamp = 0
        
        self.alpha = 1/(self.HISTORY_SECONDS*self.FPS)
        self.long_alpha = 1/(self.LONG_HISTORY_SECONDS*self.FPS)
        self.mask_pixels = cv2.countNonZero(self.mask)


        # Mask of increasing pixels
        self.increase_mask_e = np.zeros_like(self.mask)
        self.increase_mask = np.zeros_like(self.mask)
        self.decrease_mask = np.zeros_like(self.mask)
        self.max_increase_e = 0
        self.classified = False

        # Initialize runtime session
        self.session = rt.InferenceSession("exhale_classification.onnx", providers=["CPUExecutionProvider"])

        # Fetch input/output layer tracking names
        self.input_name = self.session.get_inputs()[0].name
        self.label_name = self.session.get_outputs()[0].name
        self.prob_name = self.session.get_outputs()[1].name


        # Load the model back at a later time
        self.exhale_classification_model = joblib.load('exhale_classification.joblib')
        #self.exhale_event_model = joblib.load('exhale_event.joblib')

        self.gesture_detected = False

        #self.kernel = np.ones((15, 15), np.uint8)
        self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15,15))

        self.max_thresh_index = 0
        self.max_area = 0

        self.segmented_thresholds = []

        self.possible_gesture = ExhaleType.NONE
        

    def subscribe(self, event_name, callback):
        """
        Allows an external function to subscribe to an event.

        Args:
            event_name (str): Name of event.
            callback (function): Function to call when event raised.
        """
        if event_name not in self._subscribers:
            self._subscribers[event_name] = []
        self._subscribers[event_name].append(callback)
        print(f"'{callback.__name__}' subscribed to '{event_name}'")

    def unsubscribe(self, event_name, callback):
        """
        Allows an external function to unsubscribe from an event.

        Args:
            event_name (str): Name of event.
            callback (function): Function to call when event raised.
        """
        if event_name in self._subscribers and callback in self._subscribers[event_name]:
            self._subscribers[event_name].remove(callback)
            print(f"'{callback.__name__}' unsubscribed from '{event_name}'")

    def _notify(self, event_name, *args, **kwargs):
        """
        Internal method to notify all registered subscribers for an event.
        """
        if event_name in self._subscribers:
            for callback in self._subscribers[event_name]:
                callback(*args, **kwargs)

    def mask_data(self, data):
        """
        Masks the data.

        Args:
            data (np.array): Thermal data
        """
        # Mask the image
        result = cv2.bitwise_and(data, data, mask=self.mask)

        return result

    def normalize_data(self, data):
        """
        Normalizes the data by subtracting the minimum thermal value.

        Args:
            data (np.array): Thermal data
        """
        # Subtract the min value of the non-masked pixels in the image
        result = data - np.min(data[np.where(self.mask==255)])
        result[result<0] = 0

        return result

    def reset(self):
        """ Resets breathing state. """
        self.state.reset()
        self.classified = False
        self.gesture_detected = False
        #self._reset_event_features()
        #self._reset_diff_features()
        #self._reset_data_features()


    '''def _reset_event_features(self):
        #for k in self.diff_features_exhale.keys():
        #    self.diff_features_exhale[k] = 0
        self.diff_features_exhale = self.__diff_features_default.copy()

    def _reset_diff_features(self):
        for k in self.diff_features.keys():
            self.diff_features[k] = 0

    def _reset_data_features(self):
        for k in self.data_features.keys():
            self.data_features[k] = 0'''

    def thresh(self, image, temp, kernel):
        _, thresh = cv2.threshold(image, temp, 255, cv2.THRESH_BINARY)
        thresh = cv2.dilate(thresh, kernel, iterations=1)
        thresh = cv2.erode(thresh, kernel, iterations=1)
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=2)
        return thresh.astype(np.uint8)

    
    def is_subset(self, mask1, mask2):
        """
        Returns true if mask1 is a subset of mask2.
        """
        not_mask2 = cv2.bitwise_not(mask2)
        overlap = cv2.bitwise_and(mask1, not_mask2)

        # If the count of non-zero pixels in the overlap is 0, mask1 is a subset
        is_subset = cv2.countNonZero(overlap) == 0
        return is_subset



    def get_center(self, thresh):
        white_pixels = np.argwhere(thresh == 255)

        if len(white_pixels) > 0:
            # Calculate the mean of the y (row) and x (col) coordinates
            center_y, center_x = white_pixels.mean(axis=0)
            std_y, std_x = white_pixels.std(axis=0)
            
            # Convert to integers for pixel indexing
            center = (int(center_x), int(center_y))
            std = (std_x, std_y)
            return center, std
        return None, None
    
    def on_new_frame(self, data, timestamp, train=False, ground_truth_exhaling=False, ground_truth_class=ExhaleType.NONE):
        """
        Runs TTMI algorithm on new data.

        Args:
            data (np.array): Thermal data
            data (np.array): Timestamp of the data
        """

        features = []
       
        self.current_timestamp = timestamp

        # Wait for 3 seconds before detecting exhales to avoid early NUC events
        if not self.warmup_elapsed:
            if self.current_timestamp > self.WARMUP:
                self.warmup_elapsed = True

        data = cv2.medianBlur(data, 5)

        self.orig = data
        self.orig_m = self.orig[self.mask == 255]

        # Mask the data to remove any background thermal data
        self.masked_orig = self.mask_data(data)

        # Normalize the data to remove artifacts from NUCs
        self.data = self.normalize_data(self.masked_orig)

        # Get the masked values
        self.data_m = self.data[np.where(self.mask==255)]

        data_features = MatFeatures('data', self.data, self.mask)

        # Make sure the moving average image has been initialized
        if not self._initialized:
            self.moving_average = self.data.copy()
            self.diff = self.data.copy()
            self.diff2 = self.data.copy()
            self.long_moving_average = self.data.copy()
            self.prev_event_avg = self.data.copy()
            self.diff_m = np.zeros_like(self.data_m)
            self.diff_event = np.zeros_like(self.data)
            self.diff_event_m = self.data_m.copy()
            self.diff_inhale_mag_thresh = self.data.copy()
            self._initialized = True

        prev_diff = self.diff.copy()

        # Difference between current frame and the past 1 second of data (moving average)
        self.diff = self.data-self.moving_average

        # 2nd derivative
        self.diff2 = self.diff - prev_diff

        self.diff_long = self.data-self.long_moving_average
        self.diff[self.mask==0] = 0
        self.diff_m = self.diff[np.where(self.mask==255)]
        #self.diff_small_m = self.diff[np.where(self.mag_mask==255)]



        # Increasing and decreasing mask
        self.increase_mask = np.zeros_like(self.mask)
        #self.increase_mask[self.diff > 0.5] = 255
        self.increase_mask[self.diff > 1.0] = 255
        self.decrease_mask = np.zeros_like(self.mask)
        #self.decrease_mask[self.diff < -0.25] = 255
        self.decrease_mask[self.diff < -0.5] = 255

        increase_features = MatFeatures("increase", self.diff, self.increase_mask)
        decrease_features = MatFeatures("decrease", self.diff, self.decrease_mask)
        

        increase_pix_d = cv2.countNonZero(self.increase_mask)/self.mask_pixels
        decrease_pix_d = cv2.countNonZero(self.decrease_mask)/self.mask_pixels


        '''if cv2.countNonZero(self.increase_mask) > 0:
            median_increasing = np.median(self.diff[self.increase_mask > 0])
        else:
            median_increasing = 0

        if cv2.countNonZero(self.decrease_mask) > 0:
            median_decreasing = np.median(self.diff[self.decrease_mask > 0])
        else:
            median_decreasing = 0'''

        decrease_signal =  abs(decrease_features.mean)*decrease_pix_d
        increase_signal =  abs(increase_features.mean)*increase_pix_d
        signal = {"decrease": decrease_signal, "increase": increase_signal}

        diff_features = MatFeatures('diff', self.diff, self.mask)
        diff2_features = MatFeatures('diff2', self.diff2, self.mask)

        midrange_range_max = diff_features.midrange*diff_features.range*diff_features.max
        midrange_range_min = diff_features.midrange*diff_features.range*diff_features.min

        # Features for difference image (current - moving average with min removed and masked)
        self.diff_event = self.data - self.prev_event_avg

        self.segmented_thresholds = []

        if self.state.exhaling:
            for i in range(6):
               
                # Thresholds self.diff_event at progressively higher temperatures in half degree iterations
                # 0.5, 1, 1.5, 2, 2.5, 3
                t = self.thresh(self.diff_event, (i+1)/2.0, self.kernel)

                n = cv2.countNonZero(t)

                # If we have no white pixels, don't add this threshold image
                if n == 0:
                    break
                
                else:
                    parent = None
                    if len(self.segmented_thresholds) > 0:
                        parent=self.segmented_thresholds[-1]
                    self.segmented_thresholds.append(SegmentedThreshold(t, parent))           

        # This is the valid data within the mask
        self.diff_event_m = self.diff_event[self.mask==255]
        
        # Zero out data that didn't increase above 1 C
        self.increase_mask_e = np.zeros_like(self.mask)
        self.increase_mask_e[self.diff_event > 1.0] = 255
        self.decrease_mask_e = np.zeros_like(self.mask)
        self.decrease_mask_e[self.diff_event < -0.5] = 255
        self.diff_inhale_thresh_m = self.diff_event[self.increase_mask_e > 1.0]

        increase_exhale_features = MatFeatures("increase_exhale", self.diff_event, self.increase_mask_e)
        increase_exhale_features.non_zero = increase_exhale_features.non_zero/self.valid_pixels
        decrease_exhale_features = MatFeatures("decrease_exhale", self.diff_event, self.decrease_mask_e)

        self.diff_inhale_mag_thresh = self.diff_event.copy()
        self.diff_inhale_mag_thresh[self.increase_mask_e < 1.0] = 0
        self.diff_inhale_mag_thresh[self.mag_mask == 0] = 0

        # Calculate magnitude, angle
        gx = cv2.Sobel(self.diff_event, cv2.CV_64F, 1, 0, ksize=3)
        gy = cv2.Sobel(self.diff_event, cv2.CV_64F, 0, 1, ksize=3)

        # mag contains strength, angle contains the direction
        self.mag, self.angle = cv2.cartToPolar(gx, gy, angleInDegrees=True)

        self.diff_features_exhale = MatFeatures('diff_event', self.diff_event, self.mask)
        diff_features_exhale_mag = MatFeatures('mag', self.mag, self.mag_mask)
        diff_features_exhale_angle = MatFeatures('angle', self.angle, self.mag_mask)
        self.live_density_ratio = 0

        # Make sure it's not too soon after start (requires 3 second warmup) and not too soon after the end of the last event
        if self.warmup_elapsed and self.state.can_switch(timestamp):

            if not self.state.exhaling:
                #if len(self.thresh_images) >= 2:
                #    self.start_exhale(timestamp)
                increasing_area = increase_features.non_zero/diff_features.non_zero
                if diff_features.midrange > 0.25 and diff_features.max > 0.5 and increasing_area > 0.0:
                    self.start_exhale(timestamp)

            else:
                #if len(self.thresh_images) < self.max_thresh_index - 2:
                #    self.end_exhale(timestamp)
                if self.classified:
                    decreasing_area = decrease_features.non_zero/diff_features.non_zero
                    if self.state.exhale_type == ExhaleType.WAFT and decreasing_area > 0.5:
                        print("ENDED WAFT BY DECREASED AREA")
                        self.end_exhale(timestamp)
                    #diff_features.decreasing_area
                    elif self.state.exhale_type == ExhaleType.NONE and decreasing_area > 0.1:
                        print("ENDED NONE BY DECREASED AREA")
                        self.end_exhale(timestamp)
                    elif self.state.exhale_type == ExhaleType.GALE and decreasing_area > 0.05:#and diff_features_exhale.increasing_area < 0.01:
                        print("ENDED GALE BY DECREASED AREA")
                        self.end_exhale(timestamp)
                    elif increase_exhale_features.non_zero < self.max_increase_e*0.25:
                        print("ENDED BY DECREASE IN INCREASING PIXELS")
                        self.end_exhale(timestamp)
                    #if diff_features.decreasing_area > threshval:
                    #    print("ENDED BY DECREASING AREA")
                    #    self.end_exhale(timestamp)
                    elif self.state.is_exhale_timeout(timestamp):
                        print("ENDED BY TIMEOUT")
                        self.end_exhale(timestamp)

        # Calculate the moving average with a small weight
        self.moving_average = cv2.accumulateWeighted(
                                    self.data, 
                                    self.moving_average, 
                                    self.alpha)
        self.long_moving_average = cv2.accumulateWeighted(
            self.data,
            self.long_moving_average,
            self.long_alpha)

        #self.features = data_features.get_dictionary() | diff_features.get_dictionary() | diff_features_exhale.get_dictionary() | diff_features_exhale_mag.get_dictionary() | diff_features_exhale_angle.get_dictionary() | increase_features.get_dictionary() | decrease_features.get_dictionary()
        self.features = data_features.get_dictionary() | diff_features.get_dictionary() | self.diff_features_exhale.get_dictionary() | diff_features_exhale_mag.get_dictionary() | diff_features_exhale_angle.get_dictionary() | increase_exhale_features.get_dictionary() | decrease_exhale_features.get_dictionary() | signal | diff2_features.get_dictionary() | decrease_features.get_dictionary()

        # End early if we're still in the warmup period
        if not self.warmup_elapsed:
            return

        if self.state.exhaling:
            self.max_increase_e = max(self.max_increase_e, increase_exhale_features.non_zero)

        # If we're exhaling, let's classify the exhale
        if self.state.exhaling and self.classify:

            if not self.classified:
                #print(self.diff_features_exhale.max - self.diff_features_exhale.upper)
                #if self.can_classify():
                if self.is_nose():
                    print("NOSE DETECTED")
                    #self.classified = True

                elif self.is_waft():
                    #print("IT'S A WAFT")
                    self.change_exhale_type(ExhaleType.WAFT)
                    self.classified = True
                    #self.possible_gesture = ExhaleType.WAFT

                elif self.is_gale_by_layers():
                    #print("IT'S A GALE")
                    #self.change_exhale_type(ExhaleType.GALE)
                    #self.classified = True
                    self.possible_gesture = ExhaleType.GALE

                if not self.classified and self.possible_gesture == ExhaleType.GALE and self.count >= 5:
                    self.change_exhale_type(ExhaleType.GALE)
                    self.classified = True

            # Allow up to 14 frames to classify
            if self.count < 14 and not self.classified:
                self.count += 1

            # Must classify by the 14th frame
            elif self.count >= 14:
                
                if not self.classified:
                    self.classified = True
                self.count = 0

    def is_nose(self):
        """ Nose exhales have 2 distinct areas usually. The centroids of these 2 areas are to the left and right of center, and below the vertical center of the image.
        They should also be somewhat similar in size. """

        # Iterate throught the segmented thresholds backwards
        for i in reversed(self.segmented_thresholds):

            # If this frame is a nostril signature, there will be 3 labels: background, left nostril, and right nostril
            if i.num_labels == 3:
                left_nostril = False
                left_center = None
                right_nostril = False
                right_center = None
                for cidx in range(1, len(i.centroids)):
                    c = i.centroids[cidx]

                    # Nose signatures are pretty consistent in location since we can't move them around like our mouth.
                    # They appear at the bottom of the frame on either side of the active area. We can filter based on this info.

                    # A left nostril signature will have a centroid that is less than the middle in the x direction, and greater than 70% in the y direciton.
                    if c[0] < self.IMAGE_SIZE[0]/2 and c[1] > self.IMAGE_SIZE[1]/2:
                        left_nostril = True
                        left_center = c
                    # Same as the left nostril, but to the right
                    if c[0] > self.IMAGE_SIZE[0]/2 and c[1] > self.IMAGE_SIZE[1]/2:
                        right_nostril = True
                        right_center = c

                # Did we identify exhale signatures from both the left and right nostril?
                if left_nostril and right_nostril:

                    # Make sure the vertical distance between the left and right heat signatures is less than 15 pixels
                    if abs(right_center[1] - left_center[1]) < 15:
                        return True
                    
        return False

    def is_waft(self):
        """ 
        Waft exhales flood the sensor with a wide area heat. Look for layers starting at the base that have a wide swath of area.

        Parameters that could be tuned for calibration: the flooding percentage (>50% default), and how many layers to require (3 default). 
        """
        waft_layers = 0

        # A waft is essentially a flooding of the medium. We want to check for significant heat areas in the layers
        for i in self.segmented_thresholds:

            # Wafts tend to flood the sensor from the bottom up
            if self._layer_flooding(i):
                waft_layers += 1
            else:
                return False

            # If we get to the point of 3 layers that have over 50% area heat, that's pretty clearly a waft
            if waft_layers >= 3:
                return True

        return False

    def _layer_flooding(self, layer):
         """ A layer floods the sensor if it takes over 50% of the area of the sensor.""" 
         return layer.non_zeros/self.mask_pixels > 0.5

    def is_gale_by_stats(self):
        print(self.diff_features_exhale.max - self.diff_features_exhale.upper)
        return self.diff_features_exhale.max - self.diff_features_exhale.upper > 1.0

    def is_gale_by_layers(self):
        """ Gale exhales may look different depending on the exhale speed (gales can be quite variable). 
        However, in general, gales are more of a pinpoint rise in temperature."""
        gale_layers = 0

        # We can knock out non-candidates pretty immediately using statistics
        # For gales, the max value is generally much higher than the IQR upper bound.
        if self.diff_features_exhale.max - self.diff_features_exhale.upper < 0.5:
            return False
        
        if len(self.segmented_thresholds) == 0:
            return False


        for tidx, threshold in reversed(list(enumerate(self.segmented_thresholds))):
            
            if threshold.parent == None:
                break
            # For each area, get the lineage. How deep is the lineage?
            for i in range(1, threshold.num_labels):
                gale_layers = 0
                # Get the parents of this hot spot
                lineage = threshold.get_label_lineage(i)

                # We want to have at least 3 layers to process
                if len(lineage) < 3:
                    continue

                for j in range(1, len(lineage)):
                    threshold_p = self.segmented_thresholds[tidx-j]
                    centroid = threshold.centroids[i]
                    centroid_p = threshold_p.centroids[lineage[j]]
                    area = threshold.stats[i, cv2.CC_STAT_AREA]
                    area_p = threshold_p.stats[lineage[j], cv2.CC_STAT_AREA]
                    if area/self.mask_pixels < 0.1 and area_p/self.mask_pixels < 0.5:
                        if math.dist(centroid, centroid_p) < 20:
                            gale_layers += 1
                            if gale_layers >= 2:
                                return True
        return False


    def can_classify(self):

        if self.count < 3:
            print("not enough frames...")
            return False

        # We need at least 2 heat layers to classify. Anything less can't be classified as a gesture
        layers = len(self.segmented_thresholds)
        if layers < 2:
            print("not enough heat layers...")
            return False

        # We are looking for hot spots in the top layer. Let's ignore anything with more than 2 areas
        # Get the highest layer
        st = self.segmented_thresholds[-1]
        if st.num_labels > 2:
            print("too many hot spots")
            return False
        # If we get here, assume we can try to classify the exhale
        return True

    def start_exhale(self, timestamp):
        self.prev_event_avg = self.moving_average.copy()
        self.state.start_exhale(timestamp)
        self._notify("exhale_start")
        self.max_increase_e = 0
        self.live_density_ratio = 0
        self.count = 0

    def end_exhale(self, timestamp):
        self.state.end_exhale(timestamp)
        self._notify("exhale_end", self.state.exhale_type)#, self.state.direction)
        self.classified = False
        self.gesture_detected = False
        self.max_thresh_index = 0
        self.max_area = 0
        self.possible_gesture = ExhaleType.NONE
        
    def change_exhale_type(self,exhale_type):
        old_type = self.state.exhale_type
        self.state.set_exhale_type(exhale_type)
        #self.EXHALE_END_THRESHOLD = self.THRESHOLDS[exhale_type]
        self._notify("exhale_type", old_type, exhale_type)

def parse_args():
    parser = argparse.ArgumentParser(description="Thermal breathing analysis")
    parser.add_argument('filename')
    return parser.parse_args()

''' Gets and thresholds mask for the images. '''
def get_mask(filename):
    mask = cv2.imread(filename, 0)
    _ret, mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
    return mask


''' Ensures filename ends with the right extenion and exists.'''
def check_filename(filename):
    if not filename.endswith(".npz"):
        print("Invalid file extension, exiting.")
        return False
    if not os.path.isfile(filename):
        print("This file does not exist")
        return False
    return True

def get_all_npz(directory_path): 
    try:
        # Get all entries (files and directories) in the specified path
        entries = os.listdir(directory_path)
        
        # Filter out only the files
        files = [entry for entry in entries if os.path.isfile(os.path.join(directory_path, entry))]
        files = [entry for entry in files if entry.endswith('.npz')]
        return files
    except FileNotFoundError:
        print(f"Error: Directory not found at '{directory_path}'")
        return []
    except Exception as e:
        print(f"An error occurred: {e}")
        return []

''' Finds indices in a list that meet a specific condition. '''
def find_indices(list_obj, condition):
    return [index for index, element in enumerate(list_obj) if condition(element)]

''' Scales an image between a min and max temperature. '''
def scale_image(image, min_temp, max_temp):

    img = image.copy()
    # Clip data above/below our target range
    img[img < min_temp] = min_temp
    img[img > max_temp] = max_temp

    # Scale the image to the range [0, 1]
    scaled_image = (img - min_temp) / (max_temp - min_temp)

    # Scale the image to the desired range [min_value, max_value]
    scaled_image = scaled_image * 255

    # Turn data into 8-bit integers
    scaled_image = scaled_image.astype(np.uint8)
    return scaled_image


''' Loads data '''
def load_data(filename):
    print(f"Loading data from {filename}")
    # Load the data
    data = np.load(filename)
    frames = data["frames"]
    timestamps = data["timestamps"]
    timestamps -= timestamps[0]     # Subtract the intital time stamp from all timestamps, converting to relative time

    exhaling_data = None
    if "exhaling" in data:
        exhaling_data = data["exhaling"]
        
    # Make sure the timestamps and frames are the same length
    if len(timestamps) > len(frames):
        timestamps = timestamps[:len(frames)]

    # Trim exhaling if needed
    if exhaling_data is not None:
        if len(exhaling_data) > len(frames):
            exhaling_data = exhaling_data[:len(frames)]

    return frames, timestamps, exhaling_data

def get_respiratory_rate(data, timestamps, sampling_period, fps, min_rr=4, max_rr=30):
    """
        Returns respiratory rate of data.

        Args:
            data (np.array): Array of float data
            timestamps (np.array): Array of timestamps
            sampling_period (int): The length of the sample in seconds
            fps (int): Frames per second of the data
            min_rr (float): Minimum respiratory rate for filtering
            max_rr (float): Maximum respiratory rate for filtering
        
        Returns:
            (float) Respiratory rate in breaths/min
        """
    from scipy.signal.windows import hamming
    from scipy.signal import detrend

    # Expected number of frames without NUC events
    N = int(fps*sampling_period)

    # Detrend the data to center it at 0
    data = detrend(data)

    # Data has irregular timestamps. Interpolate data with regular intervals.
    t_new = np.linspace(0, sampling_period, N)
    values = np.interp(t_new, timestamps, data)

    # Get our new time step
    dt = t_new[1] - t_new[0]

    # Filter frequencies to a specific breaths/min range
    f_min, f_max = min_rr/60, max_rr/60

    # Get frequency. Used scipy.fft.next_fast_len to arrive at 25000 value
    fourier_transform = np.fft.rfft(values*hamming(values.size, sym=False), n=25000)

    # Get the magnitude spectrum (amplitude)
    amplitude_spectrum = np.abs(fourier_transform)

    # dt is the sample spacing
    frequencies = np.fft.rfftfreq(25000, dt)

    # Mask the frequency range
    range_mask = (frequencies >= f_min) & (frequencies <= f_max)
    masked_fft = amplitude_spectrum[range_mask]
    masked_freqs = frequencies[range_mask]

    # Find the peak frequency
    if len(masked_fft) > 0:
        return masked_freqs[np.argmax(masked_fft)]
    return None

# Function to generate a BGR lookup table (256x1x3) from a Matplotlib colormap
def get_mpl_colormap(cmap_name):
    import matplotlib.pyplot as plt
    cmap = plt.get_cmap(cmap_name)
    sm = plt.cm.ScalarMappable(cmap=cmap)
    # Generate 256 colors, convert RGBA to BGR, and reshape for OpenCV
    lut = sm.to_rgba(np.linspace(0, 1, 256), bytes=True)[:, 2::-1]
    return lut.reshape(256, 1, 3)
