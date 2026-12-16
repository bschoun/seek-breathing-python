import cv2
import os.path
import numpy as np
import argparse
from enum import Enum
import math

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
            self.q1 = 0
            self.q3 = 0
            return
        data_m = data[np.where(mask==255)]
        self.min = np.min(data_m)
        self.max = np.max(data_m)
        self.std = np.std(data_m)
        self.range = abs(self.max - self.min)
        self.midrange = (self.max + self.min)/2.0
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
    EXHALE_MIN_TIME = 0.5               # Exhales should be this many seconds or longer
    EXHALE_TIMEOUT = 7                  # Exhales time out after this many seconds
    __exhaling = False                  # Whether user is exhaling
    __exhale_type = ExhaleType.NONE     # Type of exhale
    __direction = DirectionType.NONE    # Gale direction
    __respiratory_rate = 0              # Respiratory rate
    __exhale_start_time = 0             # Most recent exhale start
    __exhale_end_time = 0               # Most recent exhale end

    def __init__(self):
        pass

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
    def end_time(self):
        return self.__exhale_end_time
    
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

    def set_direction(self, direction):
        self.__direction = direction
    
    def set_exhale_type(self, exhale_type):
        self.__exhale_type = exhale_type
    
    def end_exhale(self, timestamp):
        """ End the exhale, calculate respiratory rate. """
        if not self.__exhaling:
            print("Not exhaling, can't end")
            return

        # TODO: revisit this calculation later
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
    WARMUP = 2.0
    RADIUS = 130
    IMAGE_SIZE = (320, 240)
    Y_OFFSET = int((IMAGE_SIZE[0] - IMAGE_SIZE[1])/2)
    HISTORY_SECONDS = 1.0#0.5 # Changed from 0.5
    #LONG_HISTORY_SECONDS = 2.0
    #MAX_ID_DELAY = 0.5# The maximum amount of time from the start of an exhale that an identification can take place
    FPS = 27
    INCREASE_MASK_THRESH = 0.5

    def __init__(self):#, classify=True):
        self._subscribers = {}
        self.orig = None
        #self.classify = classify

        # Generated mask
        self.mask = np.zeros((self.IMAGE_SIZE[1], self.IMAGE_SIZE[0]), dtype=np.uint8)
        cv2.circle(self.mask, (int(self.IMAGE_SIZE[0]/2), int(self.IMAGE_SIZE[1]/2)), self.RADIUS, 255, thickness=-1)

        self.state = BreathingState()

        self.warmup_elapsed = False

        # Images
        self.data = None
        self.diff_exhale = None

        # Masked data
        self.data_m = None
        self.diff_m = None
        
        self._initialized = False
        self.current_timestamp = 0
        
        self.alpha = 1/(self.HISTORY_SECONDS*self.FPS)
        #self.long_alpha = 1/(self.LONG_HISTORY_SECONDS*self.FPS)
        self.mask_pixels = cv2.countNonZero(self.mask)

        # Mask of increasing pixels
        self.increase_mask_e = np.zeros_like(self.mask)
        self.decrease_mask_e = np.zeros_like(self.mask)
        self.increase_mask = np.zeros_like(self.mask)
        self.decrease_mask = np.zeros_like(self.mask)
        self.max_increase_e = 0

        #self.kernel = np.ones((15, 15), np.uint8)
        self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15,15))

        #self.segmented_thresholds = []
        self.gale_count = 0

        # Create the MOG2 object. DetectShadows=False is highly recommended for thermal data
        # TODO: Trying a lower threshold of 0.1. Was 0.2
        self.subtractor_exhale = cv2.createBackgroundSubtractorMOG2(history=self.FPS, varThreshold=0.1, detectShadows=False) 
        self.subtractor_moving = cv2.createBackgroundSubtractorMOG2(history=self.FPS, varThreshold=0.1, detectShadows=False) 

        #self.fg_mask = None
        #self.fg_mask_event = None
        self.speed = 0

        #self.exhale_increase_mask = np.zeros_like(self.mask)
        #self.exhale_decrease_mask = np.zeros_like(self.mask)
        self.max_upper = 0
        self.max_area = 0
        self.max_max = 0
        self.max_std = 0
        self.ambient = 0
        self.count = 0
        self.max = 0

        self.prev_median = 0
        self.prev_area = 0
        self.diff_exhale_foreground_features = None
        self.diff_exhale_background_features = None

        self.prev_timestamp = 0

        self.predictions = []
        self.hu_moments_log = np.zeros((7,1), dtype=np.float32)
        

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

    def calculate_cooling_time(self, T_initial, T_ambient, k, tolerance=0.1):
        """
        Calculates time to reach within a fraction (tolerance) of ambient equilibrium.
        T_initial: Starting temperature
        T_ambient: Surrounding environment temperature
        k: Cooling constant (1/time unit)
        tolerance: Fraction of initial difference remaining (e.g., 0.01 for 1%)
        """
        # Target temperature close to equilibrium (e.g., 99% of the way there)
        T_target = T_ambient + 0.01 * (T_initial - T_ambient)

        # Calculate time using rearranged T(t) = Ta + (T0 - Ta) * exp(-t / tau)
        return -k * np.log((T_target - T_ambient) / (T_initial - T_ambient))

        #print(f"Time to reach equilibrium: {t_return:.2f} seconds")

    def mask_data(self, data):
        """
        Masks the data.

        Args:
            data (np.array): Thermal data
        """
        # Mask the image
        result = cv2.bitwise_and(data, data, mask=self.mask)

        return result

    def reset(self):
        """ Resets breathing state. """
        self.state.reset()
        self.classified = False
        self.gesture_detected = False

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

        # Get the ambient temperature from the frame (min of the non-masked area)
        self.ambient = np.min(self.masked_orig[np.where(self.mask==255)])

        # Subtract the min value of the non-masked pixels in the image
        self.data = self.masked_orig - self.ambient

        # Return the masked area to 0
        self.data[self.data<0] = 0

        # Get the masked values
        self.data_m = self.data[np.where(self.mask==255)]

        # Make sure the moving average image has been initialized
        if not self._initialized:
            self.diff_exhale = np.zeros_like(self.data)
            self.diff_m = np.zeros_like(self.data_m)
            self.diff_moving = np.zeros_like(self.data)
            self._initialized = True
            self.foreground_exhale_mask = np.zeros_like(self.mask)
            self.foreground_moving_mask = np.zeros_like(self.mask)
            self.background_exhale_mask = np.zeros_like(self.mask)
        else:

            # Difference between current frame and the past 1 second of data (moving average)
            #if self.subtractor is not None:
            bg = self.subtractor_exhale.getBackgroundImage()
            bg2 = self.subtractor_moving.getBackgroundImage()
            #if bg is not None:
            self.diff_exhale = self.data-bg

            self.diff_moving = self.data - bg2
            #self.diff_moving[self.foreground_moving == 0] = 0

        foreground_diff = self.diff_exhale.copy()
        foreground_diff[self.foreground_exhale_mask == 0] = 0

        # Assume `fg_mask` is your MOG2 foreground mask combined with a thermal intensity threshold
        contours, _ = cv2.findContours(scale_image(foreground_diff, 0, 4), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        self.hu_moments_log = np.zeros((7,1), dtype=np.float32)
        #print(self.hu_moments_log)

        if contours:
            # Find the largest contour corresponding to the breath footprint
            largest_contour = max(contours, key=cv2.contourArea)
            
            # Ensure the area is large enough to be a real exhale (filter out noise)
            if cv2.contourArea(largest_contour)/self.mask_pixels > 0.01:
                # Calculate image moments of the contour
                moments = cv2.moments(largest_contour)
                
                # Calculate Hu Moments
                self.hu_moments = cv2.HuMoments(moments)

                self.hu_moments_log = -np.sign(self.hu_moments) * np.log10(np.abs(self.hu_moments) + 1e-10)
                #print(self.hu_moments_log)


        self.diff_exhale[self.mask==0] = 0
        self.diff_m = self.diff_exhale[np.where(self.mask==255)]

        #self.diff_moving_features = MatFeatures('diff', self.diff_moving, self.mask)

        # Increasing and decreasing mask
        self.increase_mask = np.zeros_like(self.mask)
        self.increase_mask[self.diff_moving > self.INCREASE_MASK_THRESH] = 255
        self.decrease_mask = np.zeros_like(self.mask)
        self.decrease_mask[self.diff_moving < -1*self.INCREASE_MASK_THRESH] = 255

        
        # Zero out data that didn't increase above 1 C
        self.increase_mask_e = np.zeros_like(self.mask)
        self.increase_mask_e[self.diff_exhale > 1.0] = 255
        self.decrease_mask_e = np.zeros_like(self.mask)
        self.decrease_mask_e[self.diff_exhale < 0] = 255

        self.increasing_exhale_area = cv2.countNonZero(self.increase_mask_e)/self.mask_pixels
        #self.decreasing_event_area = cv2.countNonZero(self.decrease_mask_e)/self.mask_pixels


        increasing_area = cv2.countNonZero(self.increase_mask)/self.mask_pixels
        decreasing_area = cv2.countNonZero(self.decrease_mask)/self.mask_pixels
        self.increase_decrease = increasing_area - decreasing_area

        #self.increase_decrease_e = self.increasing_event_area - self.decreasing_event_area
        #increase_features = MatFeatures("increase", self.diff_moving, self.increase_mask)

        self.diff_exhale_features = MatFeatures("diff exhale", self.diff_exhale, self.mask)


        # Make sure it's not too soon after start (requires 3 second warmup) and not too soon after the end of the last event
        if self.warmup_elapsed and self.state.can_switch(timestamp):
            midrange = (np.max(self.diff_moving) + np.min(self.diff_moving)) / 2.0
            if not self.state.exhaling:

                increasing_area = cv2.countNonZero(self.foreground_moving_increasing_mask)/self.mask_pixels
                max_moving = np.max(self.diff_moving)
                
                if midrange > 0.25 and max_moving > 0.5 and increasing_area > 0.0: #midrange was 0.25
                #if self.diff_exhale_foreground_features.mean > 0.5 and self.diff_exhale_foreground_features.std*3 > self.diff_exhale_foreground_features.mean * 0.125 and self.diff_exhale_foreground_features.non_zero/self.mask_pixels > 0.01:
                #if self.diff_exhale_foreground_features.median > 1.0 and self.diff_exhale_foreground_features.median > self.prev_median:
                #if self.diff_exhale_foreground_features.median > 0.5 and self.diff_exhale_foreground_features.median > self.prev_median:# and self.diff_exhale_foreground_features.max > 1.0 and self.diff_exhale_foreground_features.max > self.prev_max:
                    self.start_exhale(timestamp)

            else:
                #if self.classified:
                # TODO: bring this back maybe
                '''if self.state.exhale_type == ExhaleType.WAFT and self.increase_decrease < -0.25:
                    print("ENDED WAFT BY DECREASED AREA")
                    self.end_exhale(timestamp)
                elif self.increase_decrease < -0.033:
                    print("ENDED BY DECREASED AREA")
                    self.end_exhale(timestamp)
                #elif self.diff_exhale_foreground_features.median < 1.0:
                #    print("ENDED BY LOW MEDIAN")
                #    self.end_exhale(timestamp)
                elif self.diff_exhale_foreground_features.median - self.prev_median < -0.5:
                    print("ENDED BY DECREASE IN MEDIAN")
                    self.end_exhale(timestamp)'''
                if midrange < -0.25:
                    print("ENDED BY MIDRANGE")
                    self.end_exhale(timestamp)
                elif self.increasing_exhale_area < self.max_increase_e*0.25:
                    print("ENDED BY DECREASE IN INCREASING PIXELS")
                    self.end_exhale(timestamp)
        

        # Apply the subtractor to update overall background subtraction
        # Separate into a foreground and background mask
        # Change the learning rate based on whether we are inhaling or exhaling. When exhaling, we don't want the subtractor to learn new frames
        learning_rate = -1
        if self.state.exhaling: 
            learning_rate = 0
        self.foreground_exhale_mask = self.subtractor_exhale.apply(self.data, learningRate = learning_rate)

        # Make sure we're not including negative diff values in our foreground
        self.foreground_exhale_mask[self.diff_exhale < 0] = 0


        self.background_exhale_mask = cv2.bitwise_not(self.foreground_exhale_mask)
        self.background_exhale_mask = cv2.bitwise_and(self.background_exhale_mask, self.background_exhale_mask, mask=self.mask)
        self.background_exhale_mask[self.diff_exhale < 0] = 0

        # The moving foreground doesn't turn off the learning rate on exhales
        self.foreground_moving_mask = self.subtractor_moving.apply(self.data)


        # Foreground increasing mask
        self.foreground_moving_increasing_mask = np.zeros_like(self.mask)
        self.foreground_moving_increasing_mask[(self.diff_moving > 0) & (self.foreground_moving_mask> 0)] = 255

        #self.diff_moving_increasing = self.diff_exhale.copy()
        #self.diff_moving_increasing[self.foreground_moving_increasing_mask == 0] = 0


        if self.diff_exhale_foreground_features is not None:
            self.prev_median = self.diff_exhale_foreground_features.median
            self.prev_max = self.diff_exhale_foreground_features.max
            self.prev_area = self.diff_exhale_foreground_features.non_zero/self.mask_pixels
        self.diff_exhale_foreground_features = MatFeatures('diff_foreground_e', self.diff_exhale, self.foreground_exhale_mask)#self.foreground_moving_increasing_mask)#self.foreground_moving_increasing_mask)
        self.diff_exhale_background_features = MatFeatures('diff_backgorund_e', self.diff_exhale, self.background_exhale_mask)
        
        '''self.current_median = self.diff_exhale_foreground_features.median
        next = predict_future_temp(self.current_median, 1, k_cooling=0.1)
        self.predictions.append(next)
        if len(self.predictions) > 27:
            self.predictions.pop(0)
        self.future_median = self.predictions[0]'''
        

        
        #self.diff_moving_foreground_features = MatFeatures('diff_foreground', self.diff_moving, self.foreground_moving_increasing_mask)


        '''self.foreground_increasing = np.zeros_like(self.foreground)
        self.foreground_increasing[(self.diff > 0) & (self.foreground > 0)] = 255
        self.foreground_decreasing = np.zeros_like(self.foreground)
        self.foreground_decreasing[(self.diff < 0) & (self.foreground > 0)] = 255
        self.background = cv2.bitwise_not(self.foreground)
        self.background = cv2.bitwise_and(self.background, self.background, mask=self.mask)'''
        

        # End early if we're still in the warmup period
        if not self.warmup_elapsed:
            return


        # If we're exhaling and it's been less than 14 frames (approximately 0.5 seconds), let's classify the exhale
        if self.state.exhaling:

            self.max_increase_e = max(self.max_increase_e, self.increasing_exhale_area)
            # Get the upper bound from the mean and standard deviation of the foreground


            self.max_area = max(self.max_area, self.diff_exhale_foreground_features.non_zero/self.mask_pixels)

            self.max_upper = max(self.max_upper, self.diff_exhale_foreground_features.mean + self.diff_exhale_foreground_features.std*3)
            self.max_max = max(self.max_max, self.diff_exhale_foreground_features.max)
            self.max_std = max(self.max_std, self.diff_exhale_foreground_features.std)
            self.max_iqr = max(self.max_iqr, self.diff_exhale_foreground_features.iqr)

            #if not self.classified:
            #if self.is_nose():
            #    print("NOSE DETECTED")

            if self.state.exhale_type != ExhaleType.WAFT and self.is_waft():
                self.change_exhale_type(ExhaleType.WAFT)
                #self.classified = True
            #elif self.is_gale(upper, area) and self.state.exhale_type != ExhaleType.GALE:
            elif self.state.exhale_type != ExhaleType.GALE and self.is_gale():
                self.change_exhale_type(ExhaleType.GALE)
                #self.classified = True
            #elif self.state.exhale_type == ExhaleType.GALE and not self.is_gale():
            #    self.change_exhale_type(ExhaleType.NONE)

            #elif self.state.exhale_type == ExhaleType.WAFT and not self.is_waft():
            #    self.change_exhale_type(ExhaleType.NONE)

        
        if self.state.exhaling:
            self.count += 1

        self.prev_timestamp = timestamp


        if self.state.exhaling:# and self.state.exhale_type == ExhaleType.GALE:
            
            std = np.std(self.diff_exhale[self.decrease_mask_e > 0])
            self.speed = std
            #std_limit = 0.3
            # Limit the std value from 0-0.3
            #self.speed = min(std_limit, max(0, std))*(1/std_limit)

        else:
            self.speed = 0
            

    '''def is_nose(self):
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
                    
        return False'''


    def is_waft(self):#, upper, area):
        """ 
        Waft exhales flood the sensor with a wide area heat. 
        Threshold at a specific temperature and get the area of the pixels above this threshold. 

        Parameters that could be tuned for calibration: the flooding percentage (>50% default), and thresholding temp (1.5C default). 
        """
        '''if self.count > 5:
            return False
        
        area = self.diff_exhale_foreground_features.non_zero/self.mask_pixels

        # Wafts are always at least 50% of the area (more like 100% usually)
        if area < 0.5:
            return False

        # The IQR upper value of the data is really high if the sensor is flooded by a waft. All waft frames should have a higher upper than max. Gales are the opposite.
        if self.diff_exhale_foreground_features.max > self.diff_exhale_features.upper:
            return False

        # Wafts require a high temperature. Let's say 3 degrees C
        if self.diff_exhale_foreground_features.max < 2.5:
            return False

        # If we get here, it's probably a waft
        return True'''


        #if self.count > 7: return False
        midrange = (np.max(self.diff_moving) + np.min(self.diff_moving)) / 2.0
        if midrange < 1:
            return False
        #iqrmd = self.diff_exhale_features.iqr_max_diff
        area = self.diff_exhale_foreground_features.non_zero/self.mask_pixels
        print(f"area %f" % area)
        #print(f"iqrmd %f" % iqrmd)
        if self.max_area < 0.05:
            print('waft - need more area')
            return False


        # We should not trigger at all if its less than 0
        if self.diff_exhale_features.iqr_max_diff < 0:
            print('waft - low iqr max diff', self.diff_exhale_features.iqr_max_diff)
            return False

        # If not that, we keep looking at other features that may indicate a waft

        #if self.diff_foreground_features_exhale.max < 2.25:
        if self.diff_exhale_foreground_features.max < 2.25:
            print('waft - low max', self.diff_exhale_foreground_features.max)
            return False

        # A small foreground area is an automatic disqualifier for a waft. Must take up at least 33% of the frame.
        #if self.max_area < 0.33:
        if self.max_area < 0.33: # was 0.33
            print('waft - low area', self.max_area)
            return False

        # Enforce a minimum max temperature for 
        #if self.diff_foreground_features_exhale.median < 1.5:#2.25:
        #    return False

        # A high IQR max diff definitely makes this a waft
        #if self.diff_exhale_features.iqr_max_diff > 1:
        #    print('waft - is waft by iqr max diff', self.diff_exhale_features.iqr_max_diff)
        #    return True

        # A valid waft will have an upper value of greater than 2 at least
        if self.max_upper > 3:
            print('waft - is waft by upper', self.max_upper)
            return True

        # If we get here, we definitely have a high area spread and a high temperature. This could either be a waft of a calm mouth exhale.
        # Calm mouth exhales don't reach as high of temperatures as waft. None of the foreground upper measurements for calm mouth or nose reach greater than 3 degrees C.
        # Therefore, if our upper is greater than 3, it is a waft.
        #if self.max_upper > 3:
        #    return True

        # Sometimes the spread is higher but the temperature doesn't quite reach the 3 degree threshold. Therefore, return true if the temp is above 2.5 and the area is more
        # than half of the area. 
        #if self.max_upper > 2.5 and self.max_area > 0.5:
        #    print('waft - is waft by max upper and max area', self.max_upper, self.max_area)
        #    return True

        return False


    def is_gale(self):#, upper, area):
        """ Gale exhales may look different depending on the exhale speed (gales can be quite variable). 
        However, in general, gales are more of a pinpoint rise in temperature."""
        '''if self.count > 5:
            return False
        
        area = self.diff_exhale_foreground_features.non_zero/self.mask_pixels

        # Gale area generally shouldn't exceed half of the area
        if area > 0.5 or area < 0.01:
            return False

        if self.diff_exhale_foreground_features.max < 2:
            return False

        print(self.diff_exhale_foreground_features.max - self.diff_exhale_features.upper)

        if self.diff_exhale_foreground_features.max - self.diff_exhale_features.upper > 0.75:
            return True

        return False'''
        # Limit to 5 frames for identification
        #if self.count > 5: return False
        midrange = (np.max(self.diff_moving) + np.min(self.diff_moving)) / 2.0

        if midrange < 0.5:
            return False

        #print(self.diff_exhale_foreground_features.iqr_max_diff)
        #area = self.diff_exhale_foreground_features.non_zero/self.mask_pixels

        if self.max_area < 0.001: # Was .01
        #if area < 0.01:
            print('gale - need more area', self.max_area)
            return False

        #if self.diff_exhale_foreground_features.upper > 4:
        #    print('gale - upper too high', self.diff_exhale_foreground_features.upper)
        #    return False


        #elif self.diff_moving_features.iqr_max_diff > 0:
        if self.diff_exhale_features.iqr_max_diff > 0:
            print('is not gale by max diff', self.diff_exhale_features.iqr_max_diff )
            return False

        #if self.diff_exhale_foreground_features.max < 2:#.5:
        #    print('is not gale by low max', self.diff_exhale_foreground_features.max)
        #    return False

        #if self.max_std < 0.1:
        #    print('is not gale by low std', self.max_std)
        #    return False

        #if self.max_iqr < 0.1:
        #    print('is not gale by low iqr', self.max_iqr)
        #    return False

        # A valid gale will have an upper value of greater than 2 at least. Disqualify anything that doesn't reach this threshold
        if self.max_upper < 1: # was 1.5 
            print('is not gale by low max upper', self.max_upper)
            return False

        # Area is pretty small for a gale. 
        #if self.max_area > 0.5:
        if self.max_area > 0.5:
            print('is not gale by max area', self.max_area)#self.max_area)
            return False

        # An extreme negative iqr max diff is definitely a gale. However, not all gales will cause this extreme of a spike, so there needs to be a backup measure. 
        if self.diff_exhale_features.iqr_max_diff < -1.5:
        #if self.diff_exhale_features.iqr_max_diff < -1.25:
            print('is gale by max diff', self.diff_exhale_features.iqr_max_diff )
            return True

        #if self.diff_moving_features.iqr_max_diff < -0.5: # Was 1
        #if self.diff_exhale_features.iqr_max_diff < -1:
        #    print("is gale by max diff and not being disqualified", self.diff_moving_features.iqr_max_diff )
        #    return True
        #else:
        #    print('is not gale by max area', self.max_area)

        #if self.diff_exhale_features.iqr_max_diff < -0.75:
        #    print('is gale by max diff', self.diff_exhale_features.iqr_max_diff )
        #    return True
        #else:
        #    print('is not gale by max diff', self.diff_exhale_features.iqr_max_diff )
        return False

    def start_exhale(self, timestamp):
        self.state.start_exhale(timestamp)
        self._notify("exhale_start")
        self.max_increase_e = 0
        self.count = 0
        self.upper = 0
        self.mean = 0
        self.max_upper = 0
        self.max_area = 0
        self.max_std = 0
        self.max_iqr = 0
        self.max_max = 0
        self.max = 0


    def end_exhale(self, timestamp):
        self.state.end_exhale(timestamp)
        self._notify("exhale_end", self.state.exhale_type)#, self.state.direction)
        self.gale_count = 0
        self.max_increase_e = 0
        self.count = 0
        self.upper = 0
        self.mean = 0
        self.max_upper = 0
        self.max_area = 0
        self.max_std = 0
        self.max_iqr = 0
        self.max_max = 0
        self.max = 0

        
    def change_exhale_type(self,exhale_type):
        old_type = self.state.exhale_type
        self.state.set_exhale_type(exhale_type)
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

def predict_future_temp(temp_diff, dt_seconds, k_cooling=0.1):
    decay_factor = np.exp(-k_cooling * dt_seconds)
    return temp_diff * decay_factor

def predict_future_thermal_frame(initial_frame, ambient_temp, dt_seconds, k_cooling=0.1, alpha_diffusion=0.15):
    """
    Predicts the thermal frame after heat loss over `dt_seconds`.
    
    initial_frame: 2D numpy array (float32) of temperatures in °C or raw units
    ambient_temp: Float representing ambient room/baseline temperature
    dt_seconds: Time elapsed since heat source removal (seconds)
    k_cooling: Newton's cooling rate constant (1/s) - higher means faster ambient loss
    alpha_diffusion: Thermal diffusion coefficient - controls lateral blurring/spreading
    """
    # Ensure float32 for high precision
    temp_diff = (initial_frame.astype(np.float32) - ambient_temp)
    
    # 1. Apply Newton's Law of Cooling (Exponential Ambient Decay)
    decay_factor = np.exp(-k_cooling * dt_seconds)
    cooled_frame = ambient_temp + (temp_diff * decay_factor)
    
    # 2. Apply 2D Thermal Diffusion (Heat spreading to neighboring pixels)
    if alpha_diffusion > 0 and dt_seconds > 0:
        # Calculate Gaussian sigma based on physics: sigma = sqrt(2 * alpha * dt)
        sigma = np.sqrt(2.0 * alpha_diffusion * dt_seconds)
        
        # Kernel size must be odd and at least ~6*sigma to capture the full distribution
        kernel_size = int(2 * np.ceil(3 * sigma) + 1)
        if kernel_size > 1:
            cooled_frame = cv2.GaussianBlur(cooled_frame, (kernel_size, kernel_size), sigma)

    return cooled_frame

class CoolingPixelDetector:
    def __init__(self, fps=27.0, k_cooling=0.8, temp_noise_floor=1.0):
        """
        fps: Camera frame rate
        k_cooling: Newton's cooling constant (1/s) for your physical medium
        temp_noise_floor: Degrees above ambient to ignore idle noise
        """
        self.dt = 1.0 / fps
        self.k = k_cooling
        self.noise_floor = temp_noise_floor
        self.prev_frame = None

    def get_cooling_mask(self, current_frame, ambient_temp=0.0, mask=None):
        """
        Returns a binary mask (uint8: 0 or 255) where 255 indicates pixels 
        that are cooling down at a rate consistent with heat source removal.
        """
        current_frame = current_frame.astype(np.float32)

        if self.prev_frame is None:
            self.prev_frame = current_frame.copy()
            return np.zeros(current_frame.shape, dtype=np.uint8)

        # 1. Calculate observed rate of change per pixel (°C/sec)
        dT_dt_observed = (current_frame - self.prev_frame) / self.dt

        # 2. Calculate expected Newton cooling rate (°C/sec)
        # Newton's law: dT/dt = -k * (T - T_ambient)
        temp_above_ambient = np.maximum(0.0, current_frame - ambient_temp)
        dT_dt_expected = -self.k * temp_above_ambient

        # 3. Threshold conditions:
        # Condition A: Observed drop is less than or equal to expected cooling rate (accounting for small noise offset)
        is_cooling_at_expected_rate = dT_dt_observed <= (dT_dt_expected + 0.1)

        # Condition B: Pixel must be measurably warmer than ambient baseline
        is_above_noise_floor = temp_above_ambient > self.noise_floor

        # Combined Boolean Mask
        unheated_cooling_pixels = is_cooling_at_expected_rate & is_above_noise_floor

        # Restrict to ROI mask if provided
        if mask is not None:
            unheated_cooling_pixels &= (mask > 0)

        # Update frame buffer for next iteration
        self.prev_frame = current_frame.copy()

        # Convert boolean mask to 8-bit OpenCV mask (0 or 255)
        return (unheated_cooling_pixels * 255).astype(np.uint8)