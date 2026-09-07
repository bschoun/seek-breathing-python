import numpy as np
import cv2
import os.path
import matplotlib.pyplot as plt
from enum import Enum
import math

''' Finds indices in a list that meet a specific condition. '''
def find_indices(list_obj, condition):
    return [index for index, element in enumerate(list_obj) if condition(element)]

''' Ensures filename ends with the right extenion and exists.'''
def check_filename(filename):
    if not filename.endswith(".npz"):
        print("Invalid file extension, exiting.")
        return False
    if not os.path.isfile(filename):
        print("This file does not exist")
        return False
    return True

def scale_image(image, min_temp, max_temp):
    # Clip data above/below our target range
    image[image < min_temp] = min_temp
    image[image > max_temp] = max_temp

    # Scale the image to the range [0, 1]
    scaled_image = (image - min_temp) / (max_temp - min_temp)

    # Scale the image to the desired range [min_value, max_value]
    scaled_image = scaled_image * 255

    # Turn data into 8-bit integers
    scaled_image = scaled_image.astype(np.uint8)
    return scaled_image


folder = "../../data/data_final/"
#folder = "./data/"
#files = ["center_gale1", "center_gale1", "center_gale3", "center_gale4", "left_gale1", "right_gale1", "left_gale2", "right_gale2","left_gale3", "right_gale3"]#, "directional_gale1", "directional_gale2"]
#files = ["baseline", "gale_varied_strength"]
#files = ["gale_varied_strength"]
#files = ["waft1"]
files = ["center_gale1"]

output_folder = "./images/"

extension = ".npz"

plot_breathing = True
show_video = True

FPS = 27
HISTORY_SECONDS = 1
IMAGE_SIZE = (320, 240)
SECONDS = 120
ROWS = math.ceil(len(files)/2.0)
COLS = 2
Y_OFFSET = int((IMAGE_SIZE[0] - IMAGE_SIZE[1])/2)

wait_ms = 10

history_alpha = 1/(HISTORY_SECONDS*FPS)

# Masking
mask = cv2.imread("../../mask.jpg", 0)
_ret, mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
mask_rect = mask[Y_OFFSET:IMAGE_SIZE[1]+Y_OFFSET, :]

def preprocess_img(frame, mask):

    # Mask the image
    img = cv2.bitwise_and(frame, frame, mask=mask)

    # Subtract the min value from the image
    img -= np.min(img)

    return img


# Load the recorded data
for fidx, f in enumerate(files):

    print("loading data %s" % f)
    # Load the data
    data = np.load(folder + f + extension)
    frames = data["frames"]
    timestamps = data["timestamps"]
    timestamps -= timestamps[0]     # Subtract the intital time stamp from all timestamps, converting to relative time
        
    # Make sure the timestamps and frames are the same length
    if len(timestamps) > len(frames):
        timestamps = timestamps[:len(frames)]

    moving_avg = None # 

    initialized = False

    # Iterate through every frame
    for i, img in enumerate(frames):

        # Mask the image
        img = cv2.bitwise_and(img, img, mask=mask_rect)
        #img[np.where(mask_rect==0)] = 0
        img_masked = cv2.bitwise_and(img, img, mask=mask_rect)

        # Get the masked values
        img_m = img[np.where(mask_rect==255)]

        scaled_orig = scale_image(img, 20, 30)
        scaled_orig_masked = scale_image(img_masked, 20, 30)

        cv2.imwrite(output_folder + "unmasked" + str(i) + ".jpg", scaled_orig)
        cv2.imwrite(output_folder + str(i) + ".jpg", scaled_orig_masked)
        #scaled_orig[np.where(mask_rect==0)] = 0

        # Subtract the min value from the image and masked values
        img -= np.min(img_m)
        img_m -= np.min(img_m)

        # Scale image
        #scaled_orig = scale_image(img, 0, 10)
        #scaled_orig[np.where(mask_rect==0)] = 0

        if not initialized:
            moving_avg = img.copy()
            initialized = True
            
        diff = img-moving_avg
        diff_m = diff[np.where(mask_rect==255)]

                    
        # Calculate midrange
        midrange = (np.max(diff_m) + np.min(diff_m))/2.0

        # IQR of the diff image
        q1, q3 = np.percentile(diff_m, [25, 75])
        iqr = q3 - q1
        upper = q3 + (1.5*(iqr))
        iqr_max_diff = upper - midrange

        moving_avg = cv2.accumulateWeighted(img, moving_avg, 1/(HISTORY_SECONDS*27))
        #moving_avg[np.where(mask_rect==0)] = 0

        if show_video:

            cv2.imshow("Original", scaled_orig)
            
            #cv2.imshow("Moving average", scale_image(moving_avg, 0, 10))

            # Exit on pressing 'q'
            if cv2.waitKey(wait_ms) & 0xFF == ord('q'): # the 'q' key to break the loop
                break
        