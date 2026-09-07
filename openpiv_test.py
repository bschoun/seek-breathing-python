from openpiv import tools, pyprocess, validation, filters, scaling

import numpy as np
import matplotlib.pyplot as plt

import pathlib
from common import *

import cv2

IMAGE_SIZE = (320, 240)
Y_OFFSET = int((IMAGE_SIZE[0] - IMAGE_SIZE[1])/2)
SECONDS = 60
FPS = 27

# Create the mask
mask = cv2.imread("mask.jpg", 0)
_ret, mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
mask = mask[Y_OFFSET:IMAGE_SIZE[1]+Y_OFFSET, :]

folder = "./data/data_2026-06-21_breathing_strength/"
filename = "simulated_heat9V_fan12V_60s_5s.npz"

# Load the data
frames, timestamps, exhaling_data = load_data(folder + filename)

# OpenPIV constants
winsize = 32 # pixels, interrogation window size in frame A
searchsize = 38  # pixels, search area size in frame B
overlap = 8#17 # pixels, 50% overlap
dt = 1/27.0

for i, img in enumerate(frames):
    
    # Mask the frame and store
    frames[i] = cv2.bitwise_and(frames[i], frames[i], mask=mask)

    # Skip all other processing for i==0
    if i == 0:
        continue
    
    # Create an image to draw on
    scaled_img = scale_image(img, 20, 30)
    scaled_img = cv2.merge([scaled_img, scaled_img, scaled_img])

    # Calculate the time between frames for dt
    #dt = timestamps[i] - timestamps[i-1]

    u0, v0, sig2noise = pyprocess.extended_search_area_piv(
        frames[i],#.astype(np.int32),
        frames[i-1],#.astype(np.int32),
        window_size=winsize,
        overlap=overlap,
        dt=dt,
        search_area_size=searchsize,
        sig2noise_method='peak2peak',
    )
    
    x, y = pyprocess.get_coordinates(
        image_size=frames[i].shape,
        search_area_size=searchsize,
        overlap=overlap,
    )

    invalid_mask = validation.sig2noise_val(
        sig2noise,
        threshold = 1.05,
    )

    u2, v2 = filters.replace_outliers(
        u0, v0,
        invalid_mask,
        method='localmean',
        max_iter=3,
        kernel_size=3,
    )

    # convert x,y to mm
    # convert u,v to mm/sec

    #x, y, u3, v3 = scaling.uniform(
    #    x, y, u2, v2,
    #    scaling_factor = 96.52,  # 96.52 pixels/millimeter
    #)

    # 0,0 shall be bottom left, positive rotation rate is counterclockwise
    #x, y, u3, v3 = tools.transform_coordinates(x, y, u3, v3)
    #x, y, u2, v2 = tools.transform_coordinates(x, y, u2, v2)

    rows, cols = u2.shape
    scale_factor = 0.1

    for r in range(rows):
        for c in range(cols):

            start_x = int(x[r,c])
            start_y = int(y[r,c])
            #vel_x = u2[r,c]
            #vel_y = v2[r,c]
            vel_x = u2[r,c]
            vel_y = -v2[r,c]

            if np.isnan(vel_x) or np.isnan(vel_y):
                continue
            
            color = (0,255,0)
            if invalid_mask[r,c]:
                color = (0,0,255)

            end_x = int(start_x - (vel_x*scale_factor))
            end_y = int(start_y - (vel_y*scale_factor))
            
            #cv2.arrowedLine(scaled_img, (int(x[i,j]), int(y[i,j])), (int(x[i,j]+u2[i,j]), int(y[i,j] + v2[i,j])), color=color, thickness=1, tipLength=0.1)
            cv2.arrowedLine(scaled_img, (start_x, start_y), (end_x, end_y), color=color, thickness=1, tipLength=0.1)

    cv2.imshow("img", scaled_img)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break