import cv2
import numpy as np
from common import *

IMAGE_SIZE = (320, 240)
Y_OFFSET = int((IMAGE_SIZE[0] - IMAGE_SIZE[1])/2)
SECONDS = 60
FPS = 27

# Create the mask
mask = cv2.imread("mask.jpg", 0)
_ret, mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
mask = mask[Y_OFFSET:IMAGE_SIZE[1]+Y_OFFSET, :]

folder = "./data/data_2026-06-21_breathing_strength/"
#filename = "simulated_heat9V_fan5V_60s_5s.npz"
filename = "human_light_60s_5s.npz"
#filename = "human_medium_60s_5s.npz"
#filename = "human_forceful_60s_5s.npz"
# Load the data
frames, timestamps, exhaling_data = load_data(folder + filename)

# Convert first frame to grayscale
prev_gray = scale_image(frames[0], 20, 30)

# Create an HSV mask container for visualization
# Hue: direction, Saturation: maxed out, Value: motion magnitude
hsv_mask = np.zeros_like(cv2.merge([prev_gray, prev_gray, prev_gray]))
hsv_mask[..., 1] = 255

for i, frame in enumerate(frames):

    # Convert current frame to grayscale
    #gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = scale_image(frame, 25, 35)
    
    # Calculate Farneback Dense Optical Flow
    flow = cv2.calcOpticalFlowFarneback(
        prev=prev_gray, 
        next=gray, 
        flow=None, 
        pyr_scale=0.5,   # Image scale to build pyramids (0.5 = classical pyramid)
        levels=3,        # Number of pyramid layers
        winsize=9,       # Averaging window size (higher = robust to noise, more blur) (orig 15)
        iterations=3,    # Number of iterations at each pyramid level
        poly_n=5,        # Size of pixel neighborhood for polynomial expansion
        poly_sigma=1.2,  # Gaussian standard deviation for smoothing derivatives
        flags=0
    )
    
    # Compute magnitude and angle of the 2D flow vectors
    magnitude, angle = cv2.cartToPolar(flow[..., 0], flow[..., 1])#, angleInDegrees=True)

    cv2.imshow("magnitude", magnitude)
    cv2.imshow("angle", scale_image(angle, 0, 360))
    
    # Set hue according to the optical flow direction (convert radians to degrees)
    hsv_mask[..., 0] = angle * 180 / np.pi / 2
    
    # Set value according to the optical flow magnitude (normalized to 0-255)
    hsv_mask[..., 2] = cv2.normalize(magnitude, None, 0, 255, cv2.NORM_MINMAX)
    
    # Convert HSV mapping back to BGR to display properly
    rgb_representation = cv2.cvtColor(hsv_mask, cv2.COLOR_HSV2BGR)
    
    # Combine original frame and optical flow overlay side-by-side
    combined_view = np.hstack((cv2.merge([gray, gray, gray]), rgb_representation))
    
    cv2.imshow('Dense Optical Flow (Original vs Flow)', combined_view)
    
    # Update previous frame
    prev_gray = gray
    
    # Break loop if 'q' is pressed
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cv2.destroyAllWindows()
