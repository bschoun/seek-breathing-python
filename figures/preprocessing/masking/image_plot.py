import matplotlib.pyplot as plt
import numpy as np
import cv2
import os.path
from PIL import Image

categories = ["gale", "none"]#"waft"]
state = ["gale start", "gale end"]
frames = ["unmasked119.jpg", "mask.jpg", "119.jpg"]#, 88]#, 222] #4
labels = ["orig", "avg", "diff"]
display_labels = ["Original", "Mask", "Result"]#, "difference"]

fig, axes = plt.subplots(nrows=1, ncols=3, figsize=(11,3.5))

# Disable the coordinate display
for cidx, c in enumerate(frames):
    
    #label = labels[i]
    img = cv2.imread(c)#, cv2.IMREAD_GRAYSCALE)

    if cidx == 1:
        IMAGE_SIZE = (320, 240)
        Y_OFFSET = int((IMAGE_SIZE[0] - IMAGE_SIZE[1])/2)
        img = img[Y_OFFSET:IMAGE_SIZE[1]+Y_OFFSET, :]
    #img_mask = img[np.where(img==0)]
    #img_colormap = cv2.applyColorMap(img, cv2.COLORMAP_COOL)
    #print(img_colormap.shape)
    #img_colormap[np.where(img==0)] = 0
    axes[cidx].set_xticklabels([])
    axes[cidx].set_yticklabels([])
    axes[cidx].imshow(img)
    # Hide x-axis tick marks (bottom and top)
    axes[cidx].tick_params(axis='x', which='both', bottom=False, top=False)

    # Hide y-axis tick marks (left and right)
    axes[cidx].tick_params(axis='y', which='both', left=False, right=False)
    #axes[cidx, i].xaxis.set_visible(False)
    #axes[cidx, i].yaxis.set_visible(False)
    #if i == 0:
    #    axes[cidx, i].set_ylabel(state[cidx])
    #if cidx == len(categories) - 1:
    axes[cidx].set_xlabel(display_labels[cidx])

fig.suptitle("Masking")
plt.tight_layout()
plt.show()