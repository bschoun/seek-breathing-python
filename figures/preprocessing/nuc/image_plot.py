import matplotlib.pyplot as plt
import numpy as np
import cv2
import os.path
from PIL import Image

categories = ["gale", "none"]#"waft"]
state = ["gale start", "gale end"]
frame_nums = [42]#, 88]#, 222] #4
labels = ["orig", "avg", "diff"]
display_labels = ["Before NUC", "After NUC"]#, "difference"]

fig, axes = plt.subplots(nrows=len(frame_nums), ncols=2, figsize=(7,3.5))

# Disable the coordinate display
for cidx, c in enumerate(frame_nums):
    for i in range(2):
        #label = labels[i]
        img = cv2.imread(str(c+i) + ".jpg", cv2.IMREAD_GRAYSCALE)
        #img_mask = img[np.where(img==0)]
        #img_colormap = cv2.applyColorMap(img, cv2.COLORMAP_COOL)
        #print(img_colormap.shape)
        #img_colormap[np.where(img==0)] = 0
        axes[i].set_xticklabels([])
        axes[i].set_yticklabels([])
        axes[i].imshow(img)
        # Hide x-axis tick marks (bottom and top)
        axes[i].tick_params(axis='x', which='both', bottom=False, top=False)

        # Hide y-axis tick marks (left and right)
        axes[i].tick_params(axis='y', which='both', left=False, right=False)
        #axes[cidx, i].xaxis.set_visible(False)
        #axes[cidx, i].yaxis.set_visible(False)
        #if i == 0:
        #    axes[cidx, i].set_ylabel(state[cidx])
        #if cidx == len(categories) - 1:
        axes[i].set_xlabel(display_labels[i])

fig.suptitle("Non-uniformity Correction (NUC)")
plt.tight_layout()
plt.show()