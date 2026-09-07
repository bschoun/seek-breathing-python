import matplotlib.pyplot as plt
import numpy as np
import cv2
import os.path


categories = ["diff", "sobel"]
#frame_nums = [102, 107, 112, 117, 122]
frame_nums = [215, 220, 225, 230, 235]
fig, axes = plt.subplots(nrows=len(categories), ncols=len(frame_nums), figsize=(10,3.75))


# Disable the coordinate display
for cidx, c in enumerate(categories):
    for idx, i in enumerate(frame_nums):
        img = cv2.imread(c + "/" + c + str(i) + ".jpg")
        axes[cidx, idx].set_xticklabels([])
        axes[cidx, idx].set_yticklabels([])
        axes[cidx, idx].imshow(img)
        # Hide x-axis tick marks (bottom and top)
        axes[cidx, idx].tick_params(axis='x', which='both', bottom=False, top=False)

        # Hide y-axis tick marks (left and right)
        axes[cidx, idx].tick_params(axis='y', which='both', left=False, right=False)
        #axes[cidx, i].xaxis.set_visible(False)
        #axes[cidx, i].yaxis.set_visible(False)
        if i == 0:
            axes[cidx, idx].set_ylabel(c)

fig.suptitle("Sobel Processing - Exhale End")
plt.tight_layout()
plt.show()