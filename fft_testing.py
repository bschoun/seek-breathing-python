import cv2
import numpy as np
import matplotlib.pyplot as plt

image_path = './images/'

mean_vals = []
max_vals = []
min_vals = []
#def plot_image_frequencies(image_path):
for i in range(679):
    # 1. Load the image in grayscale
    # Grayscale is used as it simplifies the 2D FFT calculation (only one channel)
    img = cv2.imread(image_path + "diff" + str(i) + ".jpg", cv2.IMREAD_GRAYSCALE)

    if img is None:
        print(f"Error: Could not load image from {image_path}")
        break

    # Convert the image data type to float32 for cv2.dft()
    img_float32 = np.float32(img)

    # 2. Compute the Discrete Fourier Transform (DFT) using OpenCV
    # The result is a complex array with two channels (real and imaginary parts)
    dft = cv2.dft(img_float32, flags=cv2.DFT_COMPLEX_OUTPUT)

    # 3. Shift the zero-frequency component (DC component) to the center of the spectrum
    # Low frequencies are typically at the center after this shift, while high frequencies are at the edges
    dft_shift = np.fft.fftshift(dft)

    # 4. Calculate the magnitude spectrum
    # Magnitude = sqrt(real^2 + imaginary^2)
    # The formula is 20*log(|magnitude|) for better visualization on a log scale
    magnitude = cv2.magnitude(dft_shift[:,:,0], dft_shift[:,:,1])
    mean_vals.append(np.mean(magnitude))
    min_vals.append(np.min(magnitude))
    max_vals.append(np.max(magnitude))
    '''magnitude_spectrum = 20 * np.log(magnitude)

    # 5. Plot the original image and the magnitude spectrum
    plt.figure(figsize=(10, 5))

    plt.subplot(121), plt.imshow(img, cmap='gray')
    plt.title('Original Image (Spatial Domain)'), plt.xticks([]), plt.yticks([])

    plt.subplot(122), plt.imshow(magnitude_spectrum, cmap='gray')
    plt.title('Magnitude Spectrum (Frequency Domain)'), plt.xticks([]), plt.yticks([])

    plt.show()'''
plt.figure()
plt.plot(mean_vals)
plt.show()
# Example usage (replace 'path/to/your/image.jpg' with your actual image path)

#plot_image_frequencies('./images/diff253.jpg')