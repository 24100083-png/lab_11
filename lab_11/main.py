import cv2
import numpy as np
import matplotlib.pyplot as plt

img = cv2.imread("anh(1).png", cv2.IMREAD_GRAYSCALE)

_, binary = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY)

kernel = np.ones((5,5), np.uint8)

erosion = cv2.erode(binary, kernel, iterations=1)

dilation = cv2.dilate(binary, kernel, iterations=1)

opening = cv2.morphologyEx(
    binary,
    cv2.MORPH_OPEN,
    kernel
)

closing = cv2.morphologyEx(
    binary,
    cv2.MORPH_CLOSE,
    kernel
)

gradient = cv2.morphologyEx(
    binary,
    cv2.MORPH_GRADIENT,
    kernel
)

tophat = cv2.morphologyEx(
    binary,
    cv2.MORPH_TOPHAT,
    kernel
)

blackhat = cv2.morphologyEx(
    binary,
    cv2.MORPH_BLACKHAT,
    kernel
)

titles = [
    "Original",
    "Erosion",
    "Dilation",
    "Opening",
    "Closing",
    "Gradient",
    "TopHat",
    "BlackHat"
]

images = [
    binary,
    erosion,
    dilation,
    opening,
    closing,
    gradient,
    tophat,
    blackhat
]

plt.figure(figsize=(12,8))

for i in range(8):
    plt.subplot(2,4,i+1)
    plt.imshow(images[i], cmap='gray')
    plt.title(titles[i])
    plt.axis('off')

plt.tight_layout()
plt.show()