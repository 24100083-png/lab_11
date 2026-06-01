img = cv2.imread("anh(1).png", cv2.IMREAD_GRAYSCALE)

_, binary = cv2.threshold(
    img,
    127,
    255,
    cv2.THRESH_BINARY
)