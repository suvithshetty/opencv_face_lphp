import cv2
import numpy as np
import matplotlib.pyplot as plt

def lbp(image):
    """
    Compute Local Binary Pattern for a grayscale image.
    Returns an LBP image.
    """
    lbp_img = np.zeros_like(image)
    for i in range(1, image.shape[0]-1):
        for j in range(1, image.shape[1]-1):
            center = image[i, j]
            binary_str = ''
            binary_str += '1' if image[i-1, j-1] >= center else '0'
            binary_str += '1' if image[i-1, j] >= center else '0'
            binary_str += '1' if image[i-1, j+1] >= center else '0'
            binary_str += '1' if image[i, j+1] >= center else '0'
            binary_str += '1' if image[i+1, j+1] >= center else '0'
            binary_str += '1' if image[i+1, j] >= center else '0'
            binary_str += '1' if image[i+1, j-1] >= center else '0'
            binary_str += '1' if image[i, j-1] >= center else '0'
            lbp_img[i, j] = int(binary_str, 2)
    return lbp_img

# Load face image and convert to grayscale
img = cv2.imread('C:\\Users\\shett\\opencv_face_lbph\\dataset\\person1\\shridhar.jpg')

if img is None:
    print("Could not read the image file. Check the path.")
    exit()

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# Detect face (optional)
face_cascade = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')
faces = face_cascade.detectMultiScale(gray, 1.1, 5)

if len(faces) > 0:
    (x, y, w, h) = faces[0]
    face = gray[y:y+h, x:x+w]
else:
    face = gray

# Resize face to fixed size
face = cv2.resize(face, (100, 100))

# Compute LBP image
lbp_img = lbp(face)

# Divide face into grids and compute histogram for each grid
grid_x, grid_y = 7, 7
h, w = lbp_img.shape
grid_h, grid_w = h // grid_y, w // grid_x

histograms = []

plt.figure(figsize=(15, 10))
plt.subplot(2, 1, 1)
plt.title("LBP Image")
plt.imshow(lbp_img, cmap='gray')
plt.axis('off')

for i in range(grid_y):
    for j in range(grid_x):
        grid = lbp_img[i*grid_h:(i+1)*grid_h, j*grid_w:(j+1)*grid_w]
        hist, _ = np.histogram(grid, bins=256, range=(0, 256))
        histograms.append(hist)
        # Plot histograms
        plt.subplot(grid_y, grid_x, i*grid_x + j + 1)
        plt.bar(range(256), hist, width=1)
        plt.title(f"Grid ({i},{j})")
        plt.xticks([], [])
        plt.yticks([], [])

plt.tight_layout()
plt.show()
