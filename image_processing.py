
import numpy as np
from concurrent.futures import ThreadPoolExecutor

# Step 1: Input image (3x3 grayscale pixel values)
image = np.array([
    [100, 120, 110],
    [130, 200, 140],
    [120, 150, 130]
], dtype=float)

rows, cols = image.shape

# Step 2: Create output image
output = np.zeros((rows, cols))

# Step 3: Function to calculate each pixel
def process_pixel(i, j):

    # Handle boundary pixels
    top = image[max(0, i-1), j]
    bottom = image[min(rows-1, i+1), j]
    left = image[i, max(0, j-1)]
    right = image[i, min(cols-1, j+1)]
    center = image[i, j]

    # Calculate average intensity
    return (top + bottom + left + right + center) / 5

# Step 4: Execute pixels in parallel
with ThreadPoolExecutor() as executor:

    results = list(executor.map(
        lambda pos: process_pixel(*pos),
        [(i, j) for i in range(rows) for j in range(cols)]
    ))

# Step 5: Store results
output = np.array(results).reshape(rows, cols)

# Step 6: Display input and output
print("Input Image:")
print(image.astype(int))

print("\nOutput Image:")
print(np.round(output, 2))
