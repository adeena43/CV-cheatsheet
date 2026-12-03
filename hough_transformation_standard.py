
import cv2
import numpy as np
import matplotlib.pyplot as plt

# Step 1: Load the image
image = cv2.imread("lines.jpg")

# Check whether image was loaded successfully
if image is None:
    print("Error: Image not found!")
else:

    # Step 2: Convert image into grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Step 3: Detect edges using Canny Edge Detection
    edges = cv2.Canny(gray, 50, 150)

    # Step 4: Apply Standard Hough Line Transform
    lines = cv2.HoughLines(
        edges,
        1,                  # Rho resolution (pixels)
        np.pi / 180,        # Theta resolution (1 degree)
        100                 # Minimum votes required
    )

    # Step 5: Make a copy of original image
    result = image.copy()

    # Step 6: Draw detected lines
    if lines is not None:

        for line in lines:

            # Extract rho and theta
            rho, theta = line[0]

            # Calculate line coordinates
            a = np.cos(theta)
            b = np.sin(theta)

            x0 = a * rho
            y0 = b * rho

            # Calculate two points on the line
            x1 = int(x0 + 1000 * (-b))
            y1 = int(y0 + 1000 * (a))

            x2 = int(x0 - 1000 * (-b))
            y2 = int(y0 - 1000 * (a))

            # Draw the line in red
            cv2.line(result, (x1, y1), (x2, y2),
                     (0, 0, 255), 2)

    # Step 7: Convert BGR to RGB for Matplotlib
    result = cv2.cvtColor(result, cv2.COLOR_BGR2RGB)

    # Step 8: Display results
    plt.figure(figsize=(12, 5))

    plt.subplot(1, 3, 1)
    plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    plt.title("Original Image")
    plt.axis("off")

    plt.subplot(1, 3, 2)
    plt.imshow(edges, cmap="gray")
    plt.title("Canny Edge Detection")
    plt.axis("off")

    plt.subplot(1, 3, 3)
    plt.imshow(result)
    plt.title("Standard Hough Lines")
    plt.axis("off")

    plt.tight_layout()
    plt.show()





