
import cv2
import numpy as np
import matplotlib.pyplot as plt

# Step 1: Load the image
image = cv2.imread("lines_p.jpg")

# Check whether image was loaded successfully
if image is None:
    print("Error: Image not found!")
else:

    # Step 2: Convert image into grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Step 3: Detect edges using Canny
    edges = cv2.Canny(gray, 50, 150)

    # Step 4: Apply Probabilistic Hough Line Transform
    lines = cv2.HoughLinesP(
        edges,
        1,                  # Rho resolution
        np.pi / 180,        # Theta resolution
        threshold=100,      # Minimum votes
        minLineLength=50,   # Minimum accepted line length
        maxLineGap=10       # Maximum gap between connected points
    )

    # Step 5: Create a copy of original image
    result = image.copy()

    # Step 6: Draw detected line segments
    if lines is not None:

        for line in lines:

            # Extract starting and ending coordinates
            x1, y1, x2, y2 = line[0]

            # Draw line segment in red
            cv2.line(
                result,
                (x1, y1),
                (x2, y2),
                (0, 0, 255),
                2
            )

    # Step 7: Convert BGR to RGB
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
    plt.title("Probabilistic Hough Lines")
    plt.axis("off")

    plt.tight_layout()
    plt.show()
