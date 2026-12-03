
import cv2
import numpy as np
import matplotlib.pyplot as plt

# Step 1: Load the image
image = cv2.imread("coins.jpg")

# Check whether image was loaded successfully
if image is None:
    print("Error: Image not found!")
else:

    # Step 2: Convert image into grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Step 3: Apply Gaussian Blur to reduce noise
    blurred = cv2.GaussianBlur(gray, (9, 9), 2)

    # Step 4: Apply Hough Circle Transform
    circles = cv2.HoughCircles(
        blurred,
        cv2.HOUGH_GRADIENT,
        dp=1,
        minDist=30,
        param1=100,
        param2=30,
        minRadius=10,
        maxRadius=100
    )

    # Step 5: Create a copy of original image
    result = image.copy()

    # Step 6: Check if any circles were detected
    if circles is not None:

        # Convert circle values into integers
        circles = np.uint16(np.around(circles))

        # Loop through every detected circle
        for circle in circles[0, :]:

            # Extract center coordinates and radius
            x = circle[0]
            y = circle[1]
            radius = circle[2]

            # Draw the outer circle in green
            cv2.circle(
                result,
                (x, y),
                radius,
                (0, 255, 0),
                2
            )

            # Draw the center point in red
            cv2.circle(
                result,
                (x, y),
                2,
                (0, 0, 255),
                3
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
    plt.imshow(blurred, cmap="gray")
    plt.title("Grayscale + Gaussian Blur")
    plt.axis("off")

    plt.subplot(1, 3, 3)
    plt.imshow(result)
    plt.title("Detected Circles")
    plt.axis("off")

    plt.tight_layout()
    plt.show()
