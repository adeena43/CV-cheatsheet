
# ============================================================
# FASTER R-CNN - OBJECT DETECTION
# Using Region Proposal Network (RPN)
# ============================================================

import cv2
import torch
import torchvision
import matplotlib.pyplot as plt

from PIL import Image
from torchvision.transforms import functional as F


# STEP 1: INPUT IMAGE
# Yahan apni image ka path dena hai.
# Example: "test.jpg" ya "/content/test.jpg"

image_path = "test.jpg"

image = cv2.imread(image_path)

if image is None:

    print("Image not found! Please check image path.")

else:

    # OpenCV image ko BGR se RGB mein convert karna.

    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # Image ki height aur width nikalna.

    height, width = image.shape[:2]


    # STEP 2: PRETRAINED FASTER R-CNN MODEL LOAD KARNA
    # ResNet-50 backbone aur FPN ke sath pretrained model load hoga.
    # Is model mein RPN already included hai.

    weights = torchvision.models.detection.FasterRCNN_ResNet50_FPN_Weights.DEFAULT

    model = torchvision.models.detection.fasterrcnn_resnet50_fpn(
        weights=weights
    )

    # Model ko evaluation mode mein set karna.

    model.eval()

    # GPU available ho to GPU warna CPU use hoga.

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = model.to(device)


    # STEP 3: IMAGE KO TENSOR MEIN CONVERT KARNA
    # Model image ko tensor format mein accept karta hai.

    pil_image = Image.fromarray(image)

    image_tensor = F.to_tensor(pil_image)

    image_tensor = image_tensor.to(device)


    # STEP 4: OBJECT DETECTION
    # Model automatically tamam important steps perform karega:
    # 1. CNN feature extraction
    # 2. RPN region proposals generate karega
    # 3. RoI Pooling features extract karega
    # 4. Object classification hogi
    # 5. Bounding box regression hogi

    with torch.no_grad():

        predictions = model([image_tensor])


    # STEP 5: PREDICTIONS EXTRACT KARNA
    # Boxes = object ki location
    # Labels = object ki class
    # Scores = confidence score

    prediction = predictions[0]

    boxes = prediction["boxes"].cpu().numpy()

    labels = prediction["labels"].cpu().numpy()

    scores = prediction["scores"].cpu().numpy()

    # Class IDs ko object names mein convert karna.

    categories = weights.meta["categories"]


    # STEP 6: BOUNDING BOXES DRAW KARNA
    # Sirf 0.5 se zyada confidence wali predictions show hongi.

    output_image = image.copy()

    for box, label, score in zip(boxes, labels, scores):

        if score > 0.5:

            # Bounding box ke coordinates nikalna.

            x1, y1, x2, y2 = box.astype(int)

            # Object ka class name lena.

            class_name = categories[label]

            # Detected object ke around green rectangle draw karna.

            cv2.rectangle(
                output_image,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

            # Object ka naam aur confidence score likhna.

            text = class_name + " " + str(round(float(score), 2))

            cv2.putText(
                output_image,
                text,
                (x1, max(20, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 0, 0),
                2
            )


    # STEP 7: FINAL OUTPUT DISPLAY KARNA
    # Yahan final image show hogi with detected objects.

    plt.figure(figsize=(12, 7))

    plt.imshow(output_image)

    plt.title("Faster R-CNN - Object Detection")

    plt.axis("off")

    plt.show()
