
# ============================================================
# FAST R-CNN - OBJECT DETECTION
# Selective Search + CNN + RoI Heads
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

    # OpenCV image ko BGR format mein read karta hai.
    # Isay RGB mein convert kar rahe hain.

    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # Image ki height aur width nikal rahe hain.

    height, width = image.shape[:2]


    # STEP 2: SELECTIVE SEARCH
    # Selective Search image mein possible object regions
    # generate karta hai jinhein Region Proposals kehte hain.

    selective_search = cv2.ximgproc.segmentation.createSelectiveSearchSegmentation()

    # Input image Selective Search ko de rahe hain.

    selective_search.setBaseImage(image)

    # Fast mode use kar rahe hain taake proposals jaldi generate hon.

    selective_search.switchToSelectiveSearchFast()

    # Image se region proposals generate kar rahe hain.

    rects = selective_search.process()

    # Sirf pehle 500 proposals use kar rahe hain.

    rects = rects[:500]

    print("Total Region Proposals:", len(rects))


    # STEP 3: PRETRAINED MODEL LOAD KARNA
    # ResNet-50 backbone aur FPN wala pretrained model load kar rahe hain.
    # Iska RoI head object classification aur bounding box regression karega.

    weights = torchvision.models.detection.FasterRCNN_ResNet50_FPN_Weights.DEFAULT

    model = torchvision.models.detection.fasterrcnn_resnet50_fpn(
        weights=weights
    )

    # Model ko evaluation mode mein set kar rahe hain.

    model.eval()

    # Agar GPU available hai to GPU warna CPU use hoga.

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = model.to(device)


    # STEP 4: IMAGE KO TENSOR MEIN CONVERT KARNA
    # Deep learning models image ko tensor format mein process karte hain.

    pil_image = Image.fromarray(image)

    image_tensor = F.to_tensor(pil_image).to(device)


    # STEP 5: IMAGE PREPROCESSING AUR FEATURE EXTRACTION
    # Model image ko resize aur normalize karta hai.
    # CNN backbone image ke important features extract karta hai.

    with torch.no_grad():

        image_batch, _ = model.transform([image_tensor], None)

        features = model.backbone(image_batch.tensors)


    # STEP 6: REGION PROPOSALS KO CONVERT KARNA
    # Selective Search boxes ko original image se resized image
    # ke coordinates mein convert kar rahe hain.

    new_height, new_width = image_batch.image_sizes[0]

    scale_x = new_width / width
    scale_y = new_height / height

    proposals = []

    for x, y, w, h in rects:

        # x, y, width, height ko x1, y1, x2, y2 mein convert karna.

        x1 = x * scale_x
        y1 = y * scale_y

        x2 = (x + w) * scale_x
        y2 = (y + h) * scale_y

        if x2 > x1 and y2 > y1:

            proposals.append([x1, y1, x2, y2])

    # Proposals ko PyTorch tensor mein convert kar rahe hain.

    proposals = torch.tensor(
        proposals,
        dtype=torch.float32,
        device=device
    )


    # STEP 7: ROI POOLING AUR CLASSIFICATION
    # Har proposed region ke features extract hote hain.
    # Phir model object ki class aur bounding box predict karta hai.

    with torch.no_grad():

        detections, _ = model.roi_heads(
            features,
            [proposals],
            image_batch.image_sizes
        )

        # Predicted bounding boxes ko original image coordinates mein
        # wapas convert kar rahe hain.

        detections = model.transform.postprocess(
            detections,
            image_batch.image_sizes,
            [(height, width)]
        )

    prediction = detections[0]


    # STEP 8: PREDICTIONS EXTRACT KARNA
    # Boxes = object ki location
    # Labels = object ki class
    # Scores = model ka confidence score

    boxes = prediction["boxes"].cpu().numpy()

    labels = prediction["labels"].cpu().numpy()

    scores = prediction["scores"].cpu().numpy()

    categories = weights.meta["categories"]


    # STEP 9: BOUNDING BOXES DRAW KARNA
    # Sirf woh detections show hongi jin ka confidence 0.5 se zyada hai.

    output_image = image.copy()

    for box, label, score in zip(boxes, labels, scores):

        if score > 0.5:

            # Bounding box ke coordinates nikalna.

            x1, y1, x2, y2 = box.astype(int)

            # Class ID se object ka naam lena.

            class_name = categories[label]

            # Object ke around green rectangle draw karna.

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


    # STEP 10: OUTPUT DISPLAY KARNA
    # Final detected image yahan display hogi.
    # Green boxes objects ko show karte hain.

    plt.figure(figsize=(12, 7))

    plt.imshow(output_image)

    plt.title("Fast R-CNN - Object Detection")

    plt.axis("off")

    plt.show()
