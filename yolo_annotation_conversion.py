
import os
import glob
import json
import pandas as pd
import xml.etree.ElementTree as ET

from PIL import Image


# ============================================================
# STEP 1: CONFIGURATION
# ============================================================

# Select the annotation format of your downloaded dataset.
# Available options: "xml", "csv", "coco"

ANNOTATION_FORMAT = "xml"

# Dataset folders
IMAGE_FOLDER = "MyDataset/images"
ANNOTATION_FOLDER = "MyDataset/annotations"

# Output folder for YOLO annotation TXT files
OUTPUT_FOLDER = "MyDataset/labels"

# For XML and CSV, define class names in the correct order.
# YOLO class IDs will start from 0.
CLASS_NAMES = ["Cat", "Dog", "Bird"]

# CSV-specific settings.
# Change these names according to your CSV columns.
CSV_FILE = "MyDataset/annotations.csv"

CSV_IMAGE_COLUMN = "image_name"
CSV_CLASS_COLUMN = "class"
CSV_XMIN_COLUMN = "xmin"
CSV_YMIN_COLUMN = "ymin"
CSV_XMAX_COLUMN = "xmax"
CSV_YMAX_COLUMN = "ymax"

# COCO-specific JSON file
COCO_JSON_FILE = "MyDataset/annotations.json"


# ============================================================
# STEP 2: CREATE OUTPUT FOLDER
# ============================================================

os.makedirs(OUTPUT_FOLDER, exist_ok=True)


# ============================================================
# STEP 3: COMMON YOLO CONVERSION FUNCTION
# ============================================================

def convert_to_yolo(xmin, ymin, xmax, ymax,
                    image_width, image_height, class_id):

    # Calculate bounding box center
    center_x = (xmin + xmax) / 2
    center_y = (ymin + ymax) / 2

    # Calculate bounding box width and height
    box_width = xmax - xmin
    box_height = ymax - ymin

    # Normalize coordinates using image dimensions
    center_x = center_x / image_width
    center_y = center_y / image_height

    box_width = box_width / image_width
    box_height = box_height / image_height

    # YOLO requires values between 0 and 1.
    # Reject invalid or zero-area boxes.
    if box_width <= 0 or box_height <= 0:
        return None

    if not (0 <= center_x <= 1 and 0 <= center_y <= 1):
        return None

    if box_width > 1 or box_height > 1:
        return None

    # Return YOLO annotation as one line
    return (
        str(class_id) + " " +
        str(center_x) + " " +
        str(center_y) + " " +
        str(box_width) + " " +
        str(box_height)
    )


# ============================================================
# STEP 4: XML TO YOLO CONVERSION
# ============================================================

def convert_xml():

    # Find all XML annotation files
    xml_files = glob.glob(
        os.path.join(ANNOTATION_FOLDER, "*.xml")
    )

    # Create class name to ID mapping
    class_mapping = {}

    for i in range(len(CLASS_NAMES)):
        class_mapping[CLASS_NAMES[i]] = i

    for xml_file in xml_files:

        # Read XML file
        tree = ET.parse(xml_file)
        root = tree.getroot()

        # Get image filename
        filename = root.find("filename").text

        # Get image dimensions from actual image
        image_path = os.path.join(IMAGE_FOLDER, filename)

        with Image.open(image_path) as img:
            image_width, image_height = img.size

        yolo_annotations = []

        # Read every object inside XML
        for obj in root.findall("object"):

            # Extract object class
            class_name = obj.find("name").text

            # Convert class name into numeric ID
            if class_name not in class_mapping:
                print("Unknown class:", class_name)
                continue

            class_id = class_mapping[class_name]

            # Extract bounding box
            box = obj.find("bndbox")

            xmin = float(box.find("xmin").text)
            ymin = float(box.find("ymin").text)
            xmax = float(box.find("xmax").text)
            ymax = float(box.find("ymax").text)

            # Convert into YOLO format
            result = convert_to_yolo(
                xmin, ymin, xmax, ymax,
                image_width, image_height, class_id
            )

            if result is not None:
                yolo_annotations.append(result)

        # Create output TXT filename
        txt_filename = os.path.splitext(filename)[0] + ".txt"

        output_path = os.path.join(
            OUTPUT_FOLDER, txt_filename
        )

        # Save all objects of this image in one TXT file
        with open(output_path, "w") as file:
            for annotation in yolo_annotations:
                file.write(annotation + "\n")

    print("XML to YOLO conversion completed!")


# ============================================================
# STEP 5: CSV TO YOLO CONVERSION
# ============================================================

def convert_csv():

    # Read CSV file
    data = pd.read_csv(CSV_FILE)

    # Create class name to ID mapping
    class_mapping = {}

    for i in range(len(CLASS_NAMES)):
        class_mapping[CLASS_NAMES[i]] = i

    # Group annotations by image.
    # One image may have multiple objects.
    for image_name, group in data.groupby(CSV_IMAGE_COLUMN):

        image_path = os.path.join(
            IMAGE_FOLDER, str(image_name)
        )

        # Read actual image dimensions
        with Image.open(image_path) as img:
            image_width, image_height = img.size

        yolo_annotations = []

        # Process every object belonging to this image
        for index, row in group.iterrows():

            class_name = row[CSV_CLASS_COLUMN]

            if class_name not in class_mapping:
                print("Unknown class:", class_name)
                continue

            class_id = class_mapping[class_name]

            # Extract bounding box coordinates
            xmin = float(row[CSV_XMIN_COLUMN])
            ymin = float(row[CSV_YMIN_COLUMN])
            xmax = float(row[CSV_XMAX_COLUMN])
            ymax = float(row[CSV_YMAX_COLUMN])

            # Convert into YOLO format
            result = convert_to_yolo(
                xmin, ymin, xmax, ymax,
                image_width, image_height, class_id
            )

            if result is not None:
                yolo_annotations.append(result)

        # Save one TXT file for this image
        txt_filename = os.path.splitext(
            os.path.basename(str(image_name))
        )[0] + ".txt"

        output_path = os.path.join(
            OUTPUT_FOLDER, txt_filename
        )

        with open(output_path, "w") as file:
            for annotation in yolo_annotations:
                file.write(annotation + "\n")

    print("CSV to YOLO conversion completed!")


# ============================================================
# STEP 6: COCO JSON TO YOLO CONVERSION
# ============================================================

def convert_coco():

    # Load COCO JSON file
    with open(COCO_JSON_FILE, "r") as file:
        coco_data = json.load(file)

    # Create image ID to image information mapping
    images = {}

    for image in coco_data["images"]:
        images[image["id"]] = image

    # COCO category IDs are not necessarily zero-based.
    # Create new consecutive YOLO IDs.
    categories = sorted(
        coco_data["categories"],
        key=lambda x: x["id"]
    )

    class_mapping = {}

    for i in range(len(categories)):
        class_mapping[categories[i]["id"]] = i

    # Group annotations according to image ID
    image_annotations = {}

    for annotation in coco_data["annotations"]:

        image_id = annotation["image_id"]

        if image_id not in image_annotations:
            image_annotations[image_id] = []

        image_annotations[image_id].append(annotation)

    # Process every image
    for image_id, image_info in images.items():

        filename = image_info["file_name"]

        image_width = image_info["width"]
        image_height = image_info["height"]

        yolo_annotations = []

        # Get all annotations for this image
        annotations = image_annotations.get(image_id, [])

        for annotation in annotations:

            # Get COCO category ID
            category_id = annotation["category_id"]

            if category_id not in class_mapping:
                continue

            class_id = class_mapping[category_id]

            # COCO bounding box format:
            # [x, y, width, height]

            x, y, width, height = annotation["bbox"]

            # Convert COCO format into corner coordinates
            xmin = x
            ymin = y
            xmax = x + width
            ymax = y + height

            # Convert into YOLO format
            result = convert_to_yolo(
                xmin, ymin, xmax, ymax,
                image_width, image_height, class_id
            )

            if result is not None:
                yolo_annotations.append(result)

        # Create corresponding TXT file
        txt_filename = os.path.splitext(filename)[0] + ".txt"

        output_path = os.path.join(
            OUTPUT_FOLDER, txt_filename
        )

        with open(output_path, "w") as file:
            for annotation in yolo_annotations:
                file.write(annotation + "\n")

    print("COCO JSON to YOLO conversion completed!")


# ============================================================
# STEP 7: RUN THE SELECTED CONVERSION
# ============================================================

if ANNOTATION_FORMAT == "xml":

    convert_xml()

elif ANNOTATION_FORMAT == "csv":

    convert_csv()

elif ANNOTATION_FORMAT == "coco":

    convert_coco()

else:

    print("Unsupported annotation format!")





# how to use it:
ANNOTATION_FORMAT = "xml"

IMAGE_FOLDER = "MyDataset/images"
ANNOTATION_FOLDER = "MyDataset/annotations"

CLASS_NAMES = ["Cat", "Dog", "Bird"]
