"""
Exam se pehle (internet ke saath) ye script ek baar chalao taake saare
pretrained models cache mein aa jayen aur exam mein dobara download
na karna pare.

Run:  python download_models.py
"""

# ---- Lab 09: YOLO weights (Ultralytics, current folder mein save hote hain) ----
try:
    from ultralytics import YOLO
    YOLO("yolov8n.pt")          # object detection
    YOLO("yolov8n-pose.pt")     # pose estimation
    print("[OK] YOLO weights")
except Exception as e:
    print("[FAIL] YOLO weights:", e)

# ---- Lab 09: SSD300-VGG16 and RetinaNet-ResNet50-FPN (torchvision cache) ----
try:
    from torchvision.models.detection import (
        ssd300_vgg16, SSD300_VGG16_Weights,
        retinanet_resnet50_fpn, RetinaNet_ResNet50_FPN_Weights,
    )
    ssd300_vgg16(weights=SSD300_VGG16_Weights.DEFAULT)
    retinanet_resnet50_fpn(weights=RetinaNet_ResNet50_FPN_Weights.DEFAULT)
    print("[OK] SSD300 + RetinaNet weights")
except Exception as e:
    print("[FAIL] SSD/RetinaNet weights:", e)

# ---- Lab 08 R-CNN task: ResNet18 weights ----
try:
    from torchvision.models import resnet18, ResNet18_Weights
    resnet18(weights=ResNet18_Weights.DEFAULT)
    print("[OK] ResNet18 weights")
except Exception as e:
    print("[FAIL] ResNet18 weights:", e)

# ---- Lab 09 manual (SSD via TensorFlow): saved_model folder ----
# Manual mein tf.saved_model.load("ssd_mobilenet_v2_fpnlite_320x320/saved_model")
# hai. Ye folder TensorFlow Hub / TF2 Detection Model Zoo se manually download
# karna padta hai, is script se automatic nahi hota.
print("NOTE: TF SSD saved_model, COLMAP aur keras-frcnn repo manually download karne hain.")
