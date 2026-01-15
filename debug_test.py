import cv2
from ultralytics import YOLO
import os

print("--- DIAGNOSTIC TEST ---")

# 1. Check Camera
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("❌ Camera NOT detected!")
else:
    ret, frame = cap.read()
    if ret:
        h, w = frame.shape[:2]
        print(f"✅ Camera OK! Resolution: {w}x{h}")
    else:
        print("❌ Camera detected but sent no image.")
cap.release()

# 2. Check Human Model
print("\nTesting Human Model (yolov8n.pt)...")
try:
    human_model = YOLO('yolov8n.pt')
    print("✅ Human model loaded.")
except Exception as e:
    print(f"❌ FAILED to load human model: {e}")

# 3. Check Formal Model
print("\nTesting Formal Model (formal.pt)...")
model_path = r"C:\Users\CUTe\Desktop\CODA\formal.pt"
if os.path.exists(model_path):
    try:
        clothes_model = YOLO(model_path)
        print("✅ Formal model loaded.")
        # Check class names
        print(f"   Classes known by this model: {clothes_model.names}")
    except Exception as e:
        print(f"❌ Model file exists but failed to load: {e}")
else:
    print(f"❌ formal.pt NOT FOUND at {model_path}")

print("\n--- TEST END ---")