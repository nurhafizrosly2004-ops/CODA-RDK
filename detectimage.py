import cv2
from ultralytics import YOLO
import os

# --- CONFIGURATION ---
# Same model path as before
MODEL_PATH = r"C:\Users\CUTe\Desktop\CODA\runs\detect\suit_detector_run8\weights\best.pt"

# 👇 REPLACE THIS with the path to the image you want to test
IMAGE_PATH = r"C:\Users\CUTe\Documents\CITEC\Suit\images (1).jpg" 

# Confidence threshold (keep it same as your webcam test for consistency)
CONFIDENCE = 0.15

# --- INITIALIZATION ---
print(f"🔄 Attempting to load model from: {MODEL_PATH}")

if not os.path.exists(MODEL_PATH):
    print(f"❌ ERROR: The model file was not found!")
    exit()

if not os.path.exists(IMAGE_PATH):
    print(f"❌ ERROR: The image file was not found!")
    print(f"   path: {IMAGE_PATH}")
    print("   (Make sure you updated the IMAGE_PATH variable inside the code!)")
    exit()

try:
    model = YOLO(MODEL_PATH)
    print("✅ Model loaded successfully!")
except Exception as e:
    print(f"❌ Critical Error loading model: {e}")
    exit()

# --- PREDICTION ---
print(f"🖼️ Processing image: {IMAGE_PATH}...")

# Run the AI on the single image
# save=True will automatically save the result to a folder (usually runs/detect/predict)
results = model.predict(source=IMAGE_PATH, conf=CONFIDENCE, save=True)

# --- DISPLAY RESULTS ---
for r in results:
    # Print what it found to the terminal
    if len(r.boxes) > 0:
        print(f"🔔 DETECTED {len(r.boxes)} OBJECT(S)!")
        for box in r.boxes:
            # Get the class name (e.g., 'Suit') and confidence
            class_id = int(box.cls[0])
            conf = float(box.conf[0])
            class_name = model.names[class_id]
            print(f"   -> Found {class_name} with {conf:.2f} confidence")
    else:
        print("🤷 No objects detected in this image.")

    # Generate the visual image with boxes drawn
    annotated_frame = r.plot()

    # Show the image in a window
    # We use '0' in waitKey so it pauses indefinitely until you press a key
    cv2.imshow("Image Detection Result (Press any key to exit)", annotated_frame)
    cv2.waitKey(0) 

cv2.destroyAllWindows()
print("👋 Done.")