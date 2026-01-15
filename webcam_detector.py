import cv2
from ultralytics import YOLO
import os

# --- CONFIGURATION ---
# ⚠️ UPDATE THIS PATH AFTER TRAINING (Step 3) IS COMPLETE ⚠️
# Look at the output of train_model.py to see where "best.pt" was saved.
# Example: r"C:\Users\CUTe\Desktop\CODA\runs\detect\train9\weights\best.pt"
MODEL_PATH = r"C:\Users\CUTe\Desktop\CODA\runs\detect\suit_detector_run8\weights\best.pt"

# Define your class names here to match data.yaml
class_names = {
    0: "Suit",
    1: "T-shirt"
}

# --- INITIALIZATION ---
print(f"🔄 Attempting to load model from: {MODEL_PATH}")

if not os.path.exists(MODEL_PATH):
    print(f"❌ ERROR: The file was not found!")
    print(f"   path: {MODEL_PATH}")
    print("👉 Did you update the MODEL_PATH in the script after training?")
    exit()

try:
    model = YOLO(MODEL_PATH)
    print("✅ Model loaded successfully!")
except Exception as e:
    print(f"❌ Critical Error loading model: {e}")
    exit()

# Open Webcam
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("❌ Error: Could not open webcam.")
    exit()

# --- SETTINGS ---
CONFIDENCE = 0.50

print(f"👀 Detector started! Confidence: {CONFIDENCE}")
print("Press 'q' to quit.")

# --- MAIN LOOP ---
while True:
    ret, frame = cap.read()
    if not ret:
        print("Error: Failed to grab frame.")
        break
        
    # Run the AIscompar
    results = model.predict(source=frame, save=False, stream=True, conf=CONFIDENCE, verbose=False)

    for r in results:
        # Check if boxes exist
        if len(r.boxes) > 0:
            # Iterate through every object detected in the frame
            for box in r.boxes:
                cls_id = int(box.cls[0]) # Get class ID (0 or 1)
                obj_name = class_names.get(cls_id, "Unknown")
                conf = float(box.conf[0])
                
                # Print to terminal: "DETECTED: T-shirt (85%)"
                print(f"🔔 DETECTED: {obj_name} ({conf:.2f})")

        # Draw the box on the screen
        annotated_frame = r.plot()
        cv2.imshow("CODA Detector (Suit & Tshirt)", annotated_frame)

    # Press 'q' to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("👋 Detector stopped.")
