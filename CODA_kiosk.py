import cv2
import time
import numpy as np
from ultralytics import YOLO

# --- CONFIGURATION ---
PATH_HUMAN_MODEL = 'yolov8n.pt'
# ⚠️ UPDATE THIS PATH to your actual trained model
PATH_CLOTHES_MODEL = r"C:\Users\CUTe\Desktop\CODA\runs\detect\Tshirt_detector_run10\weights\best.pt"

SCORING_RULES = {
    0: {"name": "Suit",    "points": 50},
    1: {"name": "T-shirt", "points": 10},
}

# Settings
SCAN_INTERVAL = 5.0    # Seconds between scans
CENTER_TOLERANCE = 150 # Pixels

# --- UI DIMENSIONS ---
CAM_W, CAM_H = 1280, 720
SIDEBAR_W = 400
TOTAL_W = CAM_W + SIDEBAR_W
TOTAL_H = CAM_H

# --- INITIALIZATION ---
print("⏳ Loading Models...")
human_model = YOLO(PATH_HUMAN_MODEL)
clothes_model = YOLO(PATH_CLOTHES_MODEL)
print("✅ Ready!")

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_W)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_H)

# State Variables
last_scan_time = time.time()
leaderboard = [] # List to store entries

# Sidebar placeholders
last_captured_crop = None
last_score = 0
last_items = []
scan_status_message = "Waiting for next scan..."

# Create sidebar background
sidebar_bg = np.zeros((TOTAL_H, SIDEBAR_W, 3), dtype=np.uint8)
sidebar_bg[:] = (40, 40, 40) 

while True:
    ret, frame = cap.read()
    if not ret: break
    
    # Mirror and Prep Canvas
    frame = cv2.flip(frame, 1)
    canvas = np.zeros((TOTAL_H, TOTAL_W, 3), dtype=np.uint8)
    
    # Camera Feed
    frame_resized = cv2.resize(frame, (CAM_W, CAM_H))
    canvas[0:CAM_H, 0:CAM_W] = frame_resized

    # ---------------------------
    # 2. SCANNING LOGIC
    # ---------------------------
    current_time = time.time()
    time_left = SCAN_INTERVAL - (current_time - last_scan_time)
    
    # Progress Bar
    progress_width = int(CAM_W * (1 - (time_left / SCAN_INTERVAL)))
    cv2.line(canvas, (0, CAM_H-5), (progress_width, CAM_H-5), (0, 255, 0), 5)

    if time_left <= 0:
        last_scan_time = current_time
        scan_status_message = "Scanning..."
        
        # Detect Person
        results = human_model.predict(frame, classes=[0], verbose=False, conf=0.5)
        detected_box = None
        person_boxes = [box for r in results for box in r.boxes]
        
        if len(person_boxes) == 1:
            box = person_boxes[0]
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            center_x = (x1 + x2) // 2
            
            if abs(center_x - (CAM_W // 2)) < CENTER_TOLERANCE:
                detected_box = (x1, y1, x2, y2)
        
        if detected_box:
            x1, y1, x2, y2 = detected_box
            
            # Crop Image
            pad = 40
            cy1, cy2 = max(0, y1-pad), min(CAM_H, y2+pad)
            cx1, cx2 = max(0, x1-pad), min(CAM_W, x2+pad)
            person_crop = frame[cy1:cy2, cx1:cx2]
            
            # Save for display
            last_captured_crop = person_crop.copy()
            
            # Run Clothes Model
            clothes_results = clothes_model.predict(person_crop, verbose=False, conf=0.5)
            
            # Score
            temp_score = 0
            temp_items = []
            for cr in clothes_results:
                for cbox in cr.boxes:
                    cls_id = int(cbox.cls[0])
                    if cls_id in SCORING_RULES:
                        item = SCORING_RULES[cls_id]
                        temp_score += item['points']
                        temp_items.append(item['name'])
            
            last_score = temp_score
            last_items = temp_items
            scan_status_message = "✅ SCAN COMPLETE"
            
            # --- LEADERBOARD UPDATE ---
            # Save the IMAGE inside the list too!
            new_entry = {
                'score': temp_score, 
                'items': temp_items, 
                'image': person_crop.copy() # <--- Store the image
            }
            leaderboard.append(new_entry)
            leaderboard.sort(key=lambda x: x['score'], reverse=True)
            leaderboard = leaderboard[:5] # Keep Top 5
            
            cv2.rectangle(canvas, (0,0), (CAM_W, CAM_H), (255, 255, 255), 10)
        else:
            scan_status_message = "❌ NO TARGET CENTERED"

    # ---------------------------
    # 3. SIDEBAR DRAWING
    # ---------------------------
    sidebar = sidebar_bg.copy()
    
    # === TOP SECTION (Current User) ===
    cv2.putText(sidebar, "YOUR RESULT", (20, 40), cv2.FONT_HERSHEY_TRIPLEX, 0.8, (255, 255, 255), 1)
    
    if last_captured_crop is not None:
        # Resize logic for top image
        sh, sw, _ = last_captured_crop.shape
        scale = 200 / sh
        new_w = int(sw * scale)
        if new_w > 360: new_w = 360
        new_h = int(sh * scale)
        resized_crop = cv2.resize(last_captured_crop, (new_w, new_h))
        
        x_offset = (SIDEBAR_W - new_w) // 2
        sidebar[60:60+new_h, x_offset:x_offset+new_w] = resized_crop
        cv2.putText(sidebar, f"SCORE: {last_score}", (20, 300), cv2.FONT_HERSHEY_TRIPLEX, 1.2, (0, 255, 0), 2)
    else:
        cv2.putText(sidebar, "Stand in center...", (20, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (150, 150, 150), 1)

    cv2.line(sidebar, (20, 330), (380, 330), (100, 100, 100), 2)

    # === BOTTOM SECTION (Leaderboard with Images) ===
    cv2.putText(sidebar, "TOP 5 RANKING", (20, 370), cv2.FONT_HERSHEY_TRIPLEX, 0.8, (0, 255, 255), 1)
    
    start_y = 400
    row_height = 60
    
    for idx, entry in enumerate(leaderboard):
        y_pos = start_y + (idx * row_height)
        
        # 1. Draw Thumbnail Image
        if 'image' in entry:
            thumb_img = entry['image']
            # Resize to a fixed thumbnail (e.g., 40x50 pixels)
            thumb_resized = cv2.resize(thumb_img, (45, 55))
            
            # Paste it onto the sidebar
            # Ensure it doesn't go out of bounds
            h_t, w_t, _ = thumb_resized.shape
            sidebar[y_pos:y_pos+h_t, 20:20+w_t] = thumb_resized
        
        # 2. Draw Text (Shifted to the right of the image)
        text_x = 80
        rank = idx + 1
        color = (0, 215, 255) if rank == 1 else (200, 200, 200)
        
        cv2.putText(sidebar, f"#{rank}  {entry['score']} pts", (text_x, y_pos + 25), cv2.FONT_HERSHEY_TRIPLEX, 0.6, color, 1)
        
        # Items list (small text below score)
        items_str = ", ".join(entry['items'][:2]) # Only show first 2 items to fit
        if not items_str: items_str = "-"
        cv2.putText(sidebar, items_str, (text_x, y_pos + 45), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 150), 1)

    # Status Footer
    cv2.putText(sidebar, scan_status_message, (20, TOTAL_H - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 1)

    # Final Display
    canvas[0:TOTAL_H, CAM_W:TOTAL_W] = sidebar
    cv2.imshow("Fashion Kiosk V4", canvas)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()