import cv2
import time
import numpy as np
import os
import random
from ultralytics import YOLO

# --- ⚙️ MASTER CONFIGURATION ---
MODELS_DIR = r"C:\Users\CUTe\Desktop\CODA"

# --- 🎮 LIVE CALIBRATION DEFAULTS ---
CURRENT_ROTATION = 1  # 0=None, 1=90CW, 2=180, 3=90CCW
MIRROR_MODE = True    
IS_FULLSCREEN = True  # Start in Fullscreen

EVENT_MODES = {
    "1": {
        "name": "Formal Event",
        "model_file": "formal.pt",
        "conf_threshold": 0.70,
        "rules": { 0: {"name": "Smart Suit", "points": 70} }
    },
    "2": {
        "name": "Wedding Event",
        "model_file": "wedding.pt",
        "conf_threshold": 0.80,
        "rules": {
            0: {"name": "Baju Melayu", "points": 30},
            1: {"name": "Sampin",      "points": 25},
            2: {"name": "Songkok",     "points": 15},
            3: {"name": "Baju Kebaya", "points": 80},
            4: {"name": "Sandal",      "points": 10},
        }
    },
    "3": {
        "name": "Mosque Event",
        "model_file": "mosque.pt",
        "conf_threshold": 0.50,
        "rules": { 0: {"name": "Tshirt", "points": 75} }
    }
}

PATH_HUMAN_MODEL = 'yolov8n.pt' 

# --- 🖥️ 4K RESOLUTION SETTINGS ---
SCREEN_W = 3840
SCREEN_H = 2160
SIDEBAR_W = int(SCREEN_W * 0.25)
CAM_DISPLAY_W = SCREEN_W - SIDEBAR_W
CAM_DISPLAY_H = SCREEN_H

SCAN_INTERVAL = 4.0      
CENTER_TOLERANCE = 450

def run_kiosk(mode_config):
    # Use global variables for live toggling
    global CURRENT_ROTATION, MIRROR_MODE, IS_FULLSCREEN

    event_name = mode_config['name']
    model_filename = mode_config['model_file']
    scoring_rules = mode_config['rules']
    current_conf_threshold = mode_config['conf_threshold']
    
    clothes_model_path = os.path.join(MODELS_DIR, model_filename)
    print(f"\n🚀 STARTING MODE: {event_name}")
    print("ℹ️  CONTROLS: 'r'=Rotate | 'm'=Mirror | 'f'=Window Mode")
    
    if not os.path.exists(clothes_model_path):
        print(f"❌ ERROR: File not found at {clothes_model_path}")
        input("Press Enter to return...")
        return

    try:
        print("⏳ Loading AI Models...")
        human_model = YOLO(PATH_HUMAN_MODEL)
        clothes_model = YOLO(clothes_model_path)
    except Exception as e:
        print(f"❌ CRITICAL ERROR LOADING AI: {e}")
        input("Press Enter to return...")
        return

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)

    if not cap.isOpened():
        print("❌ Error: Could not open webcam.")
        return

    window_name = "Smart Fashion Mirror"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    
    # Apply initial Fullscreen state
    cv2.resizeWindow(window_name, SCREEN_W, SCREEN_H)
    cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    last_scan_time = time.time()
    leaderboard = [] 
    last_captured_crop = None
    last_score = 0
    scan_status_message = f"Mode: {event_name}"

    sidebar_bg = np.zeros((SCREEN_H, SIDEBAR_W, 3), dtype=np.uint8)
    sidebar_bg[:] = (40, 40, 40) 

    while True:
        ret, frame = cap.read()
        if not ret: break
        
        # --- 🎮 LIVE ADJUSTMENT LOGIC ---
        if CURRENT_ROTATION == 1:
            frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
        elif CURRENT_ROTATION == 2:
            frame = cv2.rotate(frame, cv2.ROTATE_180)
        elif CURRENT_ROTATION == 3:
            frame = cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)

        if MIRROR_MODE:
            frame = cv2.flip(frame, 1)

        raw_h, raw_w = frame.shape[:2]
        raw_center_x = raw_w // 2

        # --- A. LIVE DETECTION ---
        results = human_model.predict(frame, classes=[0], verbose=False, conf=0.5)
        
        best_person_box = None
        min_dist = float('inf')
        is_centered = False
        
        tolerance_scaled = CENTER_TOLERANCE * (raw_w / 1080.0)

        for r in results:
            for box in r.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cx = (x1 + x2) // 2
                dist = abs(cx - raw_center_x)
                
                if dist < min_dist:
                    min_dist = dist
                    best_person_box = (x1, y1, x2, y2)
                    if dist < tolerance_scaled:
                        is_centered = True
                    else:
                        is_centered = False

        if best_person_box:
            bx1, by1, bx2, by2 = best_person_box
            color = (0, 255, 0) if is_centered else (0, 0, 255)
            label = "READY" if is_centered else "CENTER"
            cv2.rectangle(frame, (bx1, by1), (bx2, by2), color, 4)
            cv2.putText(frame, label, (bx1, by1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)

        # --- PREPARE 4K CANVAS ---
        canvas = np.zeros((SCREEN_H, SCREEN_W, 3), dtype=np.uint8)
        
        scale_factor = CAM_DISPLAY_H / raw_h
        new_w = int(raw_w * scale_factor)
        new_h = int(raw_h * scale_factor)
        
        frame_resized = cv2.resize(frame, (new_w, new_h))
        x_offset = (CAM_DISPLAY_W - new_w) // 2
        
        if x_offset >= 0:
            canvas[0:new_h, x_offset:x_offset+new_w] = frame_resized
        else:
            start_x = abs(x_offset)
            canvas[0:new_h, 0:CAM_DISPLAY_W] = frame_resized[:, start_x:start_x+CAM_DISPLAY_W]

        # --- B. SCANNING LOGIC ---
        current_time = time.time()
        time_left = SCAN_INTERVAL - (current_time - last_scan_time)
        
        if time_left > 0:
            p_width = int(CAM_DISPLAY_W * (1 - (time_left / SCAN_INTERVAL)))
            cv2.line(canvas, (0, SCREEN_H-10), (p_width, SCREEN_H-10), (0, 255, 0), 10)
        
        if time_left <= 0:
            last_scan_time = current_time
            if best_person_box and is_centered:
                scan_status_message = "✅ PROCESSING..."
                x1, y1, x2, y2 = best_person_box
                pad = 40
                cy1, cy2 = max(0, y1-pad), min(raw_h, y2+pad)
                cx1, cx2 = max(0, x1-pad), min(raw_w, x2+pad)
                person_crop = frame[cy1:cy2, cx1:cx2] 
                last_captured_crop = person_crop.copy()
                clothes_results = clothes_model.predict(person_crop, verbose=False, conf=current_conf_threshold)
                temp_score = 0
                temp_items = []
                for cr in clothes_results:
                    for cbox in cr.boxes:
                        cls_id = int(cbox.cls[0])
                        conf_score = float(cbox.conf[0])
                        if cls_id in scoring_rules:
                            item = scoring_rules[cls_id]
                            temp_score += item['points']
                            item_label = f"{item['name']} ({int(conf_score*100)}%)"
                            temp_items.append(item_label)
                last_score = temp_score
                if temp_score > 0:
                    temp_score += random.randint(1, 15)
                    last_score = temp_score
                    scan_status_message = "✅ SCAN COMPLETE"
                    new_entry = {'score': temp_score, 'items': temp_items, 'image': person_crop.copy()}
                    leaderboard.append(new_entry)
                    leaderboard.sort(key=lambda x: x['score'], reverse=True)
                    leaderboard = leaderboard[:5] 
                    if x_offset >= 0: cv2.rectangle(canvas, (x_offset, 0), (x_offset+new_w, CAM_DISPLAY_H), (255, 255, 255), 30)
                else:
                    scan_status_message = "❌ NO ITEMS DETECTED"
            else:
                scan_status_message = "❌ ALIGN WITH GREEN BOX"

        # --- SIDEBAR UI ---
        sidebar = sidebar_bg.copy()
        cv2.putText(sidebar, event_name.upper(), (40, 100), cv2.FONT_HERSHEY_TRIPLEX, 1.5, (0, 255, 255), 2)
        
        # Display Status Info
        rot_text = ["0 (None)", "90 CW", "180", "90 CCW"][CURRENT_ROTATION]
        screen_text = "FULL" if IS_FULLSCREEN else "WIN"
        calib_msg = f"Rot:{rot_text} | Mir:{MIRROR_MODE} | Scr:{screen_text}"
        cv2.putText(sidebar, calib_msg, (20, SCREEN_H - 100), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (100, 100, 100), 1)

        if last_captured_crop is not None:
            sh, sw, _ = last_captured_crop.shape
            target_w = SIDEBAR_W - 80
            scale = target_w / sw
            new_h = int(sh * scale)
            if new_h > 800: new_h = 800
            resized_crop = cv2.resize(last_captured_crop, (target_w, new_h))
            y_offset = 150
            x_offset_sb = (SIDEBAR_W - target_w) // 2
            sidebar[y_offset:y_offset+new_h, x_offset_sb:x_offset_sb+target_w] = resized_crop
            score_color = (0, 255, 0) if last_score > 0 else (100, 100, 100)
            cv2.putText(sidebar, f"SCORE: {last_score}", (40, y_offset + new_h + 80), cv2.FONT_HERSHEY_TRIPLEX, 2.5, score_color, 4)
        else:
            cv2.putText(sidebar, "Stand in box...", (40, 400), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (150, 150, 150), 2)

        line_y = 1000 
        cv2.line(sidebar, (40, line_y), (SIDEBAR_W-40, line_y), (100, 100, 100), 4)
        cv2.putText(sidebar, "TOP RANKING", (40, line_y + 80), cv2.FONT_HERSHEY_TRIPLEX, 1.5, (0, 255, 255), 2)
        start_list_y = line_y + 150
        row_h = 150 
        for idx, entry in enumerate(leaderboard):
            y_pos = start_list_y + (idx * row_h)
            if 'image' in entry:
                thumb = cv2.resize(entry['image'], (100, 120))
                h_t, w_t, _ = thumb.shape
                sidebar[y_pos:y_pos+h_t, 40:40+w_t] = thumb
            cv2.putText(sidebar, f"#{idx+1} {entry['score']} pts", (160, y_pos + 60), cv2.FONT_HERSHEY_TRIPLEX, 1.2, (255,255,255), 2)
            items_str = ", ".join(entry['items'][:2]) if entry['items'] else "-"
            cv2.putText(sidebar, items_str, (160, y_pos + 100), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (180, 180, 180), 2)

        cv2.putText(sidebar, scan_status_message, (40, SCREEN_H - 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 0), 2)
        canvas[0:SCREEN_H, CAM_DISPLAY_W:SCREEN_W] = sidebar
        cv2.imshow(window_name, canvas)

        # --- 🎮 KEYBOARD CONTROLS ---
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('r'): # Rotate
            CURRENT_ROTATION = (CURRENT_ROTATION + 1) % 4
        elif key == ord('m'): # Mirror
            MIRROR_MODE = not MIRROR_MODE
        elif key == ord('f'): # Toggle Window/Fullscreen
            IS_FULLSCREEN = not IS_FULLSCREEN
            if IS_FULLSCREEN:
                cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
            else:
                cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_NORMAL)

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    while True:
        print("\n" + "="*30)
        print("   👔 AI FASHION KIOSK (Live Adjust) 👗   ")
        print("="*30)
        print("1. Formal Event")
        print("2. Wedding Event")
        print("3. Mosque Event")
        print("q. Exit")
        choice = input("\nSelect Mode: ").strip().lower()
        if choice == 'q': break
        if choice in EVENT_MODES: run_kiosk(EVENT_MODES[choice])
        else: print("Invalid choice.")