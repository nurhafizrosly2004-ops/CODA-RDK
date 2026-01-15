import sys
import os
import cv2
import time
import random
import numpy as np
import resources_rc

from PySide6.QtCore import Qt, QTimer, QSize
from PySide6.QtWidgets import QApplication, QMainWindow, QLabel, QPushButton, QWidget, QVBoxLayout, QMessageBox
from PySide6.QtGui import QImage, QPixmap
from ultralytics import YOLO

# --- CONFIGURATION ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# 🚀 MODEL SETTINGS
PATH_HUMAN_MODEL = 'yolov8m.pt' 
BACKGROUND_IMAGE = "kkk2.jpg"

# Layout
TOTAL_W, TOTAL_H = 2160, 3840
SIDEBAR_W = 600
CAM_W = TOTAL_W - SIDEBAR_W
CAM_H = TOTAL_H 

# 📷 CAMERA SETTINGS
ROTATE_CAMERA = False 

# --- 🛡️ FILTERS ---
SCAN_INTERVAL = 5.0
MIN_BODY_HEIGHT_RATIO = 0.50 
FORCE_PORTRAIT_ASPECT = True
DUPLICATE_THRESHOLD = 0.85

STYLE_WHITE_BTN = """
    QPushButton {
        background-color: rgba(255, 255, 255, 0.95); 
        color: black; border: 4px solid #111; border-radius: 30px; 
        font-weight: bold; font-size: 60px; font-family: Arial; padding: 20px;
    }
    QPushButton:hover { background-color: white; border: 4px solid #00AAFF; }
    QPushButton:disabled { background-color: #888; color: #ccc; border: 4px solid #555; }
"""

EVENT_MODES = {
    "Formal": {
        "model": "formal.pt", "conf": 0.70,
        "rules": { 0: {"name": "Smart Suit", "points": 70} }
    },
    "Wedding": {
        "model": "wedding.pt", "conf": 0.80,
        "rules": { 0: {"name": "Baju Melayu", "points": 30}, 1: {"name": "Sampin", "points": 25}, 2: {"name": "Songkok", "points": 15}, 3: {"name": "Baju Kebaya", "points": 80} }
    },
    "Mosque": {
        "model": "mosque.pt", "conf": 0.50,
        "rules": { 0: {"name": "Tshirt", "points": 75} }
    }
}

class KioskWindow(QMainWindow):
    def __init__(self, mode_key, parent_menu=None):
        super().__init__()
        self.setWindowTitle("CODA Kiosk")
        self.parent_menu = parent_menu # Reference to re-enable button later
        
        self.display_label = QLabel()
        self.display_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.display_label.setStyleSheet("background-color: black;")
        self.setCentralWidget(self.display_label)
        
        self.mode_config = EVENT_MODES[mode_key]
        self.leaderboard = []
        self.last_captured_crop = None
        self.last_score = 0
        self.msg_text = "READY TO SCAN"
        self.msg_color = (255, 255, 255)
        
        self.sidebar_bg = np.zeros((TOTAL_H, SIDEBAR_W, 3), dtype=np.uint8)
        self.sidebar_bg[:] = (30, 30, 30)

        # AI LOAD - SAFE GUARD
        try:
            print(f"⏳ Loading Better Human AI ({PATH_HUMAN_MODEL})...")
            self.human_model = YOLO(PATH_HUMAN_MODEL) 
            
            model_path = os.path.join(BASE_DIR, self.mode_config['model'])
            if os.path.exists(model_path):
                self.clothes_model = YOLO(model_path)
            else:
                self.clothes_model = self.human_model
        except Exception as e:
            print(f"❌ MODEL ERROR: {e}")
            self.close()
            return

        self.capture = cv2.VideoCapture(0)
        self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
        self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
        
        self.last_scan_time = time.time()
        self.center_tolerance = 300 
        
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_loop)
        self.timer.start(30)
        self.showFullScreen()

    def closeEvent(self, event):
        """When window closes, tell Main Menu to enable the button again"""
        self.capture.release()
        self.timer.stop()
        if self.parent_menu:
            self.parent_menu.reset_buttons()
        event.accept()

    def check_full_body(self, box_w, box_h, screen_h):
        if (box_h / screen_h) < MIN_BODY_HEIGHT_RATIO:
            return False, "⚠️ STEP CLOSER"
        if FORCE_PORTRAIT_ASPECT and (box_w > box_h * 0.9):
            return False, "⚠️ STAND STRAIGHT"
        return True, "OK"

    def is_duplicate(self, new_crop):
        if not self.leaderboard: return False
        hsv_new = cv2.cvtColor(new_crop, cv2.COLOR_BGR2HSV)
        hist_new = cv2.calcHist([hsv_new], [0, 1], None, [50, 60], [0, 180, 0, 256])
        cv2.normalize(hist_new, hist_new, 0, 1, cv2.NORM_MINMAX)

        for entry in self.leaderboard:
            if 'image' not in entry: continue
            hsv_old = cv2.cvtColor(entry['image'], cv2.COLOR_BGR2HSV)
            hist_old = cv2.calcHist([hsv_old], [0, 1], None, [50, 60], [0, 180, 0, 256])
            cv2.normalize(hist_old, hist_old, 0, 1, cv2.NORM_MINMAX)
            
            similarity = cv2.compareHist(hist_new, hist_old, cv2.HISTCMP_CORREL)
            if similarity > DUPLICATE_THRESHOLD: return True
        return False

    def update_loop(self):
        ret, frame = self.capture.read()
        if not ret: return

        frame = cv2.flip(frame, 1)
        if ROTATE_CAMERA:
            frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
            frame_resized = cv2.resize(frame, (CAM_W, CAM_H))
        else:
            h, w, _ = frame.shape
            target_ratio = CAM_W / CAM_H
            if w / h > target_ratio:
                new_w = int(h * target_ratio)
                start_x = (w - new_w) // 2
                frame = frame[:, start_x:start_x+new_w]
            else:
                new_h = int(w / target_ratio)
                start_y = (h - new_h) // 2
                frame = frame[start_y:start_y+new_h, :]
            frame_resized = cv2.resize(frame, (CAM_W, CAM_H))

        canvas = np.zeros((TOTAL_H, TOTAL_W, 3), dtype=np.uint8)
        h_cam, w_cam, _ = frame_resized.shape
        center_x, center_y = w_cam // 2, h_cam // 2
        
        current_time = time.time()
        time_left = SCAN_INTERVAL - (current_time - self.last_scan_time)
        
        if time_left > 0:
            p_width = int(w_cam * (1 - (time_left / SCAN_INTERVAL)))
            color = (0, 255, 0) if time_left > 1.5 else (0, 255, 255)
            cv2.line(frame_resized, (0, h_cam-10), (p_width, h_cam-10), color, 20)
        
        if time_left <= 0:
            self.last_scan_time = current_time 
            results = self.human_model.predict(frame_resized, classes=[0], verbose=False, conf=0.6)
            best_box = None
            
            for r in results:
                for box in r.boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    cx = (x1 + x2) // 2
                    if abs(cx - center_x) < self.center_tolerance:
                        best_box = (x1, y1, x2, y2)
                        break
            
            if best_box:
                x1, y1, x2, y2 = best_box
                box_w = x2 - x1
                box_h = y2 - y1
                
                valid_body, err_msg = self.check_full_body(box_w, box_h, h_cam)
                
                if not valid_body:
                    self.msg_text = err_msg
                    self.msg_color = (0, 0, 255) 
                    cv2.rectangle(frame_resized, (x1, y1), (x2, y2), (0, 0, 255), 10)
                else:
                    crop = frame_resized[max(0, y1):min(h_cam, y2), max(0, x1):min(w_cam, x2)]
                    clothes_res = self.clothes_model.predict(crop, verbose=False, conf=self.mode_config['conf'])
                    score = 0
                    items = []
                    rules = self.mode_config['rules']
                    
                    for cr in clothes_res:
                        for cbox in cr.boxes:
                            cls_id = int(cbox.cls[0])
                            if cls_id in rules: 
                                score += rules[cls_id]['points']
                                items.append(rules[cls_id]['name'])
                    
                    if score == 0:
                        self.msg_text = "❌ NO FASHION DETECTED"
                        self.msg_color = (0, 165, 255)
                    elif self.is_duplicate(crop):
                        self.msg_text = "⚠️ ALREADY SCANNED"
                        self.msg_color = (0, 165, 255)
                    else:
                        score += random.randint(1, 10)
                        self.last_score = score
                        self.last_captured_crop = crop.copy()
                        self.msg_text = f"✅ SCORE: {score} PTS"
                        self.msg_color = (0, 255, 0)
                        cv2.rectangle(frame_resized, (0,0), (w_cam, h_cam), (255, 255, 255), 50)
                        self.leaderboard.append({'score': score, 'items': items, 'image': crop.copy()})
                        self.leaderboard.sort(key=lambda x: x['score'], reverse=True)
                        self.leaderboard = self.leaderboard[:5]
            else:
                self.msg_text = "❌ NO HUMAN FOUND"
                self.msg_color = (100, 100, 100)

        box_s = 350
        cv2.rectangle(frame_resized, (center_x - box_s, center_y - box_s), (center_x + box_s, center_y + box_s), (200, 200, 200), 4)
        
        overlay = frame_resized.copy()
        cv2.rectangle(overlay, (0, h_cam - 150), (w_cam, h_cam), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.6, frame_resized, 0.4, 0, frame_resized)
        
        text_size = cv2.getTextSize(self.msg_text, cv2.FONT_HERSHEY_TRIPLEX, 2.0, 3)[0]
        text_x = (w_cam - text_size[0]) // 2
        cv2.putText(frame_resized, self.msg_text, (text_x, h_cam - 60), cv2.FONT_HERSHEY_TRIPLEX, 2.0, self.msg_color, 3)

        canvas[0:CAM_H, 0:CAM_W] = frame_resized
        
        sidebar = self.sidebar_bg.copy()
        cv2.putText(sidebar, "RESULT", (50, 100), cv2.FONT_HERSHEY_TRIPLEX, 2.0, (255, 255, 255), 3)
        if self.last_captured_crop is not None:
            target_w = SIDEBAR_W - 100
            sh, sw, _ = self.last_captured_crop.shape
            scale = target_w / sw
            new_h = int(sh * scale)
            if new_h > 600: new_h = 600
            res_crop = cv2.resize(self.last_captured_crop, (target_w, new_h))
            sidebar[150:150+new_h, 50:50+target_w] = res_crop
            cv2.putText(sidebar, f"{self.last_score} PTS", (50, 850), cv2.FONT_HERSHEY_TRIPLEX, 3.0, (0, 255, 0), 5)
        
        cv2.line(sidebar, (50, 1000), (SIDEBAR_W-50, 1000), (100, 100, 100), 5)
        cv2.putText(sidebar, "TOP 5", (50, 1100), cv2.FONT_HERSHEY_TRIPLEX, 2.0, (0, 215, 255), 3)
        
        start_y = 1200
        for idx, entry in enumerate(self.leaderboard):
            y = start_y + (idx * 220)
            cv2.putText(sidebar, f"#{idx+1}", (50, y+100), cv2.FONT_HERSHEY_TRIPLEX, 1.5, (255, 255, 255), 3)
            if 'image' in entry:
                thumb = cv2.resize(entry['image'], (150, 180))
                sidebar[y:y+180, 150:300] = thumb
            cv2.putText(sidebar, f"{entry['score']} PTS", (320, y+110), cv2.FONT_HERSHEY_TRIPLEX, 1.3, (0, 255, 0), 3)

        canvas[0:TOTAL_H, CAM_W:TOTAL_W] = sidebar
        
        rgb_canvas = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
        qt_img = QImage(rgb_canvas.data, TOTAL_W, TOTAL_H, TOTAL_W*3, QImage.Format_RGB888)
        self.display_label.setPixmap(QPixmap.fromImage(qt_img).scaled(
            self.display_label.size(), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
        ))

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_Escape:
            self.close()

class MainMenu(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowFlags(Qt.WindowType.FramelessWindowHint)
        self.central_widget = QWidget()
        self.setCentralWidget(self.central_widget)
        
        self.bg_label = QLabel(self.central_widget)
        self.bg_label.setScaledContents(True)
        img_path = os.path.join(BASE_DIR, BACKGROUND_IMAGE)
        if os.path.exists(img_path):
            self.bg_label.setPixmap(QPixmap(img_path))
        else:
            self.bg_label.setStyleSheet("background-color: #111;")

        self.create_buttons()
        self.active_windows = []
        self.showFullScreen()

    def resizeEvent(self, event):
        self.bg_label.setGeometry(self.rect())
        super().resizeEvent(event)

    def create_buttons(self):
        container = QWidget(self.central_widget)
        container.setGeometry(0, 0, TOTAL_W, TOTAL_H)
        layout = QVBoxLayout(container)
        layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.setSpacing(80)
        
        title = QLabel("CODA SYSTEM")
        title.setStyleSheet("color: white; font-size: 100px; font-weight: bold; font-family: Arial; background-color: rgba(0,0,0,0.5); padding: 20px; border-radius: 20px;")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(title)
        
        btn_size = QSize(800, 200) 
        # We save buttons to a list so we can re-enable them later
        self.buttons = []
        self.add_btn(layout, "MOSQUE EVENT", "Mosque", btn_size)
        self.add_btn(layout, "FORMAL EVENT", "Formal", btn_size)
        self.add_btn(layout, "WEDDING EVENT", "Wedding", btn_size)
        layout.setContentsMargins(100, 100, 100, 100)

    def add_btn(self, layout, text, mode, size):
        btn = QPushButton(text)
        btn.setFixedSize(size)
        btn.setStyleSheet(STYLE_WHITE_BTN)
        # DISABLE BUTTON ON CLICK
        btn.clicked.connect(lambda: self.launch(mode, btn))
        layout.addWidget(btn)
        self.buttons.append(btn)

    def launch(self, mode, btn):
        # 1. Disable all buttons to prevent double-clicking
        for b in self.buttons: b.setEnabled(False)
        
        print(f"🚀 Launching {mode}...")
        # Pass 'self' (the menu) so the Kiosk window can tell us when it closes
        win = KioskWindow(mode, parent_menu=self)
        self.active_windows.append(win)
        win.show()

    def reset_buttons(self):
        """Called when KioskWindow closes"""
        for b in self.buttons: b.setEnabled(True)

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_Escape:
            self.close()

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainMenu()
    sys.exit(app.exec())