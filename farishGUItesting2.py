import sys
import os
import cv2
import time
import random
import numpy as np
from ultralytics import YOLO

from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtWidgets import QMainWindow, QLabel, QVBoxLayout, QWidget, QApplication
from PyQt6.QtGui import QImage, QPixmap
from PyQt6 import QtWidgets, uic

# This import connects your compiled resources (icons, backgrounds)
import resources_rc 

# --- CONFIGURATION ---
PATH_HUMAN_MODEL = 'yolov8m.pt' 
SCAN_INTERVAL = 5.0
MIN_BODY_HEIGHT_RATIO = 0.50 
DUPLICATE_THRESHOLD = 0.85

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

class BaseKioskWindow(QMainWindow):
    """Handles Camera and AI Logic for all event types"""
    def __init__(self, mode_key, ui_file):
        super().__init__()
        self.setWindowFlags(Qt.WindowType.FramelessWindowHint)
        uic.loadUi(ui_file, self) # Load the specific UI file
        
        self.mode_config = EVENT_MODES[mode_key]
        self.leaderboard = []
        self.last_scan_time = time.time()

        # Load AI Models
        try:
            self.human_model = YOLO(PATH_HUMAN_MODEL)
            model_path = self.mode_config['model']
            self.clothes_model = YOLO(model_path) if os.path.exists(model_path) else self.human_model
        except Exception as e:
            print(f"Error loading models: {e}")

        # Setup Camera
        self.capture = cv2.VideoCapture(0)
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_frame)
        self.timer.start(33)

        # Setup Leaderboard Layout (Assumes rank_container is a QWidget in Designer)
        if hasattr(self, 'rank_container'):
            self.rank_layout = QVBoxLayout(self.rank_container)
            self.rank_layout.setAlignment(Qt.AlignmentFlag.AlignTop)

    def is_duplicate(self, new_crop):
        if not self.leaderboard: return False
        hsv_new = cv2.cvtColor(new_crop, cv2.COLOR_BGR2HSV)
        hist_new = cv2.calcHist([hsv_new], [0, 1], None, [50, 60], [0, 180, 0, 256])
        cv2.normalize(hist_new, hist_new, 0, 1, cv2.NORM_MINMAX)
        for entry in self.leaderboard:
            hsv_old = cv2.cvtColor(entry['image'], cv2.COLOR_BGR2HSV)
            hist_old = cv2.calcHist([hsv_old], [0, 1], None, [50, 60], [0, 180, 0, 256])
            cv2.normalize(hist_old, hist_old, 0, 1, cv2.NORM_MINMAX)
            if cv2.compareHist(hist_new, hist_old, cv2.HISTCMP_CORREL) > DUPLICATE_THRESHOLD:
                return True
        return False

    def update_frame(self):
        ret, frame = self.capture.read()
        if not ret: return

        frame = cv2.flip(frame, 1)
        h_cam, w_cam, _ = frame.shape
        
        current_time = time.time()
        
        # --- AI DETECTION BLOCK ---
        if (current_time - self.last_scan_time) > SCAN_INTERVAL:
            # We don't change the last_scan_time yet, so it keeps trying until it finds a human
            
            # 1. Detect Human first (using a lower confidence for testing)
            results = self.human_model.predict(frame, classes=[0], verbose=True, conf=0.4)
            
            for r in results:
                for box in r.boxes:
                    # Move to CPU and convert to int
                    x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())
                    
                    # 2. Extract the person
                    crop = frame[max(0, y1):min(h_cam, y2), max(0, x1):min(w_cam, x2)]
                    
                    if crop.size > 0:
                        # 3. Detect Outfit on the CROP
                        # Lowered confidence to 0.3 to ensure we catch the outfit
                        c_res = self.clothes_model.predict(crop, verbose=True, conf=0.3)
                        
                        score = 0
                        rules = self.mode_config['rules']
                        
                        for cr in c_res:
                            # DEBUG: Print everything the AI sees to your terminal
                            if len(cr.boxes) == 0:
                                print("AI sees a person but NO outfit classes.")
                                
                            for cb in cr.boxes:
                                cls_id = int(cb.cls[0].cpu().item())
                                conf_val = float(cb.conf[0].cpu().item())
                                print(f"Detected Class {cls_id} with {conf_val:.2f} confidence")
                                
                                if cls_id in rules:
                                    score += rules[cls_id]['points']

                        if score > 0:
                            print(f"✅ Detection Success! Score: {score}")
                            self.last_scan_time = current_time # Reset timer only on success
                            self.update_leaderboard(score, crop)
                        break # Only process the first person found

        # --- RENDER TO QLABEL ---
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        qt_img = QImage(rgb_frame.data, w_cam, h_cam, w_cam * 3, QImage.Format.Format_RGB888)
        self.camera_frame.setPixmap(QPixmap.fromImage(qt_img).scaled(
            self.camera_frame.size(), 
            Qt.AspectRatioMode.KeepAspectRatioByExpanding, 
            Qt.TransformationMode.SmoothTransformation
        ))

        # --- UPDATE UI ---
        # Convert BGR to RGB for PyQt
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        qt_img = QImage(rgb_frame.data, w_cam, h_cam, w_cam * 3, QImage.Format.Format_RGB888)
        
        # Display in camera_frame Label (Assumes objectName 'camera_frame' in Designer)
        self.camera_frame.setPixmap(QPixmap.fromImage(qt_img).scaled(
            self.camera_frame.size(), 
            Qt.AspectRatioMode.KeepAspectRatioByExpanding, 
            Qt.TransformationMode.SmoothTransformation
        ))

    def update_leaderboard(self, score, crop):
        self.leaderboard.append({'score': score, 'image': crop.copy()})
        self.leaderboard.sort(key=lambda x: x['score'], reverse=True)
        self.leaderboard = self.leaderboard[:5]

        # Clear and redraw the sidebar widgets
        while self.rank_layout.count():
            item = self.rank_layout.takeAt(0)
            if item.widget(): item.widget().deleteLater()

        for entry in self.leaderboard:
            lbl = QLabel()
            lbl.setFixedSize(400, 600) # Adjust to fit your layout
            
            # Convert crop to Pixmap
            h, w, _ = entry['image'].shape
            rgb_thumb = cv2.cvtColor(entry['image'], cv2.COLOR_BGR2RGB)
            q_thumb = QImage(rgb_thumb.data, w, h, w*3, QImage.Format.Format_RGB888)
            
            lbl.setPixmap(QPixmap.fromImage(q_thumb).scaled(400, 600, Qt.AspectRatioMode.KeepAspectRatioByExpanding))
            lbl.setStyleSheet("border: 4px solid #FFD700; border-radius: 15px; background: black;")
            self.rank_layout.addWidget(lbl)

            # Optional: Add a text label for the score below the image
            score_lbl = QLabel(f"SCORE: {entry['score']} PTS")
            score_lbl.setStyleSheet("color: white; font-weight: bold; font-size: 20px;")
            self.rank_layout.addWidget(score_lbl)

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_Escape:
            self.capture.release()
            self.close()

# --- WINDOW CLASSES ---
class FormalWindow(BaseKioskWindow):
    def __init__(self): super().__init__("Formal", "formal.ui")

class WeddingWindow(BaseKioskWindow):
    def __init__(self): super().__init__("Wedding", "formal.ui")

class MosqueWindow(BaseKioskWindow):
    def __init__(self): super().__init__("Mosque", "mosque.ui")

# --- MAIN MENU ---
class CodaGUI(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowFlags(Qt.WindowType.FramelessWindowHint)
        uic.loadUi("testpicture.ui", self)
        
        self.btn_mosque.clicked.connect(self.open_mosque)
        self.btn_formal.clicked.connect(self.open_formal)
        self.btn_wedding.clicked.connect(self.open_wedding)
        self.show()
    
    def open_mosque(self):
        self.mosque_screen = MosqueWindow()
        self.mosque_screen.showFullScreen() 
    
    def open_formal(self):
        self.formal_screen = FormalWindow()
        self.formal_screen.showFullScreen() 
        
    def open_wedding(self):
        self.wedding_screen = WeddingWindow()
        self.wedding_screen.showFullScreen() 

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_Escape:
            self.close()

if __name__ == "__main__":
    app = QtWidgets.QApplication(sys.argv)
    window = CodaGUI()
    sys.exit(app.exec())