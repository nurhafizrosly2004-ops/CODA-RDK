from ultralytics import YOLO

# Load your models
human = YOLO('yolov8m.pt')   # Medium is heavy. If it lags on board, switch to 'yolov8n.pt'
formal = YOLO('formal.pt')
wedding = YOLO('wedding.pt')
mosque = YOLO('mosque.pt')

print("🚀 Exporting models to ONNX for RDK X5...")

# Export to ONNX (Generic Acceleration)
# imgsz=640 is standard. reduce to 480 if you need more speed.
human.export(format='onnx', imgsz=640)
formal.export(format='onnx', imgsz=640)
wedding.export(format='onnx', imgsz=640)
mosque.export(format='onnx', imgsz=640)

print("✅ Done! Transfer the .onnx files to the board.")