from ultralytics import YOLO
import sys
import os

if __name__ == '__main__':
    # Required for Windows multiprocessing
    from multiprocessing import freeze_support
    freeze_support()
    
    # Optional: Set number of workers to prevent resource contention
    os.environ["OMP_NUM_THREADS"] = "1"
    
    # 1. Load the pre-trained model to start from
    model = YOLO('yolov8n.pt') 

    # 2. Train the model using your data
    print("Starting training... this might take a while!")

    results = model.train(
        data='data.yaml',         # Tells YOLO where your images are
        epochs=150,                # How many times to study the images
        device=0,                  # Use GPU
        batch=32,                   # How many images to process at once
        imgsz=640,                 # Size of the images
        workers=2,                 # Reduce workers to prevent multiprocessing issues
        name='wedding_run' # Name of the output folder
    )

    print("Training finished!")
    print(f"Your new AI model is saved at: {results.save_dir}/weights/best_32.pt")