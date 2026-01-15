import os
import shutil
import random

# --- CONFIGURATION ---
BASE_DIR = os.getcwd()
DATASET_DIR = os.path.join(BASE_DIR, 'dataset')

def create_val_split():
    # Paths
    train_images_dir = os.path.join(DATASET_DIR, 'images', 'train')
    val_images_dir = os.path.join(DATASET_DIR, 'images', 'val')
    train_labels_dir = os.path.join(DATASET_DIR, 'labels', 'train')
    val_labels_dir = os.path.join(DATASET_DIR, 'labels', 'val')

    # Check if train folder exists
    if not os.path.exists(train_images_dir):
        print(f"❌ Error: Could not find training images at {train_images_dir}")
        return

    # Create val folders
    os.makedirs(val_images_dir, exist_ok=True)
    os.makedirs(val_labels_dir, exist_ok=True)

    # Get list of images
    images = [f for f in os.listdir(train_images_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
    total_images = len(images)
    
    if total_images == 0:
        print("❌ Error: No images found in the train folder!")
        return

    # Calculate how many to move (20%)
    val_count = int(total_images * 0.2)
    print(f"📊 Found {total_images} images. Moving {val_count} to validation...")

    # Shuffle and pick random files
    random.shuffle(images)
    files_to_move = images[:val_count]

    for img_file in files_to_move:
        # Move Image
        src_img = os.path.join(train_images_dir, img_file)
        dst_img = os.path.join(val_images_dir, img_file)
        shutil.move(src_img, dst_img)

        # Move Matching Label
        label_file = os.path.splitext(img_file)[0] + ".txt"
        src_lbl = os.path.join(train_labels_dir, label_file)
        dst_lbl = os.path.join(val_labels_dir, label_file)
        
        if os.path.exists(src_lbl):
            shutil.move(src_lbl, dst_lbl)
        else:
            print(f"⚠️ Warning: Label missing for {img_file}")

    print("✅ Success! Validation split created.")

if __name__ == "__main__":
    create_val_split()