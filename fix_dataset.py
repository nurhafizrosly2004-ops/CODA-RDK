import os
import shutil
import random

# --- Configuration ---
# This assumes the script is inside C:\Users\CUTe\Desktop\CODA
BASE_DIR = os.getcwd()
DATASET_DIR = os.path.join(BASE_DIR, 'dataset')

def organize_folder(subfolder_name, file_extensions):
    # Path to the folder (e.g., CODA/dataset2/images)
    folder_path = os.path.join(DATASET_DIR, subfolder_name)
    
    # 1. Check if the folder exists
    if not os.path.exists(folder_path):
        print(f"⚠️ Warning: {folder_path} does not exist. Skipping.")
        return

    # 2. Find all loose files (images or labels) that are NOT in folders yet
    files = [f for f in os.listdir(folder_path) if f.lower().endswith(file_extensions) and os.path.isfile(os.path.join(folder_path, f))]
    
    if not files:
        print(f"ℹ️ No loose files found in {subfolder_name}. (Maybe they are already organized?)")
        return

    print(f"Found {len(files)} files in {subfolder_name}. Organizing now...")

    # 3. Create 'train' and 'val' subfolders
    train_dir = os.path.join(folder_path, 'train')
    val_dir = os.path.join(folder_path, 'val')
    os.makedirs(train_dir, exist_ok=True)
    os.makedirs(val_dir, exist_ok=True)

    # 4. Shuffle and Split (80% train, 20% val)
    random.shuffle(files)
    split_index = int(len(files) * 0.8)
    train_files = files[:split_index]
    val_files = files[split_index:]

    # 5. Move the files
    for f in train_files:
        shutil.move(os.path.join(folder_path, f), os.path.join(train_dir, f))
        
    for f in val_files:
        shutil.move(os.path.join(folder_path, f), os.path.join(val_dir, f))

    print(f"✅ Success! Moved {len(train_files)} to 'train' and {len(val_files)} to 'val' in {subfolder_name}.")

# --- Run the Organization ---
print("--- STARTING DATASET FIX ---")

# 1. Organize Images (jpg, jpeg, png, bmp)
organize_folder('images', ('.jpg', '.jpeg', '.png', '.bmp'))

# 2. Organize Labels (txt)
organize_folder('labels', ('.txt'))

print("--- FIX COMPLETE ---")