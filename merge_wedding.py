import os
import shutil

# --- CONFIGURATION ---
# Map folder names to the ID you want in the final system
DATASET_MAP = {
    "Baju_Melayu": {"id": 0, "path": "Wedding_Raw/Baju_Melayu"},
    "Sampin":      {"id": 1, "path": "Wedding_Raw/Sampin"},
    "Songkok":     {"id": 2, "path": "Wedding_Raw/Songkok"},
    "Kebaya":      {"id": 3, "path": "Wedding_Raw/Kebaya"},
    "Sandal":      {"id": 4, "path": "Wedding_Raw/Sandal"}
}

OUTPUT_DIR = "dataset"

def process_dataset_recursive(name, config):
    print(f"\n🔍 Scanning {name} (Target ID: {config['id']})...")
    
    base_path = config['path']
    new_id = config['id']
    
    files_processed = 0

    # We walk through EVERY folder to find 'labels'
    for root, dirs, files in os.walk(base_path):
        if "labels" in dirs:
            # We found a labels folder!
            lbl_dir = os.path.join(root, "labels")
            
            # The images folder should be right next to it
            img_dir = os.path.join(root, "images")
            
            if not os.path.exists(img_dir):
                print(f"   ⚠️ Found labels at {lbl_dir} but NO images folder nearby. Skipping.")
                continue

            # Process all text files in this specific labels folder
            for filename in os.listdir(lbl_dir):
                if not filename.endswith('.txt') or filename == "classes.txt":
                    continue

                # 1. READ and SHIFT Label
                src_txt = os.path.join(lbl_dir, filename)
                with open(src_txt, 'r') as f:
                    lines = f.readlines()
                
                new_lines = []
                for line in lines:
                    parts = line.strip().split()
                    if len(parts) > 0:
                        parts[0] = str(new_id) # Force New ID
                        new_lines.append(" ".join(parts) + "\n")
                
                # 2. SAVE Label (Unique Name)
                # We add the category name to the file to prevent duplicates
                new_filename = f"{name}_{filename}"
                dst_txt = os.path.join(OUTPUT_DIR, "labels/train", new_filename)
                
                with open(dst_txt, 'w') as f:
                    f.writelines(new_lines)

                # 3. COPY Image
                # Try extensions jpg, png, jpeg
                image_found = False
                for ext in ['.jpg', '.png', '.jpeg', '.JPG']:
                    img_name = filename.replace('.txt', ext)
                    src_img = os.path.join(img_dir, img_name)
                    if os.path.exists(src_img):
                        dst_img = os.path.join(OUTPUT_DIR, "images/train", f"{name}_{img_name}")
                        shutil.copy(src_img, dst_img)
                        image_found = True
                        break
                
                if image_found:
                    files_processed += 1

    print(f"✅ Merged {files_processed} items from {name}")

# --- MAIN ---
print("--- STARTING SMART MERGE ---")
if os.path.exists(OUTPUT_DIR):
    shutil.rmtree(OUTPUT_DIR)

# Create output structure
os.makedirs(f"{OUTPUT_DIR}/images/train", exist_ok=True)
os.makedirs(f"{OUTPUT_DIR}/labels/train", exist_ok=True)

for name, config in DATASET_MAP.items():
    if os.path.exists(config['path']):
        process_dataset_recursive(name, config)
    else:
        print(f"❌ ERROR: Folder not found: {config['path']}")

print("\n--- MERGE COMPLETE ---")
print("Now run 'fix_dataset.py' to shuffle and create the validation split!")