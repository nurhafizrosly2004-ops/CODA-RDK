import os

# --- CONFIGURATION ---
# This points to your dataset2 folder
BASE_DIR = os.getcwd()
LABELS_DIR = os.path.join(BASE_DIR, 'dataset2', 'labels')

# We want to change Class 0 (old) to Class 1 (new)
OLD_CLASS_ID = 0
NEW_CLASS_ID = 1

def process_folder(subfolder):
    target_path = os.path.join(LABELS_DIR, subfolder)
    print(f"📂 Scanning folder: {target_path}")

    if not os.path.exists(target_path):
        print(f"⚠️ Warning: {target_path} does not exist. Did you run the organizer script first?")
        return

    count = 0
    files = [f for f in os.listdir(target_path) if f.endswith(".txt")]

    for filename in files:
        filepath = os.path.join(target_path, filename)
        
        with open(filepath, 'r') as file:
            lines = file.readlines()
        
        new_lines = []
        file_changed = False
        
        for line in lines:
            parts = line.strip().split()
            if len(parts) > 0:
                # Check if the first number matches the old class ID
                if int(parts[0]) == OLD_CLASS_ID:
                    # Replace 0 with 1
                    parts[0] = str(NEW_CLASS_ID)
                    # Reconstruct the line
                    new_line = " ".join(parts) + "\n"
                    new_lines.append(new_line)
                    file_changed = True
                else:
                    new_lines.append(line)
        
        # Overwrite the file only if we changed something
        if file_changed:
            with open(filepath, 'w') as file:
                file.writelines(new_lines)
            count += 1

    print(f"✅ Updated {count} files in '{subfolder}' to Class {NEW_CLASS_ID}.")

# --- MAIN ---
print("--- STARTING LABEL SHIFT ---")

# Process both train and val folders
process_folder('train')
process_folder('val')

print("--- LABEL SHIFT COMPLETE ---")