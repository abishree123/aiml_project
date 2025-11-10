import os
from PIL import Image

dataset_path = r"C:\Users\Nathi\Downloads\archive (3)\train"

removed = 0

# Check every subfolder inside train (even if only 'closed')
for folder in os.listdir(dataset_path):
    folder_path = os.path.join(dataset_path, folder)

    if not os.path.isdir(folder_path):
        continue
    
    print(f"📁 Checking folder: {folder_path}")

    for filename in os.listdir(folder_path):
        file_path = os.path.join(folder_path, filename)
        try:
            img = Image.open(file_path)
            img.verify()
        except:
            print(f"⚠️ Deleted corrupted file: {file_path}")
            os.remove(file_path)
            removed += 1

print(f"\n✅ Finished cleaning. Removed {removed} corrupted images.")
