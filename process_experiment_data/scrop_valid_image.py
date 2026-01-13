import cv2
import os

path = "/home/users/zhangqn8/storage/Partially reduced oxides 20 minutes Arbeitsbereich 3 Elementverteilungsdaten 5/EBSD/Phasenfarbe 4.tif"
img = cv2.imread(path)  # BGR order
if img is None:
    raise FileNotFoundError(f"Could not read image: {path}")

h, w = img.shape[:2]
print(f"Original size: {h}x{w}")

# Desired ranges (inclusive), origin at top-left
x0, x1 = 0, 494
y0, y1 = 115, 380

# Safety: clamp to image bounds
x0 = max(0, min(x0, w-1))
x1 = max(0, min(x1, w-1))
y0 = max(0, min(y0, h-1))
y1 = max(0, min(y1, h-1))
if x1 < x0 or y1 < y0:
    raise ValueError("Invalid crop ranges after clamping.")

# Crop: note end index is exclusive → add +1
cropped = img[y0:y1+1, x0:x1+1]

print(f"Cropped size: {cropped.shape[0]}x{cropped.shape[1]}")  # Expect 266x495

out_path = "phase_map_c.png"
cv2.imwrite(out_path, cropped)
print(f"Saved: {os.path.abspath(out_path)}")
