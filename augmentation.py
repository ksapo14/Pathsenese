import cv2
import numpy as np
from pathlib import Path
import shutil

IMAGES_DIR = "/home/eakbowman/datasets/d/images/train"
LABELS_DIR = "/home/eakbowman/datasets/d/labels/train"

def rotate_image(image, angle):
    h, w  = image.shape[:2]
    cx, cy = w // 2, h // 2
    M     = cv2.getRotationMatrix2D((cx, cy), angle, 1.0)
    return cv2.warpAffine(image, M, (w, h),
                          borderMode=cv2.BORDER_REFLECT)

def rotate_yolo_box(cx, cy, bw, bh, angle_deg, img_w, img_h):
    """Rotate a YOLO bounding box centre point around the image centre."""
    angle_rad = np.deg2rad(-angle_deg)
    # Denormalise
    px = (cx - 0.5) * img_w
    py = (cy - 0.5) * img_h
    # Rotate
    cos_a, sin_a = np.cos(angle_rad), np.sin(angle_rad)
    rx = cos_a * px - sin_a * py
    ry = sin_a * px + cos_a * py
    # Renormalise
    new_cx = rx / img_w + 0.5
    new_cy = ry / img_h + 0.5
    # Keep w/h the same (axis-aligned box approximation)
    return new_cx, new_cy, bw, bh

# Angles to generate — focus on upright and near-upright
AUGMENT_ANGLES = [0, 5, -5, 10, -10, 15, -15]

images = list(Path(IMAGES_DIR).glob("*.jpg"))
generated = 0

for img_path in images:
    lbl_path = Path(LABELS_DIR) / img_path.with_suffix(".txt").name
    if not lbl_path.exists():
        continue

    img = cv2.imread(str(img_path))
    h, w = img.shape[:2]

    with open(lbl_path) as f:
        lines = f.readlines()

    for angle in AUGMENT_ANGLES:
        rotated = rotate_image(img, angle)
        new_lines = []

        for line in lines:
            parts = line.strip().split()
            cls_id = parts[0]
            cx, cy, bw, bh = map(float, parts[1:])
            ncx, ncy, nbw, nbh = rotate_yolo_box(cx, cy, bw, bh, angle, w, h)

            # Clamp to valid range
            ncx  = max(0.0, min(1.0, ncx))
            ncy  = max(0.0, min(1.0, ncy))
            nbw  = max(0.01, min(1.0, nbw))
            nbh  = max(0.01, min(1.0, nbh))
            new_lines.append(f"{cls_id} {ncx:.6f} {ncy:.6f} {nbw:.6f} {nbh:.6f}\n")

        # Save augmented image + label
        suffix   = f"_rot{angle:+d}"
        new_name = img_path.stem + suffix + ".jpg"
        new_lbl  = img_path.stem + suffix + ".txt"

        cv2.imwrite(str(Path(IMAGES_DIR) / new_name), rotated)
        with open(Path(LABELS_DIR) / new_lbl, "w") as f:
            f.writelines(new_lines)

        generated += 1

print(f"✅ Generated {generated} augmented images.")
