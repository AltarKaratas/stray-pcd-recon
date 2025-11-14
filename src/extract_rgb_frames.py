import os
import cv2

ROOT = "/home_domuser/s36bkara/Desktop/stray-measurement/41b2ebe822/41b2ebe822/"
RGB_MP4 = os.path.join(ROOT, "rgb.mp4")
RGB_FRAMES_DIR = os.path.join(ROOT, "rgb_frames")

os.makedirs(RGB_FRAMES_DIR, exist_ok=True)

cap = cv2.VideoCapture(RGB_MP4)
if not cap.isOpened():
    raise RuntimeError(f"Cannot open {RGB_MP4}")

frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
print(f"[INFO] Extracting {frame_count} frames from {RGB_MP4} -> {RGB_FRAMES_DIR}")

idx = 0
while True:
    ret, frame = cap.read()
    if not ret:
        break
    # 6 haneli sıfır padding ile kaydediyoruz (000000.png, 000001.png, ...)
    out_name = f"{idx:06d}.png"
    out_path = os.path.join(RGB_FRAMES_DIR, out_name)
    cv2.imwrite(out_path, frame)
    if idx % 100 == 0:
        print(f"[INFO] Saved frame {idx}/{frame_count} -> {out_name}")
    idx += 1

cap.release()
print("[INFO] Done.")
