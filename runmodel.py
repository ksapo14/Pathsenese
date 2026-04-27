import cv2
from ultralytics import YOLO
from train import preprocess_gray
from connections import connect_to_esp32, send_command, ping_esp32
import time

# ── Configuration ─────────────────────────────────────────────────
CAMERA             = "/dev/video0"
MODEL_PATH         = "/home/eakbowman/runs/detect/train13/weights/best.pt"
CLASS_DOUBLE_PULSE = "crosswalk_go"
CLASS_CONTINUOUS   = "crosswalk_stop"
# ─────────────────────────────────────────────────────────────────

model = YOLO(MODEL_PATH)

def class_to_command(cls_name: str) -> str:
    if cls_name == CLASS_DOUBLE_PULSE:
        return "double_pulse"
    elif cls_name == CLASS_CONTINUOUS:
        return "continuous"
    return "off"

def main():
    # ── Wait for ESP32 ────────────────────────────────────────────
    connected = connect_to_esp32(retries=20, delay=3.0)
    if not connected:
        print("⚠️  Starting without ESP32 — haptics disabled.")

    # ── Camera init ───────────────────────────────────────────────
    cap = cv2.VideoCapture(CAMERA, cv2.CAP_V4L2)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera: {CAMERA}")

    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS, 30)

    print("🚀 Running inference... press Q to quit")
    print(f"   Classes: {model.names}")

    last_cmd     = None
    reconnect_at = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Frame read failed")
            break

        # ── Preprocess → grayscale for shape-only inference ───────
        processed  = frame
        results    = model(processed, conf=0.4, verbose=False)
        detections = results[0].boxes

        if detections is not None and len(detections) > 0:
            top_idx  = int(detections.conf.argmax())
            top_conf = float(detections.conf[top_idx])
            top_cls  = model.names[int(detections.cls[top_idx])]

            print(f"  [{top_cls}] conf={top_conf:.2f}")
            cmd = class_to_command(top_cls)

            if cmd != last_cmd:
                # Reconnect if ESP32 dropped, max once every 15s
                if not ping_esp32() and time.time() > reconnect_at:
                    print("⚠️  ESP32 unreachable — attempting reconnect...")
                    connect_to_esp32(retries=3, delay=2.0)
                    reconnect_at = time.time() + 15

                send_command(cmd, cls=top_cls, conf=top_conf)
                print(f"  → Pattern: {cmd}")
                last_cmd = cmd

        else:
            print("  No detections")
            if last_cmd != "off":
                send_command("off")
                last_cmd = "off"

        # Draw boxes on the original colour frame
        annotated = results[0].plot()
        cv2.imshow("Jetson YOLO", annotated)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    send_command("off")

if __name__ == "__main__":
    main()
