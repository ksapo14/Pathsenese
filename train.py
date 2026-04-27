import os
import subprocess
import sys
from pathlib import Path
import cv2
import numpy as np
import torch
from ultralytics import YOLO

# ── Configuration ─────────────────────────────────────────────────
MODEL       = "yolov8n.pt"
DATA_YAML   = "/home/eakbowman/datasets/d/data.yaml"
PROJECT_DIR = "/home/eakbowman/runs/detect"
RUN_NAME    = "train1"
EPOCHS      = 100
IMG_SIZE    = 640
BATCH       = 16
WORKERS     = 4
DEVICE      = 0
# ─────────────────────────────────────────────────────────────────


# ── Grayscale dataset wrapper ─────────────────────────────────────

from ultralytics.data import YOLODataset

class GrayscaleYOLODataset(YOLODataset):
    def __getitem__(self, index):
        item = super().__getitem__(index)
        img  = item["img"]
        gray = img.mean(dim=0, keepdim=True)
        item["img"] = gray.expand(3, -1, -1)
        return item


def patch_dataset_to_grayscale(trainer):
    trainer.data["train_dataset_class"] = GrayscaleYOLODataset
    print("✅ Grayscale patch applied.")
# ─────────────────────────────────────────────────────────────────


# ── Memory management callbacks ───────────────────────────────────

def clear_cuda_cache(trainer):
    """Flush GPU memory every epoch to prevent gradual OOM."""
    torch.cuda.empty_cache()
    allocated = torch.cuda.memory_allocated(0)  / 1024**3
    reserved  = torch.cuda.memory_reserved(0)   / 1024**3
    print(f"   🧹 CUDA cache cleared — alloc: {allocated:.2f}GB  reserved: {reserved:.2f}GB")


def print_memory_stats(trainer):
    """Print RAM + GPU memory at the start of each epoch."""
    try:
        with open("/proc/meminfo") as f:
            lines = f.readlines()
        mem_total = int(lines[0].split()[1]) / 1024**2
        mem_free  = int(lines[2].split()[1]) / 1024**2
        mem_used  = mem_total - mem_free
        print(f"   💾 RAM  : {mem_used:.1f}GB used / {mem_total:.1f}GB total")
    except Exception:
        pass

    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated(0) / 1024**3
        reserved  = torch.cuda.memory_reserved(0)  / 1024**3
        print(f"   🎮 VRAM : {allocated:.2f}GB alloc / {reserved:.2f}GB reserved")
# ─────────────────────────────────────────────────────────────────


# ── Jetson environment checks ─────────────────────────────────────

def check_jetson():
    is_jetson = Path("/etc/nv_tegra_release").exists()
    if not is_jetson:
        print("⚠️  Not a Jetson device — continuing anyway.")
        return False

    print("✅ Jetson detected.")
    try:
        with open("/etc/nv_tegra_release") as f:
            print(f"   {f.readline().strip()}")
    except Exception:
        pass

    try:
        import jtop
        print("   jtop available — run 'jtop' in a second terminal to monitor.")
    except ImportError:
        print("   💡 Tip: install jtop → sudo pip install jetson-stats")

    return True


def check_cuda():
    print(f"\n🔧 PyTorch : {torch.__version__}")
    print(f"   CUDA    : {torch.version.cuda}")
    print(f"   cuDNN   : {torch.backends.cudnn.version()}")

    if not torch.cuda.is_available():
        print("❌ CUDA not available!")
        sys.exit(1)

    gpu       = torch.cuda.get_device_properties(0)
    total_mem = gpu.total_memory / 1024**3
    print(f"   GPU     : {gpu.name}  ({total_mem:.1f} GB)")
    print(f"   Compute : sm_{gpu.major}{gpu.minor}")
    return total_mem


def set_jetson_power_mode(mode: int = 0):
    try:
        result = subprocess.run(
            ["sudo", "nvpmodel", "-m", str(mode)],
            capture_output=True, text=True
        )
        if result.returncode == 0:
            print(f"✅ Power mode set to MAXN (mode {mode})")
        else:
            print(f"⚠️  nvpmodel failed: {result.stderr.strip()}")
    except FileNotFoundError:
        print("⚠️  nvpmodel not found — skipping.")


def set_max_clocks():
    try:
        result = subprocess.run(
            ["sudo", "jetson_clocks"],
            capture_output=True, text=True
        )
        if result.returncode == 0:
            print("✅ Clocks maximised via jetson_clocks")
        else:
            print(f"⚠️  jetson_clocks failed: {result.stderr.strip()}")
    except FileNotFoundError:
        print("⚠️  jetson_clocks not found — skipping.")


def configure_swap(size_gb: int = 8):
    swapfile = Path("/swapfile")
    if swapfile.exists():
        print(f"✅ Swap already exists at {swapfile}")
        return

    size_mb = size_gb * 1024
    print(f"⚙️  Creating {size_gb}GB swap file...")
    cmds = [
        ["sudo", "fallocate", "-l", f"{size_mb}M", "/swapfile"],
        ["sudo", "chmod", "600", "/swapfile"],
        ["sudo", "mkswap", "/swapfile"],
        ["sudo", "swapon", "/swapfile"],
    ]
    for cmd in cmds:
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            print(f"⚠️  Swap step failed: {' '.join(cmd)}\n   {result.stderr.strip()}")
            return
    print(f"✅ {size_gb}GB swap enabled.")


def tune_pytorch_for_jetson():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32       = True
    torch.backends.cudnn.benchmark        = True
    print("✅ PyTorch tuned (TF32 + cudnn.benchmark)")


def pick_batch_size(total_mem_gb: float) -> int:
    if total_mem_gb >= 15:   return 8    # Halved from before — safer on Jetson
    elif total_mem_gb >= 7:  return 4
    elif total_mem_gb >= 3:  return 2
    else:                    return 1
# ─────────────────────────────────────────────────────────────────


# ── Training ──────────────────────────────────────────────────────

def train(batch: int):
    model = YOLO(MODEL)

    model.add_callback("on_train_start",      patch_dataset_to_grayscale)
    model.add_callback("on_train_epoch_start", print_memory_stats)
    model.add_callback("on_train_epoch_end",   clear_cuda_cache)

    print(f"\n🚀 Starting training — {EPOCHS} epochs, batch {batch}, img {IMG_SIZE}")
    print(f"   Output → {PROJECT_DIR}/{RUN_NAME}/\n")

    results = model.train(
        data        = DATA_YAML,
        epochs      = EPOCHS,
        imgsz       = IMG_SIZE,
        batch       = batch,
        workers     = 2,        # ← reduced: each worker holds images in RAM
        device      = DEVICE,
        project     = PROJECT_DIR,
        name        = RUN_NAME,
        amp         = True,
        patience    = 20,
        save        = True,
        save_period = 10,

        # ── KEY FIX: cache=False ──────────────────────────────────
        # cache=True loads the entire dataset into RAM/VRAM upfront
        # On Jetson (shared memory) this is what caused your OOM
        cache       = False,

        # ── Shape-biased augmentation ─────────────────────────────
        hsv_h       = 0.5,
        hsv_s       = 1.0,
        hsv_v       = 0.5,
        degrees     = 15,
        translate   = 0.2,
        scale       = 0.6,
        shear       = 5.0,
        perspective = 0.0005,
        fliplr      = 0.5,
        flipud      = 0.1,

        # Fixing go-bias
        cls = 1.5,
        box = 7.5,

        # ── Reduced composition augmentation ─────────────────────
        # mosaic and mixup hold multiple images in memory at once
        # dial back if you keep hitting OOM
        mosaic      = 0.8,      # ← reduced from 1.0
        mixup       = 0.2,      # ← reduced from 0.2
        copy_paste  = 0.0,      # ← disabled, memory hungry
    )

    weights_dir = Path(PROJECT_DIR) / RUN_NAME / "weights"
    print("\n✅ Training complete.")
    print(f"   best.pt → {weights_dir}/best.pt")
    print(f"   last.pt → {weights_dir}/last.pt")
    return weights_dir
# ─────────────────────────────────────────────────────────────────


# ── Post-training: validate + TensorRT export ─────────────────────

def validate(weights_path: Path):
    print("\n📊 Running validation...")
    model   = YOLO(str(weights_path))
    metrics = model.val(data=DATA_YAML, device=DEVICE, imgsz=IMG_SIZE)
    print(f"   mAP50      : {metrics.box.map50:.4f}")
    print(f"   mAP50-95   : {metrics.box.map:.4f}")
    print(f"   Precision  : {metrics.box.mp:.4f}")
    print(f"   Recall     : {metrics.box.mr:.4f}")


def export_tensorrt(weights_path: Path):
    print("\n⚙️  Exporting to TensorRT...")
    model = YOLO(str(weights_path))
    model.export(
        format    = "engine",
        device    = DEVICE,
        half      = True,
        imgsz     = IMG_SIZE,
        workspace = 4,
    )
    engine_path = str(weights_path).replace(".pt", ".engine")
    print(f"✅ TensorRT engine → {engine_path}")
# ─────────────────────────────────────────────────────────────────


# ── Inference helper ──────────────────────────────────────────────

def preprocess_gray(frame: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
# ─────────────────────────────────────────────────────────────────


if __name__ == "__main__":
    print("=" * 52)
    print("  YOLO Training — Jetson + Grayscale Shape Model")
    print("=" * 52)

    is_jetson  = check_jetson()
    total_mem  = check_cuda()
    batch_size = pick_batch_size(total_mem)

    safe_batch = min(BATCH, batch_size)
    if safe_batch != BATCH:
        print(f"⚠️  Batch reduced {BATCH}→{safe_batch} for {total_mem:.1f}GB GPU")

    if is_jetson:
        set_jetson_power_mode(0)
        set_max_clocks()
        configure_swap(8)
        tune_pytorch_for_jetson()

    weights_dir = train(safe_batch)

    validate(weights_dir / "best.pt")

    export_tensorrt(weights_dir / "best.pt")
