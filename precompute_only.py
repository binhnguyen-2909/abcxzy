"""Precompute SAM2 features for new data - separate from training."""
import argparse
import json
import time
from pathlib import Path
import torch
import cv2
import numpy as np
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor

ROOT = Path(__file__).resolve().parent
DATA_ROOT = ROOT / "data" / "Full_Images"
WORK = ROOT / "newdata_real"
CACHE = WORK / "cache_feats"
SAM_CFG = "configs/sam2.1_hiera_t512"
SAM_CKPT = "checkpoints/sam2.1_hiera_tiny.pt"
RES = 512
AC = torch.autocast("cuda", dtype=torch.bfloat16)
IMG_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}


def image_path(split, stem):
    for ext in IMG_EXTS:
        p = DATA_ROOT / split / f"{stem}{ext}"
        if p.is_file():
            return p
    return None


def gt_boxes_from_mask(mask_path, min_area=32):
    m = cv2.imread(str(mask_path), 0)
    if m is None:
        return np.zeros((0, 4), np.float32)
    m = (m > 127).astype(np.uint8)
    h, w = m.shape
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    boxes = []
    for i in range(1, n):
        if int(st[i, cv2.CC_STAT_AREA]) < min_area:
            continue
        x = st[i, cv2.CC_STAT_LEFT]
        y = st[i, cv2.CC_STAT_TOP]
        ww = st[i, cv2.CC_STAT_WIDTH]
        hh = st[i, cv2.CC_STAT_HEIGHT]
        boxes.append([(x + ww / 2) / w, (y + hh / 2) / h, ww / w, hh / h])
    return np.asarray(boxes, np.float32), (h, w)


def cache_path(stem, flip=False):
    return CACHE / f"{stem}{'__f' if flip else ''}.pt"


def precompute(predictor, stems, split_name, flips):
    CACHE.mkdir(parents=True, exist_ok=True)
    todo = [(s, fl) for s in stems for fl in flips if not cache_path(s, fl).is_file()]
    print(f"[cache] {split_name}: need={len(todo)} total={len(stems) * len(flips)}")
    t0 = time.time()

    # Get mask directory
    mask_dir = WORK / "masks"

    for i, (stem, flip) in enumerate(todo, 1):
        ip = image_path(split_name, stem)
        if ip is None:
            print(f"  [WARN] image not found: {stem}")
            continue

        bgr = cv2.imread(str(ip))
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        # Get boxes from GT mask
        mask_p = mask_dir / f"{stem}.png"
        boxes, hw = gt_boxes_from_mask(mask_p)

        if flip:
            rgb = rgb[:, ::-1].copy()
            if len(boxes) > 0:
                boxes = boxes.copy()
                boxes[:, 0] = 1.0 - boxes[:, 0]

        with torch.inference_mode(), AC:
            predictor.set_image(rgb)
            feat = predictor._features["image_embed"][0].half().cpu()

        torch.save({
            "feat": feat,
            "boxes": boxes,
            "hw": hw,
            "split": split_name,
        }, cache_path(stem, flip))

        if i % 20 == 0 or i == len(todo):
            elapsed = time.time() - t0
            rate = i / elapsed if elapsed > 0 else 0
            remaining = (len(todo) - i) / rate if rate > 0 else 0
            print(f"  cached {i}/{len(todo)} ({elapsed:.1f}s elapsed, ~{remaining:.1f}s remaining)", flush=True)

    print(f"[cache] DONE: {len(todo)} files in {(time.time()-t0):.1f}s")


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="+", default=["train", "val"])
    ap.add_argument("--flips", action="store_true")
    args = ap.parse_args()

    print("[precompute] load SAM2 encoder")
    sam = build_sam2(SAM_CFG, SAM_CKPT, device="cuda",
                     hydra_overrides_extra=[f"++model.image_size={RES}"])
    for p in sam.parameters():
        p.requires_grad_(False)
    sam.eval()
    predictor = SAM2ImagePredictor(sam)

    sp = json.load(open(WORK / "split.json"))

    for split in args.splits:
        stems = sp[split]
        flips = [False, True] if args.flips and split == "train" else [False]
        precompute(predictor, stems, split, flips)

    print("[precompute] ALL DONE")
    # Save marker
    Path(WORK / "cache_done.txt").write_text("done")


if __name__ == "__main__":
    main()
