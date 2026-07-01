"""Train/evaluate RCC gross-pathology segmentation on the real LabelMe dataset.

This script intentionally avoids the old hard-coded simulated-data paths.  It
uses data/Full_Images/{train,val,test}, converts LabelMe polygons to masks,
trains a dense SAM-feature detector, then evaluates the main inference variants
on the held-out test split.
"""
import argparse
import csv
import json
import os
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

from component_strict import clip_mask_to_component, decode_detections_components
from detector import DenseDetector, assign_targets, dense_losses, propose_boxes
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor
from specimen_clean import clean_specimen
from specimen_strict import decode_detections_specimen, specimen_post_mask


DATA_ROOT = ROOT / "data" / "Full_Images"
WORK = ROOT / "newdata_real"
MASK_DIR = WORK / "masks"
CACHE = WORK / "cache_feats"
RESULTS = ROOT / "results" / "newdata_real_20260701"
SAM_CFG = "configs/sam2.1_hiera_t512"
SAM_CKPT = "checkpoints/sam2.1_hiera_tiny.pt"
RES = 1024
AC = torch.autocast("cuda", dtype=torch.bfloat16)
IMG_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}


def image_path(split, stem):
    for ext in IMG_EXTS:
        p = DATA_ROOT / split / f"{stem}{ext}"
        if p.is_file():
            return p
    return None


def all_items():
    out = []
    for split in ("train", "val", "test"):
        for p in sorted((DATA_ROOT / split).iterdir()):
            if p.suffix.lower() in IMG_EXTS:
                out.append((split, p.stem, p))
    return out


def labelme_to_mask(json_path):
    data = json.load(open(json_path))
    h = int(data["imageHeight"])
    w = int(data["imageWidth"])
    mask = np.zeros((h, w), np.uint8)
    for sh in data.get("shapes", []):
        label = str(sh.get("label", "")).lower()
        if label != "abnormal":
            continue
        pts = np.asarray(sh.get("points", []), np.float32)
        if len(pts) < 3:
            continue
        pts[:, 0] = np.clip(pts[:, 0], 0, w - 1)
        pts[:, 1] = np.clip(pts[:, 1], 0, h - 1)
        cv2.fillPoly(mask, [np.round(pts).astype(np.int32)], 255)
    return mask


def prepare():
    MASK_DIR.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    rows = []
    for split, stem, img_path in all_items():
        js = img_path.with_suffix(".json")
        if not js.is_file():
            raise FileNotFoundError(js)
        mask = labelme_to_mask(js)
        out = MASK_DIR / f"{stem}.png"
        cv2.imwrite(str(out), mask, [cv2.IMWRITE_PNG_COMPRESSION, 4])
        rows.append({
            "split": split,
            "stem": stem,
            "image": str(img_path),
            "json": str(js),
            "mask": str(out),
            "mask_area_px": int((mask > 0).sum()),
        })
    split = {
        "train": [r["stem"] for r in rows if r["split"] == "train"],
        "val": [r["stem"] for r in rows if r["split"] == "val"],
        "test": [r["stem"] for r in rows if r["split"] == "test"],
    }
    json.dump(split, open(WORK / "split.json", "w"), indent=1)
    with open(WORK / "manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"[prepare] masks={len(rows)} -> {MASK_DIR}")
    print(f"[prepare] split train={len(split['train'])} val={len(split['val'])} test={len(split['test'])}")


def split_of(stem):
    sp = json.load(open(WORK / "split.json"))
    for k, vals in sp.items():
        if stem in set(vals):
            return k
    raise KeyError(stem)


def gt_mask(stem):
    p = MASK_DIR / f"{stem}.png"
    m = cv2.imread(str(p), 0)
    if m is None:
        raise FileNotFoundError(p)
    return m > 127


def gt_boxes(stem, min_area=32):
    m = gt_mask(stem).astype(np.uint8)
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
    for i, (stem, flip) in enumerate(todo, 1):
        ip = image_path(split_name, stem)
        bgr = cv2.imread(str(ip))
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        boxes, hw = gt_boxes(stem)
        if flip:
            rgb = rgb[:, ::-1].copy()
            boxes = boxes.copy()
            boxes[:, 0] = 1.0 - boxes[:, 0]
        with torch.inference_mode(), AC:
            predictor.set_image(rgb)
        torch.save({
            "feat": predictor._features["image_embed"][0].half().cpu(),
            "boxes": boxes,
            "hw": hw,
            "split": split_name,
        }, cache_path(stem, flip))
        if i % 50 == 0 or i == len(todo):
            print(f"  cached {i}/{len(todo)} ({(time.time() - t0) / max(1, i):.2f}s/img)", flush=True)


def train(args):
    if not (WORK / "split.json").is_file():
        prepare()
    sp = json.load(open(WORK / "split.json"))
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    print("[train] load frozen SAM2 encoder")
    sam = build_sam2(SAM_CFG, SAM_CKPT, device="cuda", hydra_overrides_extra=[f"++model.image_size={RES}"])
    for p in sam.parameters():
        p.requires_grad_(False)
    sam.eval()
    predictor = SAM2ImagePredictor(sam)
    precompute(predictor, sp["train"], "train", [False, True])
    precompute(predictor, sp["val"], "val", [False])

    samples = [(s, fl) for s in sp["train"] for fl in (False, True)]
    det = DenseDetector(grid=args.grid).to("cuda")
    opt = torch.optim.AdamW(det.parameters(), lr=args.lr, weight_decay=args.wd)
    RESULTS.mkdir(parents=True, exist_ok=True)
    log_path = RESULTS / "train_detector_log.csv"
    ckpt_out = Path(args.ckpt_out)
    ckpt_out.parent.mkdir(parents=True, exist_ok=True)
    best = -1.0
    with open(log_path, "w", newline="") as f:
        lw = csv.writer(f)
        lw.writerow(["epoch", "loss", "cls", "l1", "giou", "val_box_recall50", "val_box_iou_mean"])
        for ep in range(1, args.epochs + 1):
            random.shuffle(samples)
            det.train()
            agg = {"loss": 0.0, "cls": 0.0, "l1": 0.0, "giou": 0.0}
            nb = 0
            for i in range(0, len(samples), args.batch):
                batch = samples[i:i + args.batch]
                feats = []
                cks = []
                for stem, fl in batch:
                    ck = torch.load(cache_path(stem, fl), weights_only=False)
                    if len(ck["boxes"]) == 0:
                        continue
                    feats.append(ck["feat"].float())
                    cks.append(ck)
                if not cks:
                    continue
                feat = torch.stack(feats).to("cuda")
                with AC:
                    obj, boxes = det(feat)
                obj = obj.float()
                boxes = boxes.float()
                loss = 0.0
                parts = {"cls": 0.0, "l1": 0.0, "giou": 0.0}
                for bi, ck in enumerate(cks):
                    gtb = torch.as_tensor(ck["boxes"], device="cuda")
                    pos, tgt_box, _ = assign_targets(det.centers, gtb, min_pos_per_gt=args.min_pos)
                    dl = dense_losses(obj[bi], boxes[bi], pos, tgt_box)
                    one = dl["cls"] + 5.0 * dl["l1"] + 2.0 * dl["giou"]
                    loss = loss + one
                    for k in parts:
                        parts[k] += float(dl[k])
                loss = loss / len(cks)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(det.parameters(), 1.0)
                opt.step()
                agg["loss"] += float(loss)
                for k in parts:
                    agg[k] += parts[k] / len(cks)
                nb += 1
            for k in agg:
                agg[k] /= max(1, nb)
            vr, vi = val_boxes(det, sp["val"], args.thr)
            if vr > best:
                best = vr
                torch.save({
                    "det": det.state_dict(),
                    "grid": args.grid,
                    "epoch": ep,
                    "val_box_recall50": vr,
                    "val_box_iou_mean": vi,
                    "obj_thr": args.thr,
                    "data": "newdata_real_20260701",
                }, ckpt_out)
            lw.writerow([ep, round(agg["loss"], 5), round(agg["cls"], 5), round(agg["l1"], 5),
                         round(agg["giou"], 5), round(vr, 5), round(vi, 5)])
            f.flush()
            print(f"[ep {ep}] loss={agg['loss']:.3f} cls={agg['cls']:.3f} l1={agg['l1']:.3f} "
                  f"giou={agg['giou']:.3f} val_recall50={vr:.3f} val_iou={vi:.3f}"
                  f"{' *best' if vr == best else ''}", flush=True)
    print(f"[train] best val box recall50={best:.4f} -> {ckpt_out}")


@torch.no_grad()
def val_boxes(det, stems, thr):
    det.eval()
    recalls = []
    best_ious = []
    for stem in stems:
        ck = torch.load(cache_path(stem, False), weights_only=False)
        feat = ck["feat"].float().to("cuda")[None]
        gt = torch.as_tensor(ck["boxes"], device="cuda")
        if len(gt) == 0:
            continue
        obj, boxes = det(feat)
        from detector import decode_detections, cxcywh_to_xyxy, pairwise_iou
        pb, _ = decode_detections(obj[0].float(), boxes[0].float(), thr=thr, max_box=20)
        iou = pairwise_iou(cxcywh_to_xyxy(gt), cxcywh_to_xyxy(pb))
        bi = iou.max(1).values if iou.numel() else torch.zeros(len(gt), device="cuda")
        recalls.append(float((bi >= 0.5).float().mean().cpu()))
        best_ious.extend([float(v) for v in bi.cpu()])
    return float(np.mean(recalls)), float(np.mean(best_ious))


def dice_iou(pred, gt):
    pred = pred.astype(bool)
    gt = gt.astype(bool)
    inter = int((pred & gt).sum())
    ps = int(pred.sum())
    gs = int(gt.sum())
    dice = 1.0 if ps + gs == 0 else 2.0 * inter / (ps + gs)
    iou = 1.0 if ps + gs - inter == 0 else inter / (ps + gs - inter)
    pix = float((pred == gt).mean())
    return dice, iou, pix


def boxes_norm_to_px(boxes, h, w):
    out = []
    for cx, cy, bw, bh in boxes:
        out.append([(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h])
    return np.asarray(out, np.float32)


@torch.no_grad()
def sam_union(predictor, boxes_px, shape, clip_components=None):
    union = np.zeros(shape, bool)
    for i, b in enumerate(boxes_px):
        mk, sc, _ = predictor.predict(box=np.asarray(b, np.float32), multimask_output=True)
        one = mk[int(np.argmax(sc))].astype(bool)
        if clip_components is not None:
            one = clip_mask_to_component(one, clip_components[i])
        union |= one
    return union


def eval_methods(args):
    if not (WORK / "split.json").is_file():
        prepare()
    sp = json.load(open(WORK / "split.json"))
    stems = sp[args.split]
    RESULTS.mkdir(parents=True, exist_ok=True)
    ck = torch.load(args.ckpt, weights_only=False)
    det = DenseDetector(grid=ck.get("grid", 64)).to("cuda")
    det.load_state_dict(ck["det"])
    det.eval()
    print(f"[eval] ckpt={args.ckpt} epoch={ck.get('epoch')} split={args.split} n={len(stems)}")
    sam = build_sam2(SAM_CFG, SAM_CKPT, device="cuda", hydra_overrides_extra=[f"++model.image_size={RES}"])
    predictor = SAM2ImagePredictor(sam)
    methods = ["detector_sam", "specimen_strict", "component_comp4", "component_comp2", "gt_box_sam"]
    rows = []
    for idx, stem in enumerate(stems, 1):
        ip = image_path(args.split, stem)
        bgr = cv2.imread(str(ip))
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        gt = gt_mask(stem)
        spec, _, _ = clean_specimen(bgr)
        with torch.inference_mode(), AC:
            predictor.set_image(rgb)
            feat = predictor._features["image_embed"].float()
            obj, box_pred = det(feat)

        method_boxes = {}
        method_clips = {}
        method_boxes["detector_sam"] = propose_boxes(obj[0].float(), box_pred[0].float(), h, w, spec=spec, thr=args.thr)
        method_boxes["specimen_strict"] = decode_detections_specimen(
            obj[0].float(), box_pred[0].float(), h, w, spec, thr=args.thr,
            fallback_thr=0.35, min_box_spec_frac=0.50)
        b4, c4, comps4 = decode_detections_components(
            obj[0].float(), box_pred[0].float(), h, w, spec, thr=args.thr,
            fallback_thr=0.25, max_box_per_component=4, min_box_spec_frac=0.45)
        method_boxes["component_comp4"] = b4
        method_clips["component_comp4"] = [comps4[int(ci)]["mask"] for ci in c4] if len(b4) else []
        b2, c2, comps2 = decode_detections_components(
            obj[0].float(), box_pred[0].float(), h, w, spec, thr=args.thr,
            fallback_thr=0.35, max_box_per_component=2, min_box_spec_frac=0.50)
        method_boxes["component_comp2"] = b2
        method_clips["component_comp2"] = [comps2[int(ci)]["mask"] for ci in c2] if len(b2) else []
        gtb, _ = gt_boxes(stem)
        method_boxes["gt_box_sam"] = boxes_norm_to_px(gtb, h, w)

        for m in methods:
            clips = method_clips.get(m)
            pred = sam_union(predictor, method_boxes[m], gt.shape, clips)
            if m in {"specimen_strict", "component_comp4", "component_comp2"}:
                pred = specimen_post_mask(pred, spec)
            d, j, pix = dice_iou(pred, gt)
            rows.append({
                "split": args.split,
                "stem": stem,
                "method": m,
                "dice": round(d, 6),
                "iou": round(j, 6),
                "pixel_accuracy": round(pix, 6),
                "n_box": int(len(method_boxes[m])),
                "gt_area_px": int(gt.sum()),
                "pred_area_px": int(pred.sum()),
            })
        if idx % 10 == 0 or idx == len(stems):
            print(f"[eval] {idx}/{len(stems)} {stem}", flush=True)

    out_csv = RESULTS / f"eval_{args.split}.csv"
    with open(out_csv, "w", newline="") as f:
        wri = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wri.writeheader()
        wri.writerows(rows)
    summary = summarize(rows)
    out_json = RESULTS / f"summary_{args.split}.json"
    json.dump(summary, open(out_json, "w"), indent=1)
    print("\n===== NEW DATA REAL SUMMARY =====")
    for m, s in summary.items():
        print(f"{m:18s} Dice median={s['dice_median']:.4f} mean={s['dice_mean']:.4f} "
              f"IoU median={s['iou_median']:.4f} pixAcc={s['pixel_accuracy_mean']:.4f} "
              f"box_med={s['n_box_median']:.1f}")
    print(f"-> {out_csv}")
    print(f"-> {out_json}")
    return summary


def summarize(rows):
    out = {}
    for method in sorted(set(r["method"] for r in rows)):
        rs = [r for r in rows if r["method"] == method]
        dice = np.asarray([float(r["dice"]) for r in rs])
        iou = np.asarray([float(r["iou"]) for r in rs])
        pix = np.asarray([float(r["pixel_accuracy"]) for r in rs])
        nb = np.asarray([int(r["n_box"]) for r in rs])
        out[method] = {
            "n": len(rs),
            "dice_median": float(np.median(dice)),
            "dice_mean": float(np.mean(dice)),
            "iou_median": float(np.median(iou)),
            "iou_mean": float(np.mean(iou)),
            "pixel_accuracy_mean": float(np.mean(pix)),
            "n_box_median": float(np.median(nb)),
            "n_box_mean": float(np.mean(nb)),
            "zero_box": int((nb == 0).sum()),
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("prepare")
    tr = sub.add_parser("train")
    tr.add_argument("--epochs", type=int, default=30)
    tr.add_argument("--batch", type=int, default=16)
    tr.add_argument("--grid", type=int, default=64)
    tr.add_argument("--lr", type=float, default=1e-4)
    tr.add_argument("--wd", type=float, default=1e-4)
    tr.add_argument("--min_pos", type=int, default=3)
    tr.add_argument("--thr", type=float, default=0.5)
    tr.add_argument("--seed", type=int, default=0)
    tr.add_argument("--ckpt_out", default="checkpoints/detector_newdata_real.pt")
    ev = sub.add_parser("eval")
    ev.add_argument("--split", choices=["train", "val", "test"], default="test")
    ev.add_argument("--ckpt", default="checkpoints/detector_newdata_real.pt")
    ev.add_argument("--thr", type=float, default=0.5)
    args = ap.parse_args()
    if args.cmd == "prepare":
        prepare()
    elif args.cmd == "train":
        train(args)
    elif args.cmd == "eval":
        eval_methods(args)


if __name__ == "__main__":
    main()
