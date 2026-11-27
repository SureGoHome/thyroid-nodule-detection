"""
Retrain and evaluate Faster R-CNN, FCOS and RetinaNet (torchvision) on the
thyroid ultrasound dataset, with a setup consistent with the RT-DETRv2 run.

Usage (from a terminal or a notebook cell starting with "!"):

    python train_torchvision.py --model fasterrcnn
    python train_torchvision.py --model fcos
    python train_torchvision.py --model retinanet

Quick test first (2 epochs, to check everything runs):

    python train_torchvision.py --model fcos --epochs 2

Evaluate a saved checkpoint only (no training):

    python train_torchvision.py --model fcos --eval-only --weights runs/fcos/best.pth

Outputs go to runs/<model>/:
    best.pth            weights with the best validation mAP50-95
    last.pth            weights after the final epoch
    log.csv             per-epoch learning rate, training loss, validation mAP
    final_metrics.txt   Ultralytics-style tables (validation + test) for the paper
    config.txt          the exact settings used for this run

Changes from the original notebooks:
  * Learning rate: 5-epoch linear warm-up, then cosine decay to zero (per step),
    instead of StepLR(step_size=3, gamma=0.1).
  * Same optimiser for all three models: SGD, lr 0.005, momentum 0.9,
    weight decay 1e-4, batch size 4, 50 epochs.
  * Validation every epoch; the checkpoint with the best validation mAP50-95 is kept.
  * Albumentations augmentation (same list as RT-DETRv2, without mosaic).
  * Input size fixed at 640 x 640 (min_size = max_size = 640), so torchvision no
    longer rescales to 800.
  * trainable_backbone_layers = 5 for all models.
  * FCOS and RetinaNet: COCO-pretrained model loaded in full, then only the final
    classification layer is replaced (keeps the pretrained head layers and their
    GroupNorm).
  * Fixed random seed; no anomaly detection (it made RetinaNet ~10x slower).
  * Final evaluation uses the same Ultralytics-style metric code as RT-DETRv2
    (det_metrics.py), with labels shifted to 0-6 to match RT-DETRv2.
"""

import argparse
import contextlib
import csv
import io
import math
import os
import random
import time

import albumentations as A
import numpy as np
import torch
import torch.nn as nn
import torchvision
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchmetrics.detection.mean_ap import MeanAveragePrecision
from torchvision.datasets import CocoDetection
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.transforms import functional as F

from det_metrics import ObjectDetectionMetrics

# Class names, in the same order as RT-DETRv2 (index 0-6).
# In the COCO annotation files these are category_id 1-7 (0 is background).
CLASS_NAMES = {0: "thyroid gland", 1: "thyroid nodule", 2: "trachea",
               3: "esophagus", 4: "blood vessels", 5: "neck muscles",
               6: "lymph node"}
NUM_CLASSES = 8   # 7 classes + background, as torchvision expects


# --------------------------------------------------------------------------
# Settings
# --------------------------------------------------------------------------
def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, choices=["fasterrcnn", "fcos", "retinanet"])
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--lr", type=float, default=0.005)
    p.add_argument("--momentum", type=float, default=0.9)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--warmup-epochs", type=int, default=5)
    p.add_argument("--image-size", type=int, default=640)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--workers", type=int, default=0,
                   help="DataLoader workers. Keep 0 on Windows/Jupyter if you get errors.")
    p.add_argument("--clip-grad", type=float, default=0.0,
                   help="Gradient clipping max norm (0 = off). Try 10 if the loss becomes nan.")
    # Data locations (same names as in the original notebooks)
    p.add_argument("--train-img", default="trainval-image")
    p.add_argument("--test-img", default="test-image")
    p.add_argument("--train-ann", default="annotations_train.json")
    p.add_argument("--val-ann", default="annotations_val.json")
    p.add_argument("--test-ann", default="annotations_test.json")
    p.add_argument("--out-dir", default="runs")
    # Evaluation only
    p.add_argument("--eval-only", action="store_true")
    p.add_argument("--weights", default=None)
    # For testing the script without internet access (not for real runs)
    p.add_argument("--no-pretrained", action="store_true", help=argparse.SUPPRESS)
    return p.parse_args()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------
def train_augmentation(size, seed):
    # Same augmentations as the RT-DETRv2 run (mosaic not included).
    return A.Compose(
        [A.Perspective(p=0.2),
         A.HorizontalFlip(p=0.5),
         A.RandomBrightnessContrast(p=0.2),
         A.GaussNoise(std_range=(0.02, 0.05), p=0.3),
         A.CLAHE(p=0.2),
         A.RGBShift(p=0.2),
         A.ToGray(p=0.1),
         A.HueSaturationValue(p=0.2),
         A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.05, rotate_limit=5,
                            border_mode=0, p=0.2),
         A.Resize(height=size, width=size)],
        bbox_params=A.BboxParams(format="coco", label_fields=["category"], clip=True,
                                 min_area=25, min_width=1, min_height=1),
        seed=seed)


def eval_transform(size):
    return A.Compose(
        [A.Resize(height=size, width=size)],
        bbox_params=A.BboxParams(format="coco", label_fields=["category"], clip=True,
                                 min_area=1, min_width=1, min_height=1))


class ThyroidDataset(Dataset):
    """Wraps CocoDetection: applies Albumentations and returns (image, target)."""

    def __init__(self, img_dir, ann_file, transform):
        self.coco = CocoDetection(root=img_dir, annFile=ann_file)
        self.transform = transform

    def __len__(self):
        return len(self.coco)

    def __getitem__(self, idx):
        image, anns = self.coco[idx]
        image = np.array(image.convert("RGB"))
        bboxes, cats = [], []
        for a in anns:
            x, y, w, h = a["bbox"]
            if w > 0 and h > 0:
                bboxes.append([x, y, w, h])
                cats.append(a["category_id"])

        out = self.transform(image=image, bboxes=bboxes, category=cats)
        boxes = [[x, y, x + w, y + h] for x, y, w, h in out["bboxes"]]   # to xyxy
        target = {
            "boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
            "labels": torch.tensor(list(out["category"]), dtype=torch.int64),
        }
        return F.to_tensor(Image.fromarray(out["image"])), target


def collate_fn(batch):
    return tuple(zip(*batch))


# --------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------
def replace_cls_logits(head, num_classes, prior_prob=0.01):
    """Replace only the final classification conv of a FCOS/RetinaNet head."""
    old = head.cls_logits
    head.cls_logits = nn.Conv2d(old.in_channels, head.num_anchors * num_classes,
                                kernel_size=3, stride=1, padding=1)
    nn.init.normal_(head.cls_logits.weight, std=0.01)
    nn.init.constant_(head.cls_logits.bias, -math.log((1 - prior_prob) / prior_prob))
    head.num_classes = num_classes


def build_model(name, image_size, pretrained=True):
    kw = dict(weights="DEFAULT" if pretrained else None,
              weights_backbone=None,
              trainable_backbone_layers=5,
              min_size=image_size, max_size=image_size)
    det = torchvision.models.detection

    if name == "fasterrcnn":
        model = det.fasterrcnn_resnet50_fpn_v2(**kw)
        in_features = model.roi_heads.box_predictor.cls_score.in_features
        model.roi_heads.box_predictor = FastRCNNPredictor(in_features, NUM_CLASSES)
    elif name == "fcos":
        model = det.fcos_resnet50_fpn(**kw)
        replace_cls_logits(model.head.classification_head, NUM_CLASSES)
    elif name == "retinanet":
        model = det.retinanet_resnet50_fpn_v2(**kw)
        replace_cls_logits(model.head.classification_head, NUM_CLASSES)
    else:
        raise ValueError(name)
    return model


# --------------------------------------------------------------------------
# Training and evaluation
# --------------------------------------------------------------------------
@torch.no_grad()
def predict(model, loader, device):
    """Returns predictions and targets on CPU, with labels shifted to 0-6."""
    model.eval()
    preds, targets = [], []
    for images, tgts in loader:
        outputs = model([img.to(device) for img in images])
        for out, tgt in zip(outputs, tgts):
            preds.append({"boxes": out["boxes"].cpu(),
                          "scores": out["scores"].cpu(),
                          "labels": out["labels"].cpu() - 1})
            targets.append({"boxes": tgt["boxes"].cpu(),
                            "labels": tgt["labels"].cpu() - 1})
    return preds, targets


def val_map(preds, targets):
    """COCO-style mAP50-95 via torchmetrics, used only for checkpoint selection
    (the same criterion as the RT-DETRv2 run)."""
    metric = MeanAveragePrecision(iou_type="bbox")
    metric.warn_on_many_detections = False
    metric.update(preds, targets)
    r = metric.compute()
    return r["map"].item(), r["map_50"].item()


def ultralytics_table(preds, targets):
    """Runs the RT-DETRv2 notebook's metric code and returns its printed table,
    plus the six-class mean (lymph node excluded) used in the paper's Tables 3-4."""
    odm = ObjectDetectionMetrics(CLASS_NAMES)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        odm(preds, targets)
    rows = [odm.metrics.class_result(i)
            for i, c in enumerate(odm.metrics.ap_class_index) if c != 6]
    p, r, ap50, ap = np.mean(np.array(rows, dtype=float), axis=0)
    return (buf.getvalue() +
            "\nSix-class mean, lymph node excluded (use for Tables 3 and 4):\n"
            f"  Precision {p:.3f} | Recall {r:.3f} | mAP50 {ap50:.3f} | mAP50-95 {ap:.3f}\n")


def train(args, model, device, train_loader, val_loader, run_dir):
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(params, lr=args.lr, momentum=args.momentum,
                                weight_decay=args.weight_decay)
    total_steps = args.epochs * len(train_loader)
    warmup_steps = args.warmup_epochs * len(train_loader)
    lr_lambda = lambda step: min((step + 1) / warmup_steps,
                                 0.5 * (1 + math.cos(math.pi * step / total_steps)))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    best_map = -1.0
    log_path = os.path.join(run_dir, "log.csv")
    with open(log_path, "w", newline="") as f:
        csv.writer(f).writerow(["epoch", "lr_end", "train_loss", "val_mAP50-95",
                                "val_mAP50", "best", "minutes"])

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        running, n = 0.0, 0
        for images, targets in train_loader:
            images = [img.to(device) for img in images]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

            loss_dict = model(images, targets)
            loss = sum(loss_dict.values())
            if not torch.isfinite(loss):
                raise RuntimeError(
                    f"Loss became {loss.item()} in epoch {epoch}. Try --lr 0.0025 "
                    f"and/or --clip-grad 10.")

            optimizer.zero_grad()
            loss.backward()
            if args.clip_grad > 0:
                torch.nn.utils.clip_grad_norm_(params, args.clip_grad)
            optimizer.step()
            scheduler.step()                      # per step, not per epoch

            running += loss.item() * len(images)
            n += len(images)

        preds, targets = predict(model, val_loader, device)
        m, m50 = val_map(preds, targets)
        is_best = m > best_map
        if is_best:
            best_map = m
            torch.save(model.state_dict(), os.path.join(run_dir, "best.pth"))
        torch.save(model.state_dict(), os.path.join(run_dir, "last.pth"))

        minutes = (time.time() - t0) / 60
        lr_now = optimizer.param_groups[0]["lr"]
        print(f"Epoch {epoch}/{args.epochs} | lr {lr_now:.6f} | loss {running / n:.4f} | "
              f"val mAP50-95 {m:.4f} | val mAP50 {m50:.4f} | {minutes:.1f} min"
              + (" | best so far, saved" if is_best else ""), flush=True)
        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow([epoch, f"{lr_now:.8f}", f"{running / n:.5f}",
                                    f"{m:.4f}", f"{m50:.4f}", int(is_best), f"{minutes:.2f}"])

    print(f"Training done. Best validation mAP50-95: {best_map:.4f}")


def final_evaluation(model, device, val_loader, test_loader, run_dir, weights_path):
    model.load_state_dict(torch.load(weights_path, map_location=device, weights_only=True))
    model.to(device)
    report = [f"Weights: {weights_path}", ""]
    for name, loader in [("Validation set", val_loader), ("Testing set", test_loader)]:
        preds, targets = predict(model, loader, device)
        report += [name, ultralytics_table(preds, targets)]
    text = "\n".join(report)
    print(text)
    with open(os.path.join(run_dir, "final_metrics.txt"), "w") as f:
        f.write(text)


def main():
    args = get_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_dir = os.path.join(args.out_dir, args.model)
    os.makedirs(run_dir, exist_ok=True)
    print(f"Model: {args.model} | device: {device} | torch {torch.__version__} | "
          f"torchvision {torchvision.__version__}")

    size = args.image_size
    loader_kw = dict(batch_size=args.batch_size, collate_fn=collate_fn,
                     num_workers=args.workers)
    val_set = ThyroidDataset(args.test_img, args.val_ann, eval_transform(size))
    test_set = ThyroidDataset(args.test_img, args.test_ann, eval_transform(size))
    val_loader = DataLoader(val_set, shuffle=False, **loader_kw)
    test_loader = DataLoader(test_set, shuffle=False, **loader_kw)

    model = build_model(args.model, size, pretrained=not args.no_pretrained).to(device)
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")

    if not args.eval_only:
        train_set = ThyroidDataset(args.train_img, args.train_ann,
                                   train_augmentation(size, args.seed))
        g = torch.Generator()
        g.manual_seed(args.seed)
        train_loader = DataLoader(train_set, shuffle=True, generator=g, **loader_kw)
        print(f"Train {len(train_set)} | val {len(val_set)} | test {len(test_set)} images")

        with open(os.path.join(run_dir, "config.txt"), "w") as f:
            for k, v in sorted(vars(args).items()):
                f.write(f"{k}: {v}\n")
            f.write(f"torch: {torch.__version__}\ntorchvision: {torchvision.__version__}\n")
            f.write(f"albumentations: {A.__version__}\n")

        train(args, model, device, train_loader, val_loader, run_dir)

    weights = args.weights or os.path.join(run_dir, "best.pth")
    final_evaluation(model, device, val_loader, test_loader, run_dir, weights)


if __name__ == "__main__":
    main()
