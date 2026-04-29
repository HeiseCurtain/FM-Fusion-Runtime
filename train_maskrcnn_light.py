#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import time
import copy
import json
import numpy as np

import torch
import torchvision
from torch.utils.data import DataLoader
from PIL import Image
from pycocotools.coco import COCO
from pycocotools import mask as mask_utils

from torchvision.models.detection import MaskRCNN
from torchvision.models.detection import (
    fasterrcnn_mobilenet_v3_large_320_fpn,
    fasterrcnn_mobilenet_v3_large_fpn,
)

# 兼容新版 torchvision 的 weights API
try:
    from torchvision.models.detection import (
        FasterRCNN_MobileNet_V3_Large_320_FPN_Weights,
        FasterRCNN_MobileNet_V3_Large_FPN_Weights,
    )
    HAS_NEW_WEIGHTS_API = True
except ImportError:
    FasterRCNN_MobileNet_V3_Large_320_FPN_Weights = None
    FasterRCNN_MobileNet_V3_Large_FPN_Weights = None
    HAS_NEW_WEIGHTS_API = False


# =========================
# 路径与训练参数，直接在这里改
# =========================
ROOT_DIR = "/home/heisecurtain/ProgramFiles/MyProgramFiles/Ros/35_fm-fusion_hkust/data/SgSlam/scans/my_data_2"
IMAGE_DIR = os.path.join(ROOT_DIR, "color")
TRAIN_JSON = os.path.join(ROOT_DIR, "coco_dataset/annotations/instances_train.json")
VAL_JSON = os.path.join(ROOT_DIR, "coco_dataset/annotations/instances_val.json")
OUTPUT_DIR = os.path.join(ROOT_DIR, "maskrcnn_output")


# =========================
# 训练参数
# =========================
NUM_EPOCHS = 20
BATCH_SIZE = 2
NUM_WORKERS = 4

# MobileNetV3-FPN + 新 MaskRCNN head，建议比 ResNet50 版本稍小一点
LEARNING_RATE = 0.0025
WEIGHT_DECAY = 0.0005
MOMENTUM = 0.9

LR_STEP_SIZE = 8
LR_GAMMA = 0.1

PRINT_FREQ = 20
SAVE_EVERY_EPOCH = True


# =========================
# 模型轻量化参数
# =========================
# 可选：
# 1. "mobilenet_v3_large_320_fpn"：更轻、更快，推荐先用
# 2. "mobilenet_v3_large_fpn"：稍慢，可能精度更好
BACKBONE_TYPE = "mobilenet_v3_large_320_fpn"

# 是否使用 COCO 预训练 Faster R-CNN MobileNetV3-FPN
# 注意：这里不是直接用 Faster R-CNN 做分割，而是复用它的 backbone 和 anchor_generator
USE_PRETRAINED_BACKBONE = True

# Mask R-CNN 输入尺寸
# 如果显存不够，可以把 MAX_SIZE 改为 480
# 如果小目标多，可以试 MIN_SIZE=480, MAX_SIZE=800
MIN_SIZE = 320
MAX_SIZE = 640

# 每张图最多保留的检测数量，主要影响推理
BOX_DETECTIONS_PER_IMG = 100


# =========================
# 设备
# =========================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def collate_fn(batch):
    return tuple(zip(*batch))


class CocoInstanceDataset(torch.utils.data.Dataset):
    def __init__(self, image_dir, ann_file):
        self.image_dir = image_dir
        self.coco = COCO(ann_file)

        self.image_ids = sorted(self.coco.getImgIds())

        cats = self.coco.loadCats(self.coco.getCatIds())
        cats = sorted(cats, key=lambda x: x["id"])

        # COCO 原始 category_id -> 从 1 开始的连续类别 id
        self.cat_id_to_contiguous = {}
        self.contiguous_to_cat_id = {}
        self.class_names = ["__background__"]

        for i, cat in enumerate(cats, start=1):
            self.cat_id_to_contiguous[cat["id"]] = i
            self.contiguous_to_cat_id[i] = cat["id"]
            self.class_names.append(cat["name"])

        self.num_classes = len(self.class_names)

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, idx):
        image_id = self.image_ids[idx]
        img_info = self.coco.loadImgs(image_id)[0]

        img_h = int(img_info["height"])
        img_w = int(img_info["width"])

        img_path = os.path.join(self.image_dir, img_info["file_name"])
        image = Image.open(img_path).convert("RGB")
        image = torchvision.transforms.functional.to_tensor(image)

        ann_ids = self.coco.getAnnIds(imgIds=image_id, iscrowd=None)
        anns = self.coco.loadAnns(ann_ids)

        boxes = []
        labels = []
        masks = []
        areas = []
        iscrowd = []

        for ann in anns:
            x, y, w, h = ann["bbox"]

            # 过滤无效框
            if w <= 1 or h <= 1:
                continue

            x1 = max(0.0, float(x))
            y1 = max(0.0, float(y))
            x2 = min(float(img_w), float(x + w))
            y2 = min(float(img_h), float(y + h))

            if x2 <= x1 or y2 <= y1:
                continue

            raw_cat_id = ann["category_id"]

            if raw_cat_id not in self.cat_id_to_contiguous:
                continue

            seg = ann["segmentation"]

            # 支持 polygon 和 RLE 两种 COCO segmentation 格式
            if isinstance(seg, list):
                rles = mask_utils.frPyObjects(seg, img_h, img_w)
                rle = mask_utils.merge(rles)
                mask = mask_utils.decode(rle)
            else:
                mask = mask_utils.decode(seg)

            if mask.ndim == 3:
                mask = mask[:, :, 0]

            mask = mask.astype(np.uint8)

            # 防止空 mask
            if mask.sum() == 0:
                continue

            boxes.append([x1, y1, x2, y2])
            labels.append(self.cat_id_to_contiguous[raw_cat_id])
            masks.append(mask)
            areas.append(float(ann.get("area", (x2 - x1) * (y2 - y1))))
            iscrowd.append(int(ann.get("iscrowd", 0)))

        if len(boxes) == 0:
            boxes = torch.zeros((0, 4), dtype=torch.float32)
            labels = torch.zeros((0,), dtype=torch.int64)
            masks = torch.zeros((0, img_h, img_w), dtype=torch.uint8)
            areas = torch.zeros((0,), dtype=torch.float32)
            iscrowd = torch.zeros((0,), dtype=torch.int64)
        else:
            boxes = torch.as_tensor(boxes, dtype=torch.float32)
            labels = torch.as_tensor(labels, dtype=torch.int64)
            masks = torch.as_tensor(np.stack(masks, axis=0), dtype=torch.uint8)
            areas = torch.as_tensor(areas, dtype=torch.float32)
            iscrowd = torch.as_tensor(iscrowd, dtype=torch.int64)

        target = {
            "boxes": boxes,
            "labels": labels,
            "masks": masks,
            "image_id": torch.tensor([image_id], dtype=torch.int64),
            "area": areas,
            "iscrowd": iscrowd,
        }

        return image, target


def build_mobilenetv3_fpn_backbone_and_anchor(
    backbone_type="mobilenet_v3_large_320_fpn",
    use_pretrained_backbone=True,
):
    """
    构建 MobileNetV3-FPN backbone，并同时返回与它匹配的 anchor_generator。

    关键点：
    - Faster R-CNN MobileNetV3-FPN 自己内部有一套匹配好的 anchor_generator；
    - 如果只拿 detector.backbone，再直接构造 MaskRCNN，会导致 anchor 数量和 feature map 数量不匹配；
    - 所以这里同时复用 detector.rpn.anchor_generator。
    """

    print("Building MobileNetV3-FPN backbone and anchor generator...")
    print(f"torch version: {torch.__version__}")
    print(f"torchvision version: {torchvision.__version__}")
    print(f"HAS_NEW_WEIGHTS_API: {HAS_NEW_WEIGHTS_API}")
    print(f"BACKBONE_TYPE: {backbone_type}")
    print(f"USE_PRETRAINED_BACKBONE: {use_pretrained_backbone}")

    if backbone_type == "mobilenet_v3_large_320_fpn":
        model_fn = fasterrcnn_mobilenet_v3_large_320_fpn

        if HAS_NEW_WEIGHTS_API and use_pretrained_backbone:
            weights = FasterRCNN_MobileNet_V3_Large_320_FPN_Weights.COCO_V1
        else:
            weights = None

    elif backbone_type == "mobilenet_v3_large_fpn":
        model_fn = fasterrcnn_mobilenet_v3_large_fpn

        if HAS_NEW_WEIGHTS_API and use_pretrained_backbone:
            weights = FasterRCNN_MobileNet_V3_Large_FPN_Weights.COCO_V1
        else:
            weights = None

    else:
        raise ValueError(
            f"Unsupported BACKBONE_TYPE: {backbone_type}. "
            "Use 'mobilenet_v3_large_320_fpn' or 'mobilenet_v3_large_fpn'."
        )

    detector = None

    # =========================
    # 新版 torchvision 写法
    # =========================
    if HAS_NEW_WEIGHTS_API:
        try:
            detector = model_fn(
                weights=weights,
                weights_backbone=None,
            )
            print("Detector built with new torchvision weights API.")
        except TypeError as e:
            print("New weights API failed, fallback to old API.")
            print(f"TypeError: {e}")

    # =========================
    # 旧版 torchvision 写法
    # =========================
    if detector is None:
        try:
            detector = model_fn(
                pretrained=use_pretrained_backbone,
                pretrained_backbone=False,
            )
            print("Detector built with old torchvision pretrained API.")
        except TypeError as e:
            print("Old pretrained API failed.")
            print(f"TypeError: {e}")

            detector = model_fn(
                pretrained=False,
                pretrained_backbone=False,
            )
            print("Detector built without pretrained weights.")

    backbone = detector.backbone
    anchor_generator = detector.rpn.anchor_generator

    if not hasattr(backbone, "out_channels"):
        raise RuntimeError(
            "Backbone must have attribute out_channels for MaskRCNN."
        )

    print(f"Backbone out_channels: {backbone.out_channels}")
    print("Use anchor_generator from Faster R-CNN MobileNetV3-FPN detector.")

    # 可选：打印 anchor 配置信息，方便确认
    if hasattr(anchor_generator, "sizes"):
        print(f"Anchor sizes: {anchor_generator.sizes}")
    if hasattr(anchor_generator, "aspect_ratios"):
        print(f"Anchor aspect ratios: {anchor_generator.aspect_ratios}")

    return backbone, anchor_generator


def get_model_instance_segmentation(num_classes):
    """
    构建轻量化 Mask R-CNN。

    模型结构：
    - backbone: MobileNetV3-FPN
    - rpn_anchor_generator: 复用 Faster R-CNN MobileNetV3-FPN 中匹配好的 anchor generator
    - heads: MaskRCNN 自己的 box/mask heads

    输出包含：
    - boxes
    - labels
    - scores
    - masks
    """

    backbone, anchor_generator = build_mobilenetv3_fpn_backbone_and_anchor(
        backbone_type=BACKBONE_TYPE,
        use_pretrained_backbone=USE_PRETRAINED_BACKBONE,
    )

    model = MaskRCNN(
        backbone=backbone,
        num_classes=num_classes,
        rpn_anchor_generator=anchor_generator,
        min_size=MIN_SIZE,
        max_size=MAX_SIZE,
        box_detections_per_img=BOX_DETECTIONS_PER_IMG,
    )

    return model


def reduce_loss_dict(loss_dict):
    # 单卡训练，直接返回
    return loss_dict


def train_one_epoch(model, optimizer, data_loader, device, epoch, print_freq=20):
    model.train()

    loss_sum = 0.0
    iter_count = 0
    start_time = time.time()

    for i, (images, targets) in enumerate(data_loader):
        images = [img.to(device) for img in images]

        targets = [
            {k: v.to(device) for k, v in t.items()}
            for t in targets
        ]

        loss_dict = model(images, targets)
        losses = sum(loss for loss in loss_dict.values())

        loss_dict_reduced = reduce_loss_dict(loss_dict)
        loss_value = sum(loss for loss in loss_dict_reduced.values()).item()

        if not torch.isfinite(losses):
            print(f"Loss is not finite: {loss_value}")
            print(loss_dict_reduced)
            continue

        optimizer.zero_grad()
        losses.backward()
        optimizer.step()

        loss_sum += loss_value
        iter_count += 1

        if i % print_freq == 0:
            print(
                f"Epoch [{epoch}] Iter [{i}/{len(data_loader)}] "
                f"loss: {loss_value:.4f} "
                f"loss_classifier: {loss_dict_reduced.get('loss_classifier', torch.tensor(0.)).item():.4f} "
                f"loss_box_reg: {loss_dict_reduced.get('loss_box_reg', torch.tensor(0.)).item():.4f} "
                f"loss_mask: {loss_dict_reduced.get('loss_mask', torch.tensor(0.)).item():.4f} "
                f"loss_objectness: {loss_dict_reduced.get('loss_objectness', torch.tensor(0.)).item():.4f} "
                f"loss_rpn_box_reg: {loss_dict_reduced.get('loss_rpn_box_reg', torch.tensor(0.)).item():.4f}"
            )

    epoch_time = time.time() - start_time
    avg_loss = loss_sum / max(iter_count, 1)

    print(
        f"Epoch [{epoch}] training done, "
        f"avg loss = {avg_loss:.4f}, "
        f"time = {epoch_time:.1f}s"
    )

    return avg_loss


@torch.no_grad()
def evaluate_loss(model, data_loader, device):
    # torchvision detection 模型需要 train 模式 + targets 才返回 loss
    model.train()

    loss_sum = 0.0
    iter_count = 0

    for images, targets in data_loader:
        images = [img.to(device) for img in images]

        targets = [
            {k: v.to(device) for k, v in t.items()}
            for t in targets
        ]

        loss_dict = model(images, targets)
        loss_value = sum(loss for loss in loss_dict.values()).item()

        loss_sum += loss_value
        iter_count += 1

    avg_loss = loss_sum / max(iter_count, 1)
    return avg_loss


@torch.no_grad()
def quick_inference_test(model, dataset, device):
    """
    检查模型推理输出是否包含 masks。
    如果显存不足，可以在 main() 里注释掉这个函数调用。
    """
    model.eval()

    if len(dataset) == 0:
        print("Dataset is empty, skip quick inference test.")
        return

    image, _ = dataset[0]
    output = model([image.to(device)])[0]

    print("Quick inference test output keys:", list(output.keys()))

    if "masks" not in output:
        raise RuntimeError(
            "Current model does not output masks. "
            "This is not a valid instance segmentation model."
        )

    print("Quick inference test passed: model outputs masks.")


def save_class_metadata(dataset, output_dir):
    meta_path = os.path.join(output_dir, "classes.json")

    meta_info = {
        "num_classes": int(dataset.num_classes),
        "class_names": [str(x) for x in dataset.class_names],
        "contiguous_to_cat_id": {
            str(int(k)): int(v)
            for k, v in dataset.contiguous_to_cat_id.items()
        },
        "model_type": "maskrcnn_mobilenetv3_fpn",
        "backbone_type": BACKBONE_TYPE,
        "min_size": MIN_SIZE,
        "max_size": MAX_SIZE,
        "torch_version": torch.__version__,
        "torchvision_version": torchvision.__version__,
    }

    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta_info, f, ensure_ascii=False, indent=2)

    print(f"Saved class metadata to: {meta_path}")


def save_checkpoint(
    path,
    model,
    optimizer,
    epoch,
    train_loss,
    val_loss,
    dataset,
    extra_info=None,
):
    ckpt = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
        "train_loss": train_loss,
        "val_loss": val_loss,
        "class_names": dataset.class_names,
        "num_classes": dataset.num_classes,
        "model_type": "maskrcnn_mobilenetv3_fpn",
        "backbone_type": BACKBONE_TYPE,
        "min_size": MIN_SIZE,
        "max_size": MAX_SIZE,
        "torch_version": torch.__version__,
        "torchvision_version": torchvision.__version__,
    }

    if extra_info is not None:
        ckpt.update(extra_info)

    torch.save(ckpt, path)
    print(f"Saved checkpoint to: {path}")


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("=" * 80)
    print("Training Mask R-CNN + MobileNetV3-FPN Fixed Version")
    print("=" * 80)

    print(f"Using device: {DEVICE}")
    print(f"ROOT_DIR: {ROOT_DIR}")
    print(f"IMAGE_DIR: {IMAGE_DIR}")
    print(f"TRAIN_JSON: {TRAIN_JSON}")
    print(f"VAL_JSON: {VAL_JSON}")
    print(f"OUTPUT_DIR: {OUTPUT_DIR}")
    print(f"BACKBONE_TYPE: {BACKBONE_TYPE}")
    print(f"USE_PRETRAINED_BACKBONE: {USE_PRETRAINED_BACKBONE}")
    print(f"MIN_SIZE: {MIN_SIZE}")
    print(f"MAX_SIZE: {MAX_SIZE}")
    print(f"torch version: {torch.__version__}")
    print(f"torchvision version: {torchvision.__version__}")

    print("Loading datasets...")

    train_dataset = CocoInstanceDataset(IMAGE_DIR, TRAIN_JSON)
    val_dataset = CocoInstanceDataset(IMAGE_DIR, VAL_JSON)

    print(f"Train images: {len(train_dataset)}")
    print(f"Val images: {len(val_dataset)}")
    print(f"Num classes including background: {train_dataset.num_classes}")

    print("Class names:")
    for i, name in enumerate(train_dataset.class_names):
        print(f"  {i}: {name}")

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        collate_fn=collate_fn,
        pin_memory=True if DEVICE == "cuda" else False,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=NUM_WORKERS,
        collate_fn=collate_fn,
        pin_memory=True if DEVICE == "cuda" else False,
    )

    print("Building model...")

    model = get_model_instance_segmentation(
        num_classes=train_dataset.num_classes
    )

    model.to(DEVICE)

    # 如果显存不足，可以注释这一行
    quick_inference_test(model, train_dataset, DEVICE)

    params = [p for p in model.parameters() if p.requires_grad]

    optimizer = torch.optim.SGD(
        params,
        lr=LEARNING_RATE,
        momentum=MOMENTUM,
        weight_decay=WEIGHT_DECAY,
    )

    lr_scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer,
        step_size=LR_STEP_SIZE,
        gamma=LR_GAMMA,
    )

    save_class_metadata(train_dataset, OUTPUT_DIR)

    best_val_loss = float("inf")
    best_model_wts = copy.deepcopy(model.state_dict())

    print("Start training...")

    for epoch in range(1, NUM_EPOCHS + 1):
        train_loss = train_one_epoch(
            model=model,
            optimizer=optimizer,
            data_loader=train_loader,
            device=DEVICE,
            epoch=epoch,
            print_freq=PRINT_FREQ,
        )

        val_loss = evaluate_loss(
            model=model,
            data_loader=val_loader,
            device=DEVICE,
        )

        print(f"Epoch [{epoch}] validation loss = {val_loss:.4f}")

        lr_scheduler.step()

        if SAVE_EVERY_EPOCH:
            ckpt_path = os.path.join(
                OUTPUT_DIR,
                f"model_epoch_{epoch:03d}.pth"
            )

            save_checkpoint(
                path=ckpt_path,
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                train_loss=train_loss,
                val_loss=val_loss,
                dataset=train_dataset,
            )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model_wts = copy.deepcopy(model.state_dict())

            best_path = os.path.join(OUTPUT_DIR, "best_model.pth")

            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": best_model_wts,
                    "best_val_loss": best_val_loss,
                    "class_names": train_dataset.class_names,
                    "num_classes": train_dataset.num_classes,
                    "model_type": "maskrcnn_mobilenetv3_fpn",
                    "backbone_type": BACKBONE_TYPE,
                    "min_size": MIN_SIZE,
                    "max_size": MAX_SIZE,
                    "torch_version": torch.__version__,
                    "torchvision_version": torchvision.__version__,
                },
                best_path,
            )

            print(f"Updated best model: {best_path}")
            print(f"Best val loss: {best_val_loss:.4f}")

    final_path = os.path.join(OUTPUT_DIR, "last_model.pth")

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "class_names": train_dataset.class_names,
            "num_classes": train_dataset.num_classes,
            "model_type": "maskrcnn_mobilenetv3_fpn",
            "backbone_type": BACKBONE_TYPE,
            "min_size": MIN_SIZE,
            "max_size": MAX_SIZE,
            "torch_version": torch.__version__,
            "torchvision_version": torchvision.__version__,
        },
        final_path,
    )

    print(f"Saved last model to: {final_path}")
    print("Training finished.")


if __name__ == "__main__":
    main()