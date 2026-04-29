import os
import time
import math
import copy
from collections import defaultdict
import json

import torch
import torchvision
from torch.utils.data import DataLoader
from PIL import Image
from pycocotools.coco import COCO
from pycocotools import mask as mask_utils

from torchvision.models.detection import maskrcnn_resnet50_fpn
from torchvision.models.detection import MaskRCNN_ResNet50_FPN_Weights
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor


# =========================
# 路径与训练参数，直接在这里改
# =========================
ROOT_DIR = "/home/heisecurtain/ProgramFiles/MyProgramFiles/Ros/35_fm-fusion_hkust/data/SgSlam/scans/my_data_2"
IMAGE_DIR = os.path.join(ROOT_DIR, "color")
TRAIN_JSON = os.path.join(ROOT_DIR, "coco_dataset/annotations/instances_train.json")
VAL_JSON = os.path.join(ROOT_DIR, "coco_dataset/annotations/instances_val.json")
OUTPUT_DIR = os.path.join(ROOT_DIR, "maskrcnn_output")

# 训练参数
NUM_EPOCHS = 20
BATCH_SIZE = 2
NUM_WORKERS = 4
LEARNING_RATE = 0.005
WEIGHT_DECAY = 0.0005
MOMENTUM = 0.9
LR_STEP_SIZE = 8
LR_GAMMA = 0.1
PRINT_FREQ = 20
SAVE_EVERY_EPOCH = True

# 是否使用预训练 backbone
USE_PRETRAINED = True

# 设备
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def collate_fn(batch):
    return tuple(zip(*batch))


class CocoInstanceDataset(torch.utils.data.Dataset):
    def __init__(self, image_dir, ann_file):
        self.image_dir = image_dir
        self.coco = COCO(ann_file)

        # 取所有 image id
        self.image_ids = sorted(self.coco.getImgIds())

        # 读取类别
        cats = self.coco.loadCats(self.coco.getCatIds())
        cats = sorted(cats, key=lambda x: x["id"])

        # 原始 COCO category_id -> 连续 id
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
            # 过滤无效框
            x, y, w, h = ann["bbox"]
            if w <= 1 or h <= 1:
                continue

            x1 = x
            y1 = y
            x2 = x + w
            y2 = y + h

            boxes.append([x1, y1, x2, y2])

            raw_cat_id = ann["category_id"]
            labels.append(self.cat_id_to_contiguous[raw_cat_id])

            # segmentation 是 RLE
            seg = ann["segmentation"]
            mask = mask_utils.decode(seg)
            if mask.ndim == 3:
                mask = mask[:, :, 0]
            masks.append(mask)

            areas.append(float(ann["area"]))
            iscrowd.append(int(ann.get("iscrowd", 0)))

        if len(boxes) == 0:
            # 空样本保护
            boxes = torch.zeros((0, 4), dtype=torch.float32)
            labels = torch.zeros((0,), dtype=torch.int64)
            masks = torch.zeros((0, img_info["height"], img_info["width"]), dtype=torch.uint8)
            areas = torch.zeros((0,), dtype=torch.float32)
            iscrowd = torch.zeros((0,), dtype=torch.int64)
        else:
            boxes = torch.as_tensor(boxes, dtype=torch.float32)
            labels = torch.as_tensor(labels, dtype=torch.int64)
            masks = torch.as_tensor(masks, dtype=torch.uint8)
            areas = torch.as_tensor(areas, dtype=torch.float32)
            iscrowd = torch.as_tensor(iscrowd, dtype=torch.int64)

        target = {}
        target["boxes"] = boxes
        target["labels"] = labels
        target["masks"] = masks
        target["image_id"] = torch.tensor([image_id], dtype=torch.int64)
        target["area"] = areas
        target["iscrowd"] = iscrowd

        return image, target


def get_model_instance_segmentation(num_classes, use_pretrained=True):
    if use_pretrained:
        weights = MaskRCNN_ResNet50_FPN_Weights.DEFAULT
        model = maskrcnn_resnet50_fpn(weights=weights)
    else:
        model = maskrcnn_resnet50_fpn(weights=None, weights_backbone=None)

    # 替换 box predictor
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)

    # 替换 mask predictor
    in_features_mask = model.roi_heads.mask_predictor.conv5_mask.in_channels
    hidden_layer = 256
    model.roi_heads.mask_predictor = MaskRCNNPredictor(
        in_features_mask,
        hidden_layer,
        num_classes
    )
    return model


def reduce_loss_dict(loss_dict):
    # 单卡版本，直接返回
    return loss_dict


def train_one_epoch(model, optimizer, data_loader, device, epoch, print_freq=20):
    model.train()

    loss_sum = 0.0
    iter_count = 0
    start_time = time.time()

    for i, (images, targets) in enumerate(data_loader):
        images = [img.to(device) for img in images]
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

        loss_dict = model(images, targets)
        losses = sum(loss for loss in loss_dict.values())

        loss_dict_reduced = reduce_loss_dict(loss_dict)
        loss_value = sum(loss for loss in loss_dict_reduced.values()).item()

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
    print(f"Epoch [{epoch}] training done, avg loss = {avg_loss:.4f}, time = {epoch_time:.1f}s")
    return avg_loss


@torch.no_grad()
def evaluate_loss(model, data_loader, device):
    model.train()  # torchvision detection 在 train 模式下才能返回 loss

    loss_sum = 0.0
    iter_count = 0

    for images, targets in data_loader:
        images = [img.to(device) for img in images]
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

        loss_dict = model(images, targets)
        loss_value = sum(loss for loss in loss_dict.values()).item()

        loss_sum += loss_value
        iter_count += 1

    avg_loss = loss_sum / max(iter_count, 1)
    return avg_loss


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print(f"Using device: {DEVICE}")
    print("Loading datasets...")

    train_dataset = CocoInstanceDataset(IMAGE_DIR, TRAIN_JSON)
    val_dataset = CocoInstanceDataset(IMAGE_DIR, VAL_JSON)

    print(f"Train images: {len(train_dataset)}")
    print(f"Val images: {len(val_dataset)}")
    print(f"Num classes (including background): {train_dataset.num_classes}")
    print("Class names:")
    for i, name in enumerate(train_dataset.class_names):
        print(f"  {i}: {name}")

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        collate_fn=collate_fn
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=NUM_WORKERS,
        collate_fn=collate_fn
    )

    print("Building model...")
    model = get_model_instance_segmentation(
        num_classes=train_dataset.num_classes,
        use_pretrained=USE_PRETRAINED
    )
    model.to(DEVICE)

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(
        params,
        lr=LEARNING_RATE,
        momentum=MOMENTUM,
        weight_decay=WEIGHT_DECAY
    )

    lr_scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer,
        step_size=LR_STEP_SIZE,
        gamma=LR_GAMMA
    )

    best_val_loss = float("inf")
    best_model_wts = copy.deepcopy(model.state_dict())

    # 保存类别映射
    meta_path = os.path.join(OUTPUT_DIR, "classes.json")

    meta_info = {
        "num_classes": int(train_dataset.num_classes),
        "class_names": [str(x) for x in train_dataset.class_names],
        "contiguous_to_cat_id": {str(int(k)): int(v) for k, v in train_dataset.contiguous_to_cat_id.items()},
    }

    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta_info, f, ensure_ascii=False, indent=2)

    print(f"Saved class metadata to: {meta_path}")

    print(f"Saved class metadata to: {meta_path}")

    for epoch in range(1, NUM_EPOCHS + 1):
        train_loss = train_one_epoch(
            model=model,
            optimizer=optimizer,
            data_loader=train_loader,
            device=DEVICE,
            epoch=epoch,
            print_freq=PRINT_FREQ
        )

        val_loss = evaluate_loss(
            model=model,
            data_loader=val_loader,
            device=DEVICE
        )

        print(f"Epoch [{epoch}] validation loss = {val_loss:.4f}")

        lr_scheduler.step()

        # 每轮保存
        if SAVE_EVERY_EPOCH:
            ckpt_path = os.path.join(OUTPUT_DIR, f"model_epoch_{epoch:03d}.pth")
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "train_loss": train_loss,
                    "val_loss": val_loss,
                    "class_names": train_dataset.class_names,
                    "num_classes": train_dataset.num_classes
                },
                ckpt_path
            )
            print(f"Saved checkpoint to: {ckpt_path}")

        # 保存最佳模型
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
                    "num_classes": train_dataset.num_classes
                },
                best_path
            )
            print(f"Updated best model: {best_path}")

    final_path = os.path.join(OUTPUT_DIR, "last_model.pth")
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "class_names": train_dataset.class_names,
            "num_classes": train_dataset.num_classes
        },
        final_path
    )
    print(f"Saved last model to: {final_path}")
    print("Training finished.")


if __name__ == "__main__":
    main()