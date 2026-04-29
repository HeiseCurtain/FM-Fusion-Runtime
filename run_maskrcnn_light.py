#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import glob
import json
import time
from typing import List

import torch
import torchvision
import numpy as np
import cv2
from PIL import Image
import torchvision.transforms.functional as F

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
# 路径设置
# =========================
INPUT_FOLDER = "/home/heisecurtain/ProgramFiles/MyProgramFiles/Ros/35_fm-fusion_hkust/data/SgSlam/scans/my_data_2"
COLOR_DIR = os.path.join(INPUT_FOLDER, "color")

# 输出 prediction 文件夹
OUTPUT_DIR = os.path.join(INPUT_FOLDER, "prediction_no_augment")

# 注意：这里要改成你 MobileNetV3-FPN 训练输出的目录
MODEL_DIR = os.path.join(INPUT_FOLDER, "maskrcnn_output")
MODEL_PATH = os.path.join(MODEL_DIR, "best_model.pth")
CLASSES_PATH = os.path.join(MODEL_DIR, "classes.json")


# =========================
# 模型结构参数
# 必须和训练脚本保持一致
# =========================
BACKBONE_TYPE = "mobilenet_v3_large_320_fpn"

MIN_SIZE = 320
MAX_SIZE = 640
BOX_DETECTIONS_PER_IMG = 100


# =========================
# 推理参数
# =========================
CONFIDENCE_THRESHOLD = 0.3
MASK_THRESHOLD = 0.5
MIN_MASK_PIXELS = 100
MAX_BOX_AREA_RATIO = 0.95

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def get_image_list(color_dir: str) -> List[str]:
    patterns = ["*.png", "*.jpg", "*.jpeg", "*.JPG", "*.PNG", "*.JPEG"]

    img_list = []
    for p in patterns:
        img_list.extend(glob.glob(os.path.join(color_dir, p)))

    return sorted(img_list)


def build_tag_string(tags: List[str]) -> str:
    if not tags:
        return ""

    return ". ".join(tags) + "."


def build_mobilenetv3_fpn_backbone_and_anchor(
    backbone_type: str = "mobilenet_v3_large_320_fpn",
):
    """
    构建 MobileNetV3-FPN backbone，并同时返回匹配的 anchor_generator。

    注意：
    - Faster R-CNN MobileNetV3-FPN 本身没有 mask 输出；
    - 这里不是直接使用 Faster R-CNN；
    - 而是取出它的 backbone 和 anchor_generator；
    - 再放进 MaskRCNN 中，得到实例分割模型。
    """

    print("Building MobileNetV3-FPN backbone and anchor generator...")
    print(f"torch version: {torch.__version__}")
    print(f"torchvision version: {torchvision.__version__}")
    print(f"HAS_NEW_WEIGHTS_API: {HAS_NEW_WEIGHTS_API}")
    print(f"BACKBONE_TYPE: {backbone_type}")

    if backbone_type == "mobilenet_v3_large_320_fpn":
        model_fn = fasterrcnn_mobilenet_v3_large_320_fpn

        # 推理加载自己训练好的权重，所以这里不需要 COCO 权重
        weights = None

    elif backbone_type == "mobilenet_v3_large_fpn":
        model_fn = fasterrcnn_mobilenet_v3_large_fpn

        # 推理加载自己训练好的权重，所以这里不需要 COCO 权重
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
                pretrained=False,
                pretrained_backbone=False,
            )
            print("Detector built with old torchvision pretrained API.")
        except TypeError as e:
            print("Old pretrained API failed.")
            print(f"TypeError: {e}")

            # 最后兜底
            detector = model_fn(pretrained=False)
            print("Detector built with fallback old API.")

    backbone = detector.backbone
    anchor_generator = detector.rpn.anchor_generator

    if not hasattr(backbone, "out_channels"):
        raise RuntimeError(
            "Backbone must have attribute out_channels for MaskRCNN."
        )

    print(f"Backbone out_channels: {backbone.out_channels}")
    print("Use anchor_generator from Faster R-CNN MobileNetV3-FPN detector.")

    if hasattr(anchor_generator, "sizes"):
        print(f"Anchor sizes: {anchor_generator.sizes}")

    if hasattr(anchor_generator, "aspect_ratios"):
        print(f"Anchor aspect ratios: {anchor_generator.aspect_ratios}")

    return backbone, anchor_generator


def get_trained_maskrcnn_model(
    num_classes: int,
    model_path: str,
    device: str,
    backbone_type: str,
    min_size: int,
    max_size: int,
):
    """
    构建与训练阶段一致的 Mask R-CNN + MobileNetV3-FPN 模型，
    然后加载训练好的 checkpoint。
    """

    backbone, anchor_generator = build_mobilenetv3_fpn_backbone_and_anchor(
        backbone_type=backbone_type,
    )

    model = MaskRCNN(
        backbone=backbone,
        num_classes=num_classes,
        rpn_anchor_generator=anchor_generator,
        min_size=min_size,
        max_size=max_size,
        box_detections_per_img=BOX_DETECTIONS_PER_IMG,
    )

    checkpoint = torch.load(model_path, map_location=device)

    # 兼容两种保存方式：
    # 1. checkpoint 字典，包含 model_state_dict
    # 2. 直接保存的 state_dict
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]

        print("Loaded checkpoint format: dict with model_state_dict")

        if "model_type" in checkpoint:
            print(f"Checkpoint model_type: {checkpoint['model_type']}")

        if "backbone_type" in checkpoint:
            print(f"Checkpoint backbone_type: {checkpoint['backbone_type']}")

        if "min_size" in checkpoint:
            print(f"Checkpoint min_size: {checkpoint['min_size']}")

        if "max_size" in checkpoint:
            print(f"Checkpoint max_size: {checkpoint['max_size']}")

    else:
        state_dict = checkpoint
        print("Loaded checkpoint format: raw state_dict")

    model.load_state_dict(state_dict, strict=True)

    model.to(device)
    model.eval()

    return model


def main():
    if not os.path.isdir(COLOR_DIR):
        raise FileNotFoundError(f"Color folder not found: {COLOR_DIR}")

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model checkpoint not found: {MODEL_PATH}")

    if not os.path.exists(CLASSES_PATH):
        raise FileNotFoundError(f"Classes file not found: {CLASSES_PATH}")

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    img_list = get_image_list(COLOR_DIR)

    print("=" * 80)
    print("Offline prediction with Mask R-CNN + MobileNetV3-FPN")
    print("=" * 80)

    print(f"Found {len(img_list)} images to process in {COLOR_DIR}")

    if len(img_list) == 0:
        print("No images found. Exit.")
        return

    with open(CLASSES_PATH, "r", encoding="utf-8") as f:
        class_meta = json.load(f)

    class_names = class_meta["class_names"]
    num_classes = int(class_meta["num_classes"])

    # 如果 classes.json 里保存了模型结构信息，可以自动覆盖当前设置
    backbone_type = class_meta.get("backbone_type", BACKBONE_TYPE)
    min_size = int(class_meta.get("min_size", MIN_SIZE))
    max_size = int(class_meta.get("max_size", MAX_SIZE))

    print(f"Using device: {DEVICE}")
    print(f"Loading trained Mask R-CNN from: {MODEL_PATH}")
    print(f"Classes path: {CLASSES_PATH}")
    print(f"Output dir: {OUTPUT_DIR}")
    print(f"Backbone type: {backbone_type}")
    print(f"Min size: {min_size}")
    print(f"Max size: {max_size}")

    print("Loaded classes:")
    for i, name in enumerate(class_names):
        print(f"  {i}: {name}")

    model = get_trained_maskrcnn_model(
        num_classes=num_classes,
        model_path=MODEL_PATH,
        device=DEVICE,
        backbone_type=backbone_type,
        min_size=min_size,
        max_size=max_size,
    )

    total_infer_time = 0.0
    total_infer_count = 0

    for idx, img_path in enumerate(img_list, start=1):
        frame_name = os.path.splitext(os.path.basename(img_path))[0]

        print(f"[{idx}/{len(img_list)}] Processing {frame_name}")

        img_pil = Image.open(img_path).convert("RGB")
        img_tensor = F.to_tensor(img_pil).to(DEVICE)

        start_time = time.time()

        with torch.no_grad():
            prediction = model([img_tensor])[0]

        end_time = time.time()

        infer_time_ms = (end_time - start_time) * 1000.0
        total_infer_time += infer_time_ms
        total_infer_count += 1

        print(f"  -> inference time: {infer_time_ms:.2f} ms")

        boxes = prediction["boxes"].detach().cpu().numpy()
        labels = prediction["labels"].detach().cpu().numpy()
        scores = prediction["scores"].detach().cpu().numpy()
        masks = prediction["masks"].detach().cpu().numpy()  # [N, 1, H, W]

        keep = scores > CONFIDENCE_THRESHOLD

        boxes = boxes[keep]
        labels = labels[keep]
        scores = scores[keep]
        masks = masks[keep]

        if len(scores) > 0:
            order = np.argsort(-scores)

            boxes = boxes[order]
            labels = labels[order]
            scores = scores[order]
            masks = masks[order]

        img_w, img_h = img_pil.size
        image_area = float(img_w * img_h)

        mask_instances_img = np.zeros((img_h, img_w), dtype=np.uint8)

        detected_tags = []
        detected_tag_set = set()

        json_data = {
            "raw_tags": "",
            "tags": "",
            "mask": [
                {
                    "value": 0,
                    "label": "background"
                }
            ]
        }

        value = 0

        for i in range(len(boxes)):
            class_id = int(labels[i])

            if not (0 <= class_id < len(class_names)):
                continue

            class_name = class_names[class_id]

            if class_name == "__background__":
                continue

            score = float(scores[i])
            x0, y0, x1, y1 = boxes[i].tolist()

            box_area = max(0.0, x1 - x0) * max(0.0, y1 - y0)

            if box_area > MAX_BOX_AREA_RATIO * image_area:
                continue

            obj_mask = masks[i, 0] > MASK_THRESHOLD

            if not np.any(obj_mask):
                continue

            if int(obj_mask.sum()) < MIN_MASK_PIXELS:
                continue

            if value >= 255:
                print(
                    f"  -> warning: instance count exceeds 255 in {frame_name}, truncating."
                )
                break

            value += 1

            # 避免后面的低分实例覆盖前面的高分实例
            writable_region = np.logical_and(obj_mask, mask_instances_img == 0)
            mask_instances_img[writable_region] = value

            if class_name not in detected_tag_set:
                detected_tags.append(class_name)
                detected_tag_set.add(class_name)

            json_data["mask"].append(
                {
                    "value": value,
                    "labels": {class_name: score},
                    "box": [
                        float(x0),
                        float(y0),
                        float(x1),
                        float(y1)
                    ]
                }
            )

        # 没有实例时不写文件，避免 FM-Fusion 后端空 prediction 崩掉
        if value == 0:
            print(f"  -> no valid instances in {frame_name}, skip writing prediction")
            continue

        tag_str = build_tag_string(detected_tags)

        json_data["raw_tags"] = tag_str
        json_data["tags"] = tag_str

        json_file = os.path.join(OUTPUT_DIR, f"{frame_name}_label.json")

        with open(json_file, "w", encoding="utf-8") as f:
            json.dump(json_data, f, ensure_ascii=False, indent=2)

        mask_file = os.path.join(OUTPUT_DIR, f"{frame_name}_mask.png")

        ok = cv2.imwrite(mask_file, mask_instances_img)

        if not ok:
            raise RuntimeError(f"Failed to write mask image: {mask_file}")

        print(f"  -> kept {value} instance(s), saved.")

    if total_infer_count > 0:
        avg_time = total_infer_time / total_infer_count
        print(f"Average inference time: {avg_time:.2f} ms")

    print("Done! Predictions saved to:", OUTPUT_DIR)


if __name__ == "__main__":
    main()