import os
import glob
import json
import argparse
from typing import List

import torch
import numpy as np
import cv2
from PIL import Image
import torchvision.transforms.functional as F
from torchvision.models.detection import (
    maskrcnn_resnet50_fpn,
    MaskRCNN_ResNet50_FPN_Weights,
)

# python3 run_maskrcnn_raw.py --input_folder /home/heisecurtain/ProgramFiles/MyProgramFiles/Ros/35_fm-fusion_hkust/data/SgSlam/scans/my_data

# COCO dataset classes map used by pretrained PyTorch Mask R-CNN
COCO_INSTANCE_CATEGORY_NAMES = [
    "__background__", "person", "bicycle", "car", "motorcycle", "airplane", "bus",
    "train", "truck", "boat", "traffic light", "fire hydrant", "N/A", "stop sign",
    "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "N/A", "backpack", "umbrella", "N/A", "N/A",
    "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
    "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "N/A", "wine glass", "cup", "fork", "knife", "spoon", "bowl",
    "banana", "apple", "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza",
    "donut", "cake", "chair", "couch", "potted plant", "bed", "N/A", "dining table",
    "N/A", "N/A", "toilet", "N/A", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone",
    "microwave", "oven", "toaster", "sink", "refrigerator", "N/A", "book",
    "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush"
]

# 可选：把 COCO 标签映射得更接近 FM-Fusion / NYUv2 风格
LABEL_MAP = {
    "couch": "sofa",
    "dining table": "table",
    "tv": "television",
}


def normalize_class_name(name: str) -> str:
    return LABEL_MAP.get(name, name)


def get_image_list(color_dir: str) -> List[str]:
    patterns = ["*.png", "*.jpg", "*.jpeg", "*.JPG", "*.PNG", "*.JPEG"]
    img_list = []
    for p in patterns:
        img_list.extend(glob.glob(os.path.join(color_dir, p)))
    return sorted(img_list)


def build_tag_string(tags: List[str]) -> str:
    if not tags:
        return ""
    return ". ".join(tags)


def main():
    parser = argparse.ArgumentParser(
        description="Generate FM-Fusion-compatible predictions using Mask R-CNN"
    )
    parser.add_argument(
        "--input_folder",
        required=True,
        type=str,
        help="Path to the sequence folder, e.g. data/SgSlam/scans/my_data",
    )
    parser.add_argument(
        "--confidence_threshold",
        type=float,
        default=0.5,
        help="Confidence threshold for detections",
    )
    parser.add_argument(
        "--mask_threshold",
        type=float,
        default=0.5,
        help="Threshold to binarize Mask R-CNN soft masks",
    )
    parser.add_argument(
        "--min_mask_pixels",
        type=int,
        default=150,
        help="Minimum number of mask pixels to keep an instance",
    )
    parser.add_argument(
        "--max_box_area_ratio",
        type=float,
        default=0.9,
        help="Maximum allowed box_area / image_area",
    )
    parser.add_argument(
        "--output_folder_name",
        type=str,
        default="prediction_no_augment",
        help="Output folder name under input_folder",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cpu", "cuda"],
        help="Inference device",
    )
    args = parser.parse_args()

    # Prepare directories
    color_dir = os.path.join(args.input_folder, "color")
    if not os.path.exists(color_dir):
        color_dir = args.input_folder

    if not os.path.isdir(color_dir):
        raise FileNotFoundError(f"Color folder not found: {color_dir}")

    output_dir = os.path.join(args.input_folder, args.output_folder_name)
    os.makedirs(output_dir, exist_ok=True)

    # Get image files
    img_list = get_image_list(color_dir)
    print(f"Found {len(img_list)} images to process in {color_dir}")
    if len(img_list) == 0:
        print("No images found. Exit.")
        return

    # Initialize device
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        if args.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but not available.")
        device = torch.device(args.device)

    print(f"Loading Mask R-CNN onto {device}...")

    # Load model using newer torchvision API
    weights = MaskRCNN_ResNet50_FPN_Weights.DEFAULT
    model = maskrcnn_resnet50_fpn(weights=weights).to(device)
    model.eval()

    # Process each frame
    for idx, img_path in enumerate(img_list, start=1):
        frame_name = os.path.splitext(os.path.basename(img_path))[0]
        print(f"[{idx}/{len(img_list)}] Processing {frame_name}")

        # Load image
        img_pil = Image.open(img_path).convert("RGB")
        img_tensor = F.to_tensor(img_pil).to(device)

        # Inference
        with torch.no_grad():
            prediction = model([img_tensor])[0]

        boxes = prediction["boxes"].detach().cpu().numpy()
        labels = prediction["labels"].detach().cpu().numpy()
        scores = prediction["scores"].detach().cpu().numpy()
        masks = prediction["masks"].detach().cpu().numpy()  # [N, 1, H, W]

        # Filter by confidence threshold
        keep = scores > args.confidence_threshold
        boxes = boxes[keep]
        labels = labels[keep]
        scores = scores[keep]
        masks = masks[keep]

        # Sort by score descending so higher-confidence instances overwrite overlaps last or first in a controlled way
        # 这里采用高分优先编号，写入顺序也是高分到低分
        if len(scores) > 0:
            order = np.argsort(-scores)
            boxes = boxes[order]
            labels = labels[order]
            scores = scores[order]
            masks = masks[order]

        img_w, img_h = img_pil.size
        image_area = float(img_w * img_h)

        # 这里改成 uint8，尽量贴近你原始 FM-Fusion 的 mask 风格
        # 如果你一帧实例可能超过255个，再改成 uint16
        mask_instances_img = np.zeros((img_h, img_w), dtype=np.uint8)

        # Keep stable tag order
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

        value = 0  # instance id counter, starts from 1

        for i in range(len(boxes)):
            class_id = int(labels[i])
            class_name = (
                COCO_INSTANCE_CATEGORY_NAMES[class_id]
                if 0 <= class_id < len(COCO_INSTANCE_CATEGORY_NAMES)
                else f"class_{class_id}"
            )
            class_name = normalize_class_name(class_name)

            # Skip invalid placeholders
            if class_name == "N/A" or class_name == "__background__":
                continue

            score = float(scores[i])
            x0, y0, x1, y1 = boxes[i].tolist()

            # Box filtering
            box_area = max(0.0, x1 - x0) * max(0.0, y1 - y0)
            if box_area > args.max_box_area_ratio * image_area:
                continue

            # Mask thresholding
            obj_mask = masks[i, 0] > args.mask_threshold

            # Skip empty masks
            if not np.any(obj_mask):
                continue

            # Skip too-small masks
            if int(obj_mask.sum()) < args.min_mask_pixels:
                continue

            # 防止 uint8 溢出
            if value >= 255:
                print(f"  -> warning: instance count exceeds 255 in {frame_name}, truncating.")
                break

            value += 1
            mask_instances_img[obj_mask] = value

            if class_name not in detected_tag_set:
                detected_tags.append(class_name)
                detected_tag_set.add(class_name)

            json_data["mask"].append(
                {
                    "value": value,
                    "labels": {class_name: score},
                    "box": [float(x0), float(y0), float(x1), float(y1)],
                }
            )

        tag_str = build_tag_string(detected_tags)
        json_data["raw_tags"] = tag_str
        json_data["tags"] = tag_str

        # Save JSON
        json_file = os.path.join(output_dir, f"{frame_name}_label.json")
        with open(json_file, "w", encoding="utf-8") as f:
            json.dump(json_data, f, ensure_ascii=False, indent=2)

        # Save mask image
        mask_file = os.path.join(output_dir, f"{frame_name}_mask.png")
        ok = cv2.imwrite(mask_file, mask_instances_img)
        if not ok:
            raise RuntimeError(f"Failed to write mask image: {mask_file}")

        print(f"  -> kept {value} instance(s), saved.")

    print("Done! Predictions saved to:", output_dir)


if __name__ == "__main__":
    main()
