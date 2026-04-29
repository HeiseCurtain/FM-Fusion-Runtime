import os
import glob
import json
import time
from typing import List

import torch
import numpy as np
import cv2
from PIL import Image
import torchvision.transforms.functional as F
from torchvision.models.detection import maskrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor


# =========================
# 直接在这里改路径
# =========================
INPUT_FOLDER = "/home/heisecurtain/ProgramFiles/MyProgramFiles/Ros/35_fm-fusion_hkust/data/SgSlam/scans/my_data_2"
COLOR_DIR = os.path.join(INPUT_FOLDER, "color")
OUTPUT_DIR = os.path.join(INPUT_FOLDER, "prediction_no_augment_trained")

MODEL_DIR = os.path.join(INPUT_FOLDER, "maskrcnn_output")
MODEL_PATH = os.path.join(MODEL_DIR, "best_model.pth")   # 如果没有 best_model.pth，就改成 last_model.pth
CLASSES_PATH = os.path.join(MODEL_DIR, "classes.json")

# 推理参数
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


def get_trained_maskrcnn_model(num_classes: int, model_path: str, device: str):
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

    checkpoint = torch.load(model_path, map_location=device)

    # 兼容两种保存方式
    if "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    else:
        state_dict = checkpoint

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
    print(f"Found {len(img_list)} images to process in {COLOR_DIR}")
    if len(img_list) == 0:
        print("No images found. Exit.")
        return

    with open(CLASSES_PATH, "r", encoding="utf-8") as f:
        class_meta = json.load(f)

    class_names = class_meta["class_names"]
    num_classes = int(class_meta["num_classes"])

    print(f"Using device: {DEVICE}")
    print(f"Loading trained Mask R-CNN from: {MODEL_PATH}")
    print("Loaded classes:")
    for i, name in enumerate(class_names):
        print(f"  {i}: {name}")

    model = get_trained_maskrcnn_model(
        num_classes=num_classes,
        model_path=MODEL_PATH,
        device=DEVICE
    )

    for idx, img_path in enumerate(img_list, start=1):
        frame_name = os.path.splitext(os.path.basename(img_path))[0]
        print(f"[{idx}/{len(img_list)}] Processing {frame_name}")

        img_pil = Image.open(img_path).convert("RGB")
        img_tensor = F.to_tensor(img_pil).to(DEVICE)

        start_time = time.time()
        with torch.no_grad():
            prediction = model([img_tensor])[0]
        end_time = time.time()
        
        print(f"  -> inference time: {(end_time - start_time) * 1000:.2f} ms")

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
                    "box": [float(x0), float(y0), float(x1), float(y1)]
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

    print("Done! Predictions saved to:", OUTPUT_DIR)


if __name__ == "__main__":
    main()