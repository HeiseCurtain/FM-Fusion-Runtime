#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import glob
import json
import time
from typing import List

import numpy as np
import cv2
from PIL import Image

import onnxruntime as ort


# =========================
# 路径设置
# 不改你的文件夹结构和输出命名
# =========================
INPUT_FOLDER = "/home/heisecurtain/ProgramFiles/MyProgramFiles/Ros/35_fm-fusion_hkust/data/SgSlam/scans/my_data_2"
COLOR_DIR = os.path.join(INPUT_FOLDER, "color")

# 输出 prediction 文件夹
# 保持和你原来的后端读取一致
OUTPUT_DIR = os.path.join(INPUT_FOLDER, "prediction_no_augment")

# 保持你当前的 MODEL_DIR，不改名字
MODEL_DIR = os.path.join(INPUT_FOLDER, "maskrcnn_output")
CLASSES_PATH = os.path.join(MODEL_DIR, "classes.json")

# 你的 ONNX 文件路径
# 如果你的 onnx 文件名不同，只改这里的文件名即可，不改文件夹结构
ONNX_PATH = os.path.join(MODEL_DIR, "best_model_onnx.onnx")


# =========================
# ONNX 输入尺寸
# 必须和导出 ONNX 时一致
# =========================
ONNX_INPUT_HEIGHT = 320
ONNX_INPUT_WIDTH = 640


# =========================
# 推理参数
# 保持和原脚本一致
# =========================
CONFIDENCE_THRESHOLD = 0.3
MASK_THRESHOLD = 0.5
MIN_MASK_PIXELS = 100
MAX_BOX_AREA_RATIO = 0.95


# =========================
# ONNX Runtime Provider
# 在 Orin NX 上建议优先 TensorRT / CUDA
# 如果当前环境没有 TensorRTExecutionProvider，会自动退到 CUDA/CPU
# =========================
PREFERRED_PROVIDERS = [
    "TensorrtExecutionProvider",
    "CUDAExecutionProvider",
    "CPUExecutionProvider",
]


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


def create_onnx_session(onnx_path: str):
    available_providers = ort.get_available_providers()

    print("Available ONNX Runtime providers:")
    for p in available_providers:
        print(f"  {p}")

    providers = [
        p for p in PREFERRED_PROVIDERS
        if p in available_providers
    ]

    if len(providers) == 0:
        providers = ["CPUExecutionProvider"]

    print("Using providers:")
    for p in providers:
        print(f"  {p}")

    sess_options = ort.SessionOptions()
    sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    session = ort.InferenceSession(
        onnx_path,
        sess_options=sess_options,
        providers=providers
    )

    print("ONNX model inputs:")
    for inp in session.get_inputs():
        print(f"  name: {inp.name}, shape: {inp.shape}, type: {inp.type}")

    print("ONNX model outputs:")
    for out in session.get_outputs():
        print(f"  name: {out.name}, shape: {out.shape}, type: {out.type}")

    return session


def preprocess_image(img_pil: Image.Image):
    """
    将 PIL RGB 图像转换为 ONNX 输入。

    注意：
    你的 ONNX 是固定输入尺寸导出的：
        [1, 3, ONNX_INPUT_HEIGHT, ONNX_INPUT_WIDTH]

    因此这里需要 resize 到导出时的尺寸。
    后处理时再把 boxes 和 masks 映射回原图尺寸。
    """

    orig_w, orig_h = img_pil.size

    img_resized = img_pil.resize(
        (ONNX_INPUT_WIDTH, ONNX_INPUT_HEIGHT),
        Image.BILINEAR
    )

    img_np = np.array(img_resized).astype(np.float32) / 255.0

    # HWC -> CHW
    img_np = np.transpose(img_np, (2, 0, 1))

    # CHW -> NCHW
    img_np = np.expand_dims(img_np, axis=0)

    img_np = np.ascontiguousarray(img_np, dtype=np.float32)

    return img_np, orig_w, orig_h


def run_onnx_inference(session, input_tensor):
    input_name = session.get_inputs()[0].name

    outputs = session.run(
        None,
        {
            input_name: input_tensor
        }
    )

    output_names = [o.name for o in session.get_outputs()]

    output_dict = {}
    for name, value in zip(output_names, outputs):
        output_dict[name] = value

    return output_dict, outputs, output_names


def parse_onnx_outputs(output_dict, outputs, output_names):
    """
    兼容两类情况：

    情况 A：导出时 output_names 是：
        boxes, labels, scores, masks

    情况 B：ONNX Runtime 返回名字不是这几个，
    则按顺序解析：
        outputs[0] -> boxes
        outputs[1] -> labels
        outputs[2] -> scores
        outputs[3] -> masks
    """

    if all(k in output_dict for k in ["boxes", "labels", "scores", "masks"]):
        boxes = output_dict["boxes"]
        labels = output_dict["labels"]
        scores = output_dict["scores"]
        masks = output_dict["masks"]
    else:
        if len(outputs) < 4:
            raise RuntimeError(
                f"ONNX output number is {len(outputs)}, expected at least 4. "
                f"Output names: {output_names}"
            )

        boxes = outputs[0]
        labels = outputs[1]
        scores = outputs[2]
        masks = outputs[3]

    boxes = np.asarray(boxes)
    labels = np.asarray(labels)
    scores = np.asarray(scores)
    masks = np.asarray(masks)

    # 有些 ONNX 导出可能会带 batch 维度，这里做兼容
    # boxes: [N, 4] or [1, N, 4]
    if boxes.ndim == 3 and boxes.shape[0] == 1:
        boxes = boxes[0]

    # labels: [N] or [1, N]
    if labels.ndim == 2 and labels.shape[0] == 1:
        labels = labels[0]

    # scores: [N] or [1, N]
    if scores.ndim == 2 and scores.shape[0] == 1:
        scores = scores[0]

    # masks: [N, 1, H, W] or [1, N, 1, H, W]
    if masks.ndim == 5 and masks.shape[0] == 1:
        masks = masks[0]

    return boxes, labels, scores, masks


def rescale_boxes_to_original(boxes, orig_w, orig_h):
    """
    ONNX 输入是 resize 后的尺寸，
    boxes 需要从 ONNX_INPUT_WIDTH/HEIGHT 映射回原图尺寸。
    """

    if boxes.size == 0:
        return boxes

    scale_x = float(orig_w) / float(ONNX_INPUT_WIDTH)
    scale_y = float(orig_h) / float(ONNX_INPUT_HEIGHT)

    boxes_scaled = boxes.copy().astype(np.float32)

    boxes_scaled[:, 0] *= scale_x
    boxes_scaled[:, 2] *= scale_x
    boxes_scaled[:, 1] *= scale_y
    boxes_scaled[:, 3] *= scale_y

    boxes_scaled[:, 0] = np.clip(boxes_scaled[:, 0], 0, orig_w - 1)
    boxes_scaled[:, 2] = np.clip(boxes_scaled[:, 2], 0, orig_w - 1)
    boxes_scaled[:, 1] = np.clip(boxes_scaled[:, 1], 0, orig_h - 1)
    boxes_scaled[:, 3] = np.clip(boxes_scaled[:, 3], 0, orig_h - 1)

    return boxes_scaled


def resize_mask_to_original(mask, orig_w, orig_h):
    """
    将 ONNX 输出 mask resize 回原图尺寸。
    """

    mask_resized = cv2.resize(
        mask.astype(np.float32),
        (orig_w, orig_h),
        interpolation=cv2.INTER_LINEAR
    )

    return mask_resized


def main():
    if not os.path.isdir(COLOR_DIR):
        raise FileNotFoundError(f"Color folder not found: {COLOR_DIR}")

    if not os.path.exists(ONNX_PATH):
        raise FileNotFoundError(f"ONNX model not found: {ONNX_PATH}")

    if not os.path.exists(CLASSES_PATH):
        raise FileNotFoundError(f"Classes file not found: {CLASSES_PATH}")

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    img_list = get_image_list(COLOR_DIR)

    print("=" * 80)
    print("Offline prediction with ONNX Mask R-CNN + MobileNetV3-FPN")
    print("=" * 80)

    print(f"Found {len(img_list)} images to process in {COLOR_DIR}")

    if len(img_list) == 0:
        print("No images found. Exit.")
        return

    with open(CLASSES_PATH, "r", encoding="utf-8") as f:
        class_meta = json.load(f)

    class_names = class_meta["class_names"]
    num_classes = int(class_meta["num_classes"])

    print(f"ONNX_PATH: {ONNX_PATH}")
    print(f"Classes path: {CLASSES_PATH}")
    print(f"Output dir: {OUTPUT_DIR}")
    print(f"ONNX input size: {ONNX_INPUT_HEIGHT} x {ONNX_INPUT_WIDTH}")

    print("Loaded classes:")
    for i, name in enumerate(class_names):
        print(f"  {i}: {name}")

    session = create_onnx_session(ONNX_PATH)

    total_infer_time = 0.0
    total_infer_count = 0

    for idx, img_path in enumerate(img_list, start=1):
        frame_name = os.path.splitext(os.path.basename(img_path))[0]

        print(f"[{idx}/{len(img_list)}] Processing {frame_name}")

        img_pil = Image.open(img_path).convert("RGB")
        input_tensor, orig_w, orig_h = preprocess_image(img_pil)

        start_time = time.time()

        output_dict, outputs, output_names = run_onnx_inference(
            session=session,
            input_tensor=input_tensor
        )

        end_time = time.time()

        infer_time_ms = (end_time - start_time) * 1000.0
        total_infer_time += infer_time_ms
        total_infer_count += 1

        print(f"  -> ONNX inference time: {infer_time_ms:.2f} ms")

        boxes, labels, scores, masks = parse_onnx_outputs(
            output_dict=output_dict,
            outputs=outputs,
            output_names=output_names
        )

        boxes = boxes.astype(np.float32)
        labels = labels.astype(np.int64)
        scores = scores.astype(np.float32)
        masks = masks.astype(np.float32)

        # 置信度过滤
        keep = scores > CONFIDENCE_THRESHOLD

        boxes = boxes[keep]
        labels = labels[keep]
        scores = scores[keep]
        masks = masks[keep]

        # 按置信度排序
        if len(scores) > 0:
            order = np.argsort(-scores)

            boxes = boxes[order]
            labels = labels[order]
            scores = scores[order]
            masks = masks[order]

        # boxes 映射回原图
        boxes = rescale_boxes_to_original(
            boxes=boxes,
            orig_w=orig_w,
            orig_h=orig_h
        )

        image_area = float(orig_w * orig_h)

        mask_instances_img = np.zeros((orig_h, orig_w), dtype=np.uint8)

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

            # masks 可能是 [N, 1, H, W]，也可能是 [N, H, W]
            if masks.ndim == 4:
                obj_mask_prob = masks[i, 0]
            elif masks.ndim == 3:
                obj_mask_prob = masks[i]
            else:
                raise RuntimeError(f"Unexpected masks shape: {masks.shape}")

            # resize mask 到原图大小
            obj_mask_prob = resize_mask_to_original(
                mask=obj_mask_prob,
                orig_w=orig_w,
                orig_h=orig_h
            )

            obj_mask = obj_mask_prob > MASK_THRESHOLD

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

        # 没有实例时不写文件，保持你原来的逻辑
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
        print(f"Average ONNX inference time: {avg_time:.2f} ms")

    print("Done! Predictions saved to:", OUTPUT_DIR)


if __name__ == "__main__":
    main()