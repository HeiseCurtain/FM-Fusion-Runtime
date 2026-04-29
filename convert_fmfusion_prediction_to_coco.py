import os
import glob
import json
import random
from pathlib import Path

import cv2
import numpy as np
from pycocotools import mask as mask_utils



INPUT_FOLDER = "/home/heisecurtain/ProgramFiles/MyProgramFiles/Ros/35_fm-fusion_hkust/data/SgSlam/scans/my_data_2"
PREDICTION_FOLDER = "prediction_no_augment"
OUTPUT_FOLDER = "/home/heisecurtain/ProgramFiles/MyProgramFiles/Ros/35_fm-fusion_hkust/data/SgSlam/scans/my_data_2/coco_dataset"

# 数据划分
VAL_RATIO = 0.2
RANDOM_SEED = 42

# 过滤参数
MIN_MASK_PIXELS = 20
MIN_SCORE = 0.0

# 是否使用 json 中已有的 box
USE_BBOX_FROM_JSON = True

# 只保留指定类别时，在这里填写类别名列表；不限制则设为 None
# 例如：
# CLOSED_SET_CATEGORIES = ["chair", "table", "sofa", "bed", "cabinet", "door", "window", "sink", "refrigerator", "toilet"]
CLOSED_SET_CATEGORIES = None


def find_images(color_dir):
    exts = ["*.png", "*.jpg", "*.jpeg", "*.PNG", "*.JPG", "*.JPEG"]
    files = []
    for ext in exts:
        files.extend(glob.glob(os.path.join(color_dir, ext)))
    return sorted(files)


def encode_binary_mask_to_rle(binary_mask: np.ndarray):
    rle = mask_utils.encode(np.asfortranarray(binary_mask.astype(np.uint8)))
    rle["counts"] = rle["counts"].decode("utf-8")
    return rle


def load_prediction_json(json_path):
    with open(json_path, "r", encoding="utf-8") as f:
        return json.load(f)


def get_top_label_and_score(labels_dict):
    if not labels_dict:
        return None, None
    top_item = max(labels_dict.items(), key=lambda x: x[1])
    return top_item[0], float(top_item[1])


def main():
    color_dir = os.path.join(INPUT_FOLDER, "color")
    prediction_dir = os.path.join(INPUT_FOLDER, PREDICTION_FOLDER)
    output_dir = OUTPUT_FOLDER

    # coco 数据集输出文件夹
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(os.path.join(output_dir, "annotations"), exist_ok=True)

    # 输入文件夹必须存在 color/ prediction_no_augment/ (FM-Fusion 原始前端标注的结果)
    if not os.path.isdir(color_dir):
        raise FileNotFoundError(f"color folder not found: {color_dir}")
    if not os.path.isdir(prediction_dir):
        raise FileNotFoundError(f"prediction folder not found: {prediction_dir}")

    image_paths = find_images(color_dir)
    print(f"Found {len(image_paths)} images in {color_dir}")

    # 第一遍：统计有效类别和可用帧，后面再生成 train / val 划分
    category_name_set = set()           # 用于收集所有出现过的类别名称，后续会分配 category_id；只保留至少有一个有效实例的帧
    valid_frames = []                   # 防止一些图像中没有识别到任何东西，例子类似于 valid_frames = [("color/000001.png", "prediction/000001_label.json", "prediction/000001_mask.png"),    ("color/000002.png", "prediction/000002_label.json", "prediction/000002_mask.png"),]

    for img_path in image_paths:
        frame_name = Path(img_path).stem
        json_path = os.path.join(prediction_dir, f"{frame_name}_label.json")
        mask_path = os.path.join(prediction_dir, f"{frame_name}_mask.png")

        if not os.path.exists(json_path) or not os.path.exists(mask_path):
            continue

        
        # 读取 Json
        try:
            pred = load_prediction_json(json_path)
        except Exception as e:
            print(f"[WARN] failed to load json {json_path}: {e}")
            continue

        # 读取 mask 图
        instance_map = cv2.imread(mask_path, cv2.IMREAD_UNCHANGED)
        if instance_map is None:
            print(f"[WARN] failed to read mask image: {mask_path}")
            continue

        # 这里的 prediction json 里，mask 数组的每一项对应一个实例
        mask_entries = pred.get("mask", [])
        has_valid = False

        # 读取 json 里面字段，如果没有或者只有背景，就跳过这个实例
        for entry in mask_entries:
            value = entry.get("value", None)
            if value is None or value == 0:
                continue

            # labels 是一个字典，key 为类别名，value 为置信度
            labels_dict = entry.get("labels", {})
            label_name, score = get_top_label_and_score(labels_dict)

            if label_name is None:
                continue
            if score is None or score < MIN_SCORE:
                continue
            if CLOSED_SET_CATEGORIES is not None and label_name not in CLOSED_SET_CATEGORIES:
                continue

            binary_mask = (instance_map == value)
            area = int(binary_mask.sum())
            if area < MIN_MASK_PIXELS:
                continue

            category_name_set.add(label_name)
            has_valid = True

        # 如果没有检测到任何有效实例，就不把这个帧加入 valid_frames，后续也不会出现在 train/val 划分里了
        if has_valid:
            valid_frames.append((img_path, json_path, mask_path))

    if CLOSED_SET_CATEGORIES is not None:
        categories_sorted = CLOSED_SET_CATEGORIES
    else:
        categories_sorted = sorted(category_name_set)

    category_name_to_id = {name: i + 1 for i, name in enumerate(categories_sorted)}

    print(f"Collected {len(categories_sorted)} categories:")
    for k, v in category_name_to_id.items():
        print(f"  {v}: {k}")

    print(f"Valid frames with at least one instance: {len(valid_frames)}")

    # 按随机种子打乱后，划分 train / val
    random.seed(RANDOM_SEED)
    random.shuffle(valid_frames)

    n_total = len(valid_frames)
    n_val = int(n_total * VAL_RATIO)
    val_frames = valid_frames[:n_val]
    train_frames = valid_frames[n_val:]

    print(f"Train frames: {len(train_frames)}")
    print(f"Val frames: {len(val_frames)}")



    # 构造 COCO 格式的输出，主要是 images + annotations + categories 三部分
    def build_coco(frames):
        # 输出结构遵循 COCO：images + annotations + categories
        coco = {
            "images": [],
            "annotations": [],
            "categories": [{"id": cid, "name": cname} for cname, cid in category_name_to_id.items()]
        }

        ann_id = 1
        img_id = 1

        for img_path, json_path, mask_path in frames:
            frame_file_name = Path(img_path).name
            pred = load_prediction_json(json_path)
            instance_map = cv2.imread(mask_path, cv2.IMREAD_UNCHANGED)

            if instance_map is None:
                continue

            h, w = instance_map.shape[:2]

            coco["images"].append({
                "id": img_id,
                "file_name": frame_file_name,
                "width": w,
                "height": h
            })

            mask_entries = pred.get("mask", [])

            for entry in mask_entries:
                value = entry.get("value", None)
                if value is None or value == 0:
                    continue

                # 每个实例取最高分类别，作为 COCO 的 category_id
                labels_dict = entry.get("labels", {})
                label_name, score = get_top_label_and_score(labels_dict)

                if label_name is None:
                    continue
                if score is None or score < MIN_SCORE:
                    continue
                if label_name not in category_name_to_id:
                    continue

                binary_mask = (instance_map == value).astype(np.uint8)
                area = int(binary_mask.sum())

                if area < MIN_MASK_PIXELS:
                    continue

                # bbox 优先直接沿用预测结果里的 box；没有时再由 mask 反推
                if USE_BBOX_FROM_JSON and "box" in entry:
                    x0, y0, x1, y1 = entry["box"]
                    bbox = [float(x0), float(y0), float(x1 - x0), float(y1 - y0)]
                else:
                    ys, xs = np.where(binary_mask > 0)
                    if len(xs) == 0 or len(ys) == 0:
                        continue
                    x_min = float(xs.min())
                    y_min = float(ys.min())
                    x_max = float(xs.max())
                    y_max = float(ys.max())
                    bbox = [x_min, y_min, x_max - x_min + 1.0, y_max - y_min + 1.0]

                # COCO segmentation 这里用 RLE 编码的二值 mask
                segmentation = encode_binary_mask_to_rle(binary_mask)

                coco["annotations"].append({
                    "id": ann_id,
                    "image_id": img_id,
                    "category_id": category_name_to_id[label_name],
                    "bbox": bbox,
                    "area": float(area),
                    "segmentation": segmentation,
                    "iscrowd": 0,
                    "score": float(score),
                    "instance_value": int(value)
                })

                ann_id += 1

            img_id += 1

        return coco

    coco_train = build_coco(train_frames)
    coco_val = build_coco(val_frames)

    train_json_path = os.path.join(output_dir, "annotations", "instances_train.json")
    val_json_path = os.path.join(output_dir, "annotations", "instances_val.json")

    with open(train_json_path, "w", encoding="utf-8") as f:
        json.dump(coco_train, f, ensure_ascii=False, indent=2)

    with open(val_json_path, "w", encoding="utf-8") as f:
        json.dump(coco_val, f, ensure_ascii=False, indent=2)

    print("Done.")
    print("Train annotation:", train_json_path)
    print("Val annotation:", val_json_path)


if __name__ == "__main__":
    main()


# 自定义格式
# {
#   "mask": [
#     {
#       "value": 1, # mask 图中对应实例的像素值，uint16 类型
#       "labels": {
#         "chair": 0.92
#       },
#       "box": [100, 80, 220, 240]
#     }
#   ]
# }


# COCO 格式的 annotation 结构
# {
#   "annotations": [
#     {
#       "id": 1,
#       "image_id": 1,
#       "category_id": 1,
#       "bbox": [100.0, 80.0, 120.0, 160.0],
#       "area": 8500.0,
#       "segmentation": {
#         "size": [480, 640],
#         "counts": "..."       # RLE 编码的二值 mask，字符串形式
#       },
#       "iscrowd": 0
#     }
#   ]
# }