#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import json

import torch
import torchvision
import torch.nn as nn

from torchvision.models.detection import MaskRCNN
from torchvision.models.detection import (
    fasterrcnn_mobilenet_v3_large_320_fpn,
    fasterrcnn_mobilenet_v3_large_fpn,
)


# =========================
# 兼容新版 torchvision 的 weights API
# =========================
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

MODEL_DIR = os.path.join(INPUT_FOLDER, "maskrcnn_output")
MODEL_PATH = os.path.join(MODEL_DIR, "best_model.pth")
CLASSES_PATH = os.path.join(MODEL_DIR, "classes.json")

ONNX_PATH = os.path.join(MODEL_DIR, "best_model_onnx.onnx")


# =========================
# 模型结构参数
# 必须和训练/推理保持一致
# =========================
BACKBONE_TYPE = "mobilenet_v3_large_320_fpn"

MIN_SIZE = 320
MAX_SIZE = 640
BOX_DETECTIONS_PER_IMG = 100


# =========================
# ONNX 固定输入尺寸
# Orin NX / TensorRT 建议先固定尺寸
# =========================
EXPORT_HEIGHT = 320
EXPORT_WIDTH = 640

# 导出阶段可以用 cuda，也可以用 cpu。
# 你要在 Orin NX 上 GPU 推理，不代表导出时必须 cuda。
# 但如果你本机 cuda 可用，也可以直接导出。
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class MaskRCNNONNXWrapper(nn.Module):
    """
    torchvision MaskRCNN 原始输入是 List[Tensor[C,H,W]]，
    ONNX 更适合 Tensor 输入。

    这里把输入改成：
        images: Tensor[1, 3, H, W]

    内部转换成：
        self.model([images[0]])

    输出改成 tuple：
        boxes, labels, scores, masks
    """

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, images):
        # images: [1, 3, H, W]
        image = images[0]

        outputs = self.model([image])
        output = outputs[0]

        boxes = output["boxes"]
        labels = output["labels"]
        scores = output["scores"]
        masks = output["masks"]

        return boxes, labels, scores, masks


def build_mobilenetv3_fpn_backbone_and_anchor(
    backbone_type: str = "mobilenet_v3_large_320_fpn",
):
    """
    构建 MobileNetV3-FPN backbone，并同时返回匹配的 anchor_generator。

    这个逻辑必须和你的 run_maskrcnn_light.py 保持一致。
    """

    print("Building MobileNetV3-FPN backbone and anchor generator...")
    print(f"torch version: {torch.__version__}")
    print(f"torchvision version: {torchvision.__version__}")
    print(f"HAS_NEW_WEIGHTS_API: {HAS_NEW_WEIGHTS_API}")
    print(f"BACKBONE_TYPE: {backbone_type}")

    if backbone_type == "mobilenet_v3_large_320_fpn":
        model_fn = fasterrcnn_mobilenet_v3_large_320_fpn
        weights = None

    elif backbone_type == "mobilenet_v3_large_fpn":
        model_fn = fasterrcnn_mobilenet_v3_large_fpn
        weights = None

    else:
        raise ValueError(
            f"Unsupported BACKBONE_TYPE: {backbone_type}. "
            "Use 'mobilenet_v3_large_320_fpn' or 'mobilenet_v3_large_fpn'."
        )

    detector = None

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

            detector = model_fn(pretrained=False)
            print("Detector built with fallback old API.")

    backbone = detector.backbone
    anchor_generator = detector.rpn.anchor_generator

    if not hasattr(backbone, "out_channels"):
        raise RuntimeError(
            "Backbone must have attribute out_channels for MaskRCNN."
        )

    print(f"Backbone out_channels: {backbone.out_channels}")

    if hasattr(anchor_generator, "sizes"):
        print(f"Anchor sizes: {anchor_generator.sizes}")

    if hasattr(anchor_generator, "aspect_ratios"):
        print(f"Anchor aspect ratios: {anchor_generator.aspect_ratios}")

    return backbone, anchor_generator


def build_maskrcnn_mobilenetv3_model(
    num_classes: int,
    backbone_type: str,
    min_size: int,
    max_size: int,
):
    backbone, anchor_generator = build_mobilenetv3_fpn_backbone_and_anchor(
        backbone_type=backbone_type
    )

    model = MaskRCNN(
        backbone=backbone,
        num_classes=num_classes,
        rpn_anchor_generator=anchor_generator,
        min_size=min_size,
        max_size=max_size,
        box_detections_per_img=BOX_DETECTIONS_PER_IMG,
    )

    return model


def load_checkpoint(model, model_path: str, device: str):
    print(f"Loading checkpoint from: {model_path}")

    checkpoint = torch.load(model_path, map_location=device)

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
    return model


def export_to_onnx(model, onnx_path: str):
    model.eval()

    wrapped_model = MaskRCNNONNXWrapper(model)
    wrapped_model.to(DEVICE)
    wrapped_model.eval()

    # 关键区别：
    # 旧版写法是 List[Tensor]，容易在 ONNX trace 时出错。
    # 新版 wrapper 输入是普通 Tensor[1, 3, H, W]。
    dummy_input = torch.randn(
        1,
        3,
        EXPORT_HEIGHT,
        EXPORT_WIDTH,
        dtype=torch.float32,
        device=DEVICE,
    )

    os.makedirs(os.path.dirname(onnx_path), exist_ok=True)

    print("=" * 80)
    print("Start exporting ONNX with wrapper...")
    print(f"ONNX_PATH: {onnx_path}")
    print(f"Dummy input: Tensor [1, 3, {EXPORT_HEIGHT}, {EXPORT_WIDTH}]")
    print("=" * 80)

    with torch.no_grad():
        # 导出前先跑一遍，提前发现模型本身的问题
        boxes, labels, scores, masks = wrapped_model(dummy_input)
        print("Dry run output:")
        print(f"  boxes:  {tuple(boxes.shape)}")
        print(f"  labels: {tuple(labels.shape)}")
        print(f"  scores: {tuple(scores.shape)}")
        print(f"  masks:  {tuple(masks.shape)}")

    torch.onnx.export(
        wrapped_model,
        dummy_input,
        onnx_path,
        export_params=True,
        opset_version=11,
        do_constant_folding=True,
        input_names=["images"],
        output_names=[
            "boxes",
            "labels",
            "scores",
            "masks",
        ],
        dynamic_axes=None,
    )

    print(f"ONNX exported successfully to: {onnx_path}")


def check_onnx(onnx_path: str):
    try:
        import onnx

        print("Checking ONNX model...")
        onnx_model = onnx.load(onnx_path)
        onnx.checker.check_model(onnx_model)
        print("ONNX check passed.")

    except ImportError:
        print("onnx package is not installed. Skip ONNX check.")
        print("Install with:")
        print("  pip install onnx")

    except Exception as e:
        print("ONNX check failed:")
        print(e)


def print_onnxruntime_io(onnx_path: str):
    try:
        import onnxruntime as ort

        print("Checking ONNX Runtime input/output...")

        providers = [
            "CUDAExecutionProvider",
            "CPUExecutionProvider",
        ]

        sess = ort.InferenceSession(
            onnx_path,
            providers=providers,
        )

        print("ONNX Runtime providers:")
        print(sess.get_providers())

        print("Inputs:")
        for inp in sess.get_inputs():
            print(f"  name: {inp.name}, shape: {inp.shape}, type: {inp.type}")

        print("Outputs:")
        for out in sess.get_outputs():
            print(f"  name: {out.name}, shape: {out.shape}, type: {out.type}")

    except ImportError:
        print("onnxruntime is not installed. Skip ONNX Runtime check.")
        print("For Orin NX, use Jetson-compatible onnxruntime-gpu or TensorRT.")

    except Exception as e:
        print("ONNX Runtime check failed:")
        print(e)


def main():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model checkpoint not found: {MODEL_PATH}")

    if not os.path.exists(CLASSES_PATH):
        raise FileNotFoundError(f"Classes file not found: {CLASSES_PATH}")

    with open(CLASSES_PATH, "r", encoding="utf-8") as f:
        class_meta = json.load(f)

    num_classes = int(class_meta["num_classes"])
    class_names = class_meta["class_names"]

    backbone_type = class_meta.get("backbone_type", BACKBONE_TYPE)
    min_size = int(class_meta.get("min_size", MIN_SIZE))
    max_size = int(class_meta.get("max_size", MAX_SIZE))

    print("=" * 80)
    print("Export Lightweight Mask R-CNN MobileNetV3-FPN to ONNX")
    print("=" * 80)

    print(f"MODEL_PATH: {MODEL_PATH}")
    print(f"CLASSES_PATH: {CLASSES_PATH}")
    print(f"ONNX_PATH: {ONNX_PATH}")
    print(f"DEVICE: {DEVICE}")
    print(f"num_classes: {num_classes}")
    print(f"class_names: {class_names}")
    print(f"backbone_type: {backbone_type}")
    print(f"min_size: {min_size}")
    print(f"max_size: {max_size}")
    print(f"EXPORT_HEIGHT: {EXPORT_HEIGHT}")
    print(f"EXPORT_WIDTH: {EXPORT_WIDTH}")

    model = build_maskrcnn_mobilenetv3_model(
        num_classes=num_classes,
        backbone_type=backbone_type,
        min_size=min_size,
        max_size=max_size,
    )

    model = load_checkpoint(
        model=model,
        model_path=MODEL_PATH,
        device=DEVICE,
    )

    model.to(DEVICE)
    model.eval()

    export_to_onnx(
        model=model,
        onnx_path=ONNX_PATH,
    )

    check_onnx(ONNX_PATH)
    print_onnxruntime_io(ONNX_PATH)

    print("Finished.")


if __name__ == "__main__":
    main()