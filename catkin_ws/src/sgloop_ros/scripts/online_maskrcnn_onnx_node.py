#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
os.environ["OPENCV_IO_ENABLE_GDAL"] = "0"

import sys
import json
import time
import numpy as np
import cv2

import rospy
from sensor_msgs.msg import Image
from std_msgs.msg import String

import onnxruntime as ort


# =========================
# 路径与 Topic 宏定义（统一在这里改）
# =========================
WORKSPACE_ROOT = "/home/heisecurtain/ProgramFiles/MyProgramFiles/Ros/35_fm-fusion_hkust"
DEFAULT_MODEL_PATH = WORKSPACE_ROOT + "/data/SgSlam/scans/my_data_2/maskrcnn_output/best_model_onnx.onnx"
DEFAULT_CLASSES_PATH = WORKSPACE_ROOT + "/data/SgSlam/scans/my_data_2/maskrcnn_output/classes.json"

# ONNX 不再直接订阅原始相机，而是订阅 gate 发来的一帧
DEFAULT_IMAGE_TOPIC = "/onnx/image_for_maskrcnn"

# ONNX 不再直接发给 OnlineMappingNode，而是发回 gate
DEFAULT_MASK_TOPIC = "/maskrcnn/raw_mask"
DEFAULT_LABEL_TOPIC = "/maskrcnn/raw_label"


class OnlineMaskRCNNONNXNode:
    def __init__(self):
        rospy.init_node('online_maskrcnn_node', anonymous=True)

        # =========================
        # ROS 参数
        # 保持原来的 topic 名称不变
        # =========================
        self.image_topic = rospy.get_param('~image_topic', DEFAULT_IMAGE_TOPIC)
        self.mask_topic = rospy.get_param('~mask_topic', DEFAULT_MASK_TOPIC)
        self.label_topic = rospy.get_param('~label_topic', DEFAULT_LABEL_TOPIC)

        self.model_path = rospy.get_param(
            '~model_path',
            DEFAULT_MODEL_PATH
        )

        self.classes_path = rospy.get_param(
            '~classes_path',
            DEFAULT_CLASSES_PATH
        )

        self.confidence_threshold = rospy.get_param('~confidence_threshold', 0.6)
        self.mask_threshold = rospy.get_param('~mask_threshold', 0.5)
        self.min_mask_area = rospy.get_param('~min_mask_area', 300)
        self.max_box_area_ratio = rospy.get_param('~max_box_area_ratio', 0.85)

        # 不改你的分辨率设置：保持和当前 ONNX 导出尺寸一致
        self.onnx_input_height = rospy.get_param('~onnx_input_height', 320)
        self.onnx_input_width = rospy.get_param('~onnx_input_width', 640)

        self.print_timing = rospy.get_param('~print_timing', True)

        # =========================
        # 检查 ONNX 文件
        # =========================
        if not os.path.exists(self.model_path):
            rospy.logerr(f"Cannot find ONNX model at {self.model_path}")
            sys.exit(1)

        if not os.path.exists(self.classes_path):
            rospy.logerr(f"Cannot find classes.json at {self.classes_path}")
            sys.exit(1)

        with open(self.classes_path, 'r', encoding='utf-8') as f:
            classes_info = json.load(f)
            self.class_names = classes_info['class_names']
            self.num_classes = int(classes_info['num_classes'])

        rospy.loginfo("Loaded classes:")
        for i, name in enumerate(self.class_names):
            rospy.loginfo(f"  {i}: {name}")

        # =========================
        # 初始化 ONNX Runtime
        # =========================
        self.session = self.create_onnx_session(self.model_path)

        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [o.name for o in self.session.get_outputs()]

        rospy.loginfo(f"ONNX input name: {self.input_name}")
        rospy.loginfo(f"ONNX output names: {self.output_names}")

        # =========================
        # ROS 发布与订阅
        # =========================
        self.mask_pub = rospy.Publisher(self.mask_topic, Image, queue_size=10)
        self.label_pub = rospy.Publisher(self.label_topic, String, queue_size=10)

        self.image_sub = rospy.Subscriber(
            self.image_topic,
            Image,
            self.image_callback,
            queue_size=1,
            buff_size=2**24
        )

        rospy.loginfo("Online ONNX MaskRCNN node started.")
        rospy.loginfo(f"Listening to image topic: {self.image_topic}")
        rospy.loginfo(f"Publishing mask topic: {self.mask_topic}")
        rospy.loginfo(f"Publishing label topic: {self.label_topic}")
        rospy.loginfo(f"ONNX model: {self.model_path}")
        rospy.loginfo(f"Classes file: {self.classes_path}")
        rospy.loginfo(f"ONNX input size: {self.onnx_input_height} x {self.onnx_input_width}")

    def create_onnx_session(self, onnx_path):
        """
        创建 ONNX Runtime session。
        这里先优先 CUDA，再 CPU。
        如果你确认 TensorRT 可用，也可以把 TensorrtExecutionProvider 加回来。
        """

        available_providers = ort.get_available_providers()

        rospy.loginfo("Available ONNX Runtime providers:")
        for p in available_providers:
            rospy.loginfo(f"  {p}")

        preferred_providers = [
            "CUDAExecutionProvider",
            "CPUExecutionProvider",
        ]

        providers = [
            p for p in preferred_providers
            if p in available_providers
        ]

        if len(providers) == 0:
            providers = ["CPUExecutionProvider"]

        rospy.loginfo("Using ONNX Runtime providers:")
        for p in providers:
            rospy.loginfo(f"  {p}")

        sess_options = ort.SessionOptions()
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        session = ort.InferenceSession(
            onnx_path,
            sess_options=sess_options,
            providers=providers
        )

        rospy.loginfo("ONNX model inputs:")
        for inp in session.get_inputs():
            rospy.loginfo(f"  name: {inp.name}, shape: {inp.shape}, type: {inp.type}")

        rospy.loginfo("ONNX model outputs:")
        for out in session.get_outputs():
            rospy.loginfo(f"  name: {out.name}, shape: {out.shape}, type: {out.type}")

        return session

    def ros_image_to_rgb_numpy(self, msg):
        """
        不使用 cv_bridge，手动把 sensor_msgs/Image 转成 RGB numpy 图像。

        支持:
            rgb8
            bgr8
            mono8
            rgba8
            bgra8

        返回:
            rgb_image: H x W x 3, uint8, RGB 格式
        """

        height = msg.height
        width = msg.width
        encoding = msg.encoding.lower()

        # 注意 step 可能大于 width * channels，因此这里按 step 处理更稳
        data = np.frombuffer(msg.data, dtype=np.uint8)

        if encoding == "rgb8":
            channels = 3
            row_data = data.reshape(height, msg.step)
            row_data = row_data[:, :width * channels]
            img = row_data.reshape(height, width, channels)
            return img.copy()

        elif encoding == "bgr8":
            channels = 3
            row_data = data.reshape(height, msg.step)
            row_data = row_data[:, :width * channels]
            img = row_data.reshape(height, width, channels)
            img = img[:, :, ::-1]
            return img.copy()

        elif encoding == "mono8":
            channels = 1
            row_data = data.reshape(height, msg.step)
            row_data = row_data[:, :width * channels]
            img = row_data.reshape(height, width)
            img = np.stack([img, img, img], axis=-1)
            return img.copy()

        elif encoding == "rgba8":
            channels = 4
            row_data = data.reshape(height, msg.step)
            row_data = row_data[:, :width * channels]
            img = row_data.reshape(height, width, channels)
            img = img[:, :, :3]
            return img.copy()

        elif encoding == "bgra8":
            channels = 4
            row_data = data.reshape(height, msg.step)
            row_data = row_data[:, :width * channels]
            img = row_data.reshape(height, width, channels)
            img = img[:, :, [2, 1, 0]]
            return img.copy()

        else:
            raise RuntimeError(f"Unsupported image encoding: {msg.encoding}")

    def numpy_mask_to_ros_image(self, mask_np, header):
        """
        不使用 cv_bridge，手动把 mono8 numpy mask 转成 sensor_msgs/Image。
        """

        if mask_np.dtype != np.uint8:
            mask_np = mask_np.astype(np.uint8)

        mask_np = np.ascontiguousarray(mask_np)

        msg = Image()
        msg.header = header
        msg.height = mask_np.shape[0]
        msg.width = mask_np.shape[1]
        msg.encoding = "mono8"
        msg.is_bigendian = 0
        msg.step = mask_np.shape[1]
        msg.data = mask_np.tobytes()

        return msg

    def preprocess_image(self, cv_image):
        """
        输入:
            cv_image: RGB 格式, H x W x 3, uint8

        输出:
            input_tensor: 1 x 3 x H_onnx x W_onnx, float32, 0~1
            orig_w, orig_h: 原图尺寸
        """

        orig_h, orig_w, _ = cv_image.shape

        resized = cv2.resize(
            cv_image,
            (self.onnx_input_width, self.onnx_input_height),
            interpolation=cv2.INTER_LINEAR
        )

        img_np = resized.astype(np.float32) / 255.0

        # HWC -> CHW
        img_np = np.transpose(img_np, (2, 0, 1))

        # CHW -> NCHW
        img_np = np.expand_dims(img_np, axis=0)

        img_np = np.ascontiguousarray(img_np, dtype=np.float32)

        return img_np, orig_w, orig_h

    def run_onnx_inference(self, input_tensor):
        """
        运行 ONNX 推理。
        """

        outputs = self.session.run(
            None,
            {
                self.input_name: input_tensor
            }
        )

        output_dict = {}
        for name, value in zip(self.output_names, outputs):
            output_dict[name] = value

        return output_dict, outputs

    def parse_onnx_outputs(self, output_dict, outputs):
        """
        解析 ONNX 输出。

        正常导出时输出名应该是:
            boxes, labels, scores, masks

        如果名字不匹配，则按顺序解析:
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
                    f"Output names: {self.output_names}"
                )

            boxes = outputs[0]
            labels = outputs[1]
            scores = outputs[2]
            masks = outputs[3]

        boxes = np.asarray(boxes)
        labels = np.asarray(labels)
        scores = np.asarray(scores)
        masks = np.asarray(masks)

        # boxes: [N, 4] 或 [1, N, 4]
        if boxes.ndim == 3 and boxes.shape[0] == 1:
            boxes = boxes[0]

        # labels: [N] 或 [1, N]
        if labels.ndim == 2 and labels.shape[0] == 1:
            labels = labels[0]

        # scores: [N] 或 [1, N]
        if scores.ndim == 2 and scores.shape[0] == 1:
            scores = scores[0]

        # masks: [N, 1, H, W] 或 [1, N, 1, H, W]
        if masks.ndim == 5 and masks.shape[0] == 1:
            masks = masks[0]

        return boxes, labels, scores, masks

    def rescale_boxes_to_original(self, boxes, orig_w, orig_h):
        """
        将 ONNX 输入尺寸下的 boxes 映射回原图尺寸。
        """

        if boxes.size == 0:
            return boxes

        scale_x = float(orig_w) / float(self.onnx_input_width)
        scale_y = float(orig_h) / float(self.onnx_input_height)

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

    def resize_mask_to_original(self, mask_prob, orig_w, orig_h):
        """
        将 ONNX 输出的 mask 概率图 resize 回原图尺寸。
        """

        mask_resized = cv2.resize(
            mask_prob.astype(np.float32),
            (orig_w, orig_h),
            interpolation=cv2.INTER_LINEAR
        )

        return mask_resized

    def image_callback(self, msg):
        try:
            # 不使用 cv_bridge，直接从 sensor_msgs/Image 转成 RGB numpy
            cv_image = self.ros_image_to_rgb_numpy(msg)
        except Exception as e:
            rospy.logerr(f"Error converting ROS Image without cv_bridge: {e}")
            return

        img_h, img_w, _ = cv_image.shape
        img_area = float(img_h * img_w)

        try:
            t0 = time.time()

            # 1. 预处理
            input_tensor, orig_w, orig_h = self.preprocess_image(cv_image)

            t1 = time.time()

            # 2. ONNX 推理
            output_dict, outputs = self.run_onnx_inference(input_tensor)

            t2 = time.time()

            # 3. 解析输出
            boxes, labels, scores, masks = self.parse_onnx_outputs(
                output_dict=output_dict,
                outputs=outputs
            )

            boxes = boxes.astype(np.float32)
            labels = labels.astype(np.int64)
            scores = scores.astype(np.float32)
            masks = masks.astype(np.float32)

            # 4. 置信度过滤
            keep = scores >= self.confidence_threshold

            boxes = boxes[keep]
            labels = labels[keep]
            scores = scores[keep]
            masks = masks[keep]

            # 5. 按置信度从高到低排序
            if len(scores) > 0:
                order = np.argsort(-scores)
                boxes = boxes[order]
                labels = labels[order]
                scores = scores[order]
                masks = masks[order]

            # 6. boxes 映射回原图尺寸
            boxes = self.rescale_boxes_to_original(
                boxes=boxes,
                orig_w=orig_w,
                orig_h=orig_h
            )

            # 7. 生成输出 mask 和 label json
            out_mask_img = np.zeros((img_h, img_w), dtype=np.uint8)
            mask_json = [{"value": 0, "label": "background"}]
            raw_tags_list = set()

            value = 0

            for i in range(len(boxes)):
                class_id = int(labels[i])

                if not (0 <= class_id < len(self.class_names)):
                    continue

                class_name = self.class_names[class_id]

                if class_name == "__background__":
                    continue

                score = float(scores[i])
                x0, y0, x1, y1 = boxes[i].tolist()

                box_area = max(0.0, x1 - x0) * max(0.0, y1 - y0)

                if box_area / img_area > self.max_box_area_ratio:
                    continue

                # masks 可能是 [N, 1, H, W]，也可能是 [N, H, W]
                if masks.ndim == 4:
                    obj_mask_prob = masks[i, 0]
                elif masks.ndim == 3:
                    obj_mask_prob = masks[i]
                else:
                    rospy.logwarn(f"Unexpected masks shape: {masks.shape}")
                    continue

                obj_mask_prob = self.resize_mask_to_original(
                    mask_prob=obj_mask_prob,
                    orig_w=orig_w,
                    orig_h=orig_h
                )

                obj_mask = obj_mask_prob > self.mask_threshold

                if not np.any(obj_mask):
                    continue

                if int(obj_mask.sum()) < self.min_mask_area:
                    continue

                if value >= 255:
                    rospy.logwarn("Instance count exceeds 255, truncating.")
                    break

                value += 1

                # 避免低分实例覆盖高分实例
                writable_region = np.logical_and(obj_mask, out_mask_img == 0)
                out_mask_img[writable_region] = value

                mask_json.append({
                    "value": value,
                    "labels": {class_name: score},
                    "box": [
                        float(x0),
                        float(y0),
                        float(x1),
                        float(y1)
                    ]
                })

                raw_tags_list.add(class_name)

            tags_str = " ".join([f"{t}." for t in raw_tags_list])

            output_label = {
                "raw_tags": tags_str,
                "tags": tags_str,
                "mask": mask_json
            }

            t3 = time.time()

            # 8. 不使用 cv_bridge，手动发布 mono8 mask
            mask_msg = self.numpy_mask_to_ros_image(out_mask_img, msg.header)

            label_msg = String()
            label_msg.data = json.dumps(output_label)

            self.mask_pub.publish(mask_msg)
            self.label_pub.publish(label_msg)

            t4 = time.time()

            if self.print_timing:
                rospy.loginfo(
                    "ONNX timing | "
                    f"preprocess: {(t1 - t0) * 1000:.2f} ms, "
                    f"infer: {(t2 - t1) * 1000:.2f} ms, "
                    f"postprocess: {(t3 - t2) * 1000:.2f} ms, "
                    f"publish: {(t4 - t3) * 1000:.2f} ms, "
                    f"instances: {value}"
                )

        except Exception as e:
            rospy.logerr(f"ONNX inference error: {e}")
            return


if __name__ == '__main__':
    try:
        node = OnlineMaskRCNNONNXNode()
        rospy.spin()
    except rospy.ROSInterruptException:
        pass