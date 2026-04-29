#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import time
import threading

import rospy
import message_filters

from sensor_msgs.msg import Image
from nav_msgs.msg import Odometry
from std_msgs.msg import String


# =========================
# Topic 宏定义
# =========================
DEFAULT_RGB_IN_TOPIC = "/camera/color/image_raw"
DEFAULT_DEPTH_IN_TOPIC = "/camera/depth/image_rect_raw"
DEFAULT_ODOM_IN_TOPIC = "/camera/odom_in_world_frame"

DEFAULT_RGB_TO_ONNX_TOPIC = "/onnx/image_for_maskrcnn"

DEFAULT_RAW_MASK_TOPIC = "/maskrcnn/raw_mask"
DEFAULT_RAW_LABEL_TOPIC = "/maskrcnn/raw_label"

DEFAULT_RGB_OUT_TOPIC = "/sync/color/image_raw"
DEFAULT_DEPTH_OUT_TOPIC = "/sync/depth/image_rect_raw"
DEFAULT_ODOM_OUT_TOPIC = "/sync/odom"
DEFAULT_MASK_OUT_TOPIC = "/sync/mask"
DEFAULT_LABEL_OUT_TOPIC = "/sync/label"


# =========================
# 参数宏定义
# =========================
DEFAULT_SYNC_QUEUE_SIZE = 10
DEFAULT_SYNC_SLOP = 0.05
DEFAULT_ONNX_TIMEOUT = 2.0
DEFAULT_LABEL_PUBLISH_DELAY = 0.005
DEFAULT_PRINT_DEBUG = True


class SynchronizedFrameExecutor:
    def __init__(self):
        rospy.init_node("frame_gate_node", anonymous=False)

        # =========================
        # ROS 参数
        # =========================
        self.rgb_in_topic = rospy.get_param("~rgb_in_topic", DEFAULT_RGB_IN_TOPIC)
        self.depth_in_topic = rospy.get_param("~depth_in_topic", DEFAULT_DEPTH_IN_TOPIC)
        self.odom_in_topic = rospy.get_param("~odom_in_topic", DEFAULT_ODOM_IN_TOPIC)

        self.rgb_to_onnx_topic = rospy.get_param("~rgb_to_onnx_topic", DEFAULT_RGB_TO_ONNX_TOPIC)

        self.raw_mask_topic = rospy.get_param("~raw_mask_topic", DEFAULT_RAW_MASK_TOPIC)
        self.raw_label_topic = rospy.get_param("~raw_label_topic", DEFAULT_RAW_LABEL_TOPIC)

        self.rgb_out_topic = rospy.get_param("~rgb_out_topic", DEFAULT_RGB_OUT_TOPIC)
        self.depth_out_topic = rospy.get_param("~depth_out_topic", DEFAULT_DEPTH_OUT_TOPIC)
        self.odom_out_topic = rospy.get_param("~odom_out_topic", DEFAULT_ODOM_OUT_TOPIC)
        self.mask_out_topic = rospy.get_param("~mask_out_topic", DEFAULT_MASK_OUT_TOPIC)
        self.label_out_topic = rospy.get_param("~label_out_topic", DEFAULT_LABEL_OUT_TOPIC)

        self.sync_queue_size = rospy.get_param("~sync_queue_size", DEFAULT_SYNC_QUEUE_SIZE)
        self.sync_slop = rospy.get_param("~sync_slop", DEFAULT_SYNC_SLOP)
        self.onnx_timeout = rospy.get_param("~onnx_timeout", DEFAULT_ONNX_TIMEOUT)
        self.label_publish_delay = rospy.get_param("~label_publish_delay", DEFAULT_LABEL_PUBLISH_DELAY)
        self.print_debug = rospy.get_param("~print_debug", DEFAULT_PRINT_DEBUG)

        # =========================
        # 状态变量
        # =========================
        self.lock = threading.Lock()

        self.busy = False
        self.pending_rgb = None
        self.pending_depth = None
        self.pending_odom = None
        self.pending_stamp = None
        self.pending_start_time = None
        self.pending_mask = None
        self.pending_label = None

        self.seq_id = 0
        self.drop_count = 0
        self.timeout_count = 0

        # =========================
        # Publishers
        # =========================
        self.rgb_to_onnx_pub = rospy.Publisher(self.rgb_to_onnx_topic, Image, queue_size=1)

        self.rgb_out_pub = rospy.Publisher(self.rgb_out_topic, Image, queue_size=1)
        self.depth_out_pub = rospy.Publisher(self.depth_out_topic, Image, queue_size=1)
        self.odom_out_pub = rospy.Publisher(self.odom_out_topic, Odometry, queue_size=1)
        self.mask_out_pub = rospy.Publisher(self.mask_out_topic, Image, queue_size=1)
        self.label_out_pub = rospy.Publisher(self.label_out_topic, String, queue_size=1)

        # =========================
        # Subscribers: 原始 RGB / Depth / Odom 同步
        # =========================
        self.rgb_sub = message_filters.Subscriber(self.rgb_in_topic, Image)
        self.depth_sub = message_filters.Subscriber(self.depth_in_topic, Image)
        self.odom_sub = message_filters.Subscriber(self.odom_in_topic, Odometry)

        self.sync = message_filters.ApproximateTimeSynchronizer(
            [self.rgb_sub, self.depth_sub, self.odom_sub],
            queue_size=self.sync_queue_size,
            slop=self.sync_slop,
            allow_headerless=False
        )
        self.sync.registerCallback(self.synced_input_callback)

        # =========================
        # Subscribers: ONNX 输出
        # =========================
        self.raw_mask_sub = rospy.Subscriber(self.raw_mask_topic, Image, self.raw_mask_callback, queue_size=1)
        self.raw_label_sub = rospy.Subscriber(self.raw_label_topic, String, self.raw_label_callback, queue_size=1)

        self.timer = rospy.Timer(rospy.Duration(0.05), self.timeout_check_callback)

        rospy.loginfo("SynchronizedFrameExecutor started.")
        rospy.loginfo("Input RGB:      %s", self.rgb_in_topic)
        rospy.loginfo("Input Depth:    %s", self.depth_in_topic)
        rospy.loginfo("Input Odom:     %s", self.odom_in_topic)
        rospy.loginfo("To ONNX RGB:    %s", self.rgb_to_onnx_topic)
        rospy.loginfo("Raw mask:       %s", self.raw_mask_topic)
        rospy.loginfo("Raw label:      %s", self.raw_label_topic)
        rospy.loginfo("Output RGB:     %s", self.rgb_out_topic)
        rospy.loginfo("Output Depth:   %s", self.depth_out_topic)
        rospy.loginfo("Output Odom:    %s", self.odom_out_topic)
        rospy.loginfo("Output Mask:    %s", self.mask_out_topic)
        rospy.loginfo("Output Label:   %s", self.label_out_topic)
        rospy.loginfo("sync_slop:      %.3f", self.sync_slop)
        rospy.loginfo("onnx_timeout:   %.3f", self.onnx_timeout)

    def synced_input_callback(self, rgb_msg, depth_msg, odom_msg):
        """
        收到同步 RGB / Depth / Odom。
        如果当前空闲，则接收这一帧并发送 RGB 给 ONNX。
        如果当前忙，则丢弃新输入。
        """

        with self.lock:
            if self.busy:
                self.drop_count += 1
                return

            self.busy = True
            self.pending_rgb = rgb_msg
            self.pending_depth = depth_msg
            self.pending_odom = odom_msg
            self.pending_stamp = rgb_msg.header.stamp
            self.pending_start_time = time.time()
            self.pending_mask = None
            self.pending_label = None
            self.seq_id += 1

            if self.print_debug:
                rospy.loginfo("[FrameGate] Accept frame %d | stamp %.6f", self.seq_id, self.pending_stamp.to_sec())

            self.rgb_to_onnx_pub.publish(rgb_msg)

    def raw_mask_callback(self, mask_msg):
        with self.lock:
            if not self.busy:
                return

            if mask_msg.header.stamp != self.pending_stamp:
                rospy.logwarn("[FrameGate] Raw mask stamp mismatch. pending %.6f, mask %.6f", self.pending_stamp.to_sec(), mask_msg.header.stamp.to_sec())

            self.pending_mask = mask_msg
            self.try_publish_synced_frame_locked()

    def raw_label_callback(self, label_msg):
        with self.lock:
            if not self.busy:
                return

            self.pending_label = label_msg
            self.try_publish_synced_frame_locked()

    def try_publish_synced_frame_locked(self):
        """
        mask 和 label 都返回后，统一发布同步帧。
        注意：调用该函数前必须已经持有 self.lock。
        """

        if self.pending_mask is None or self.pending_label is None:
            return

        stamp = self.pending_stamp

        out_rgb = self.pending_rgb
        out_depth = self.pending_depth
        out_odom = self.pending_odom
        out_mask = self.pending_mask
        out_label = self.pending_label

        out_rgb.header.stamp = stamp
        out_depth.header.stamp = stamp
        out_odom.header.stamp = stamp
        out_mask.header.stamp = stamp

        # 先发 label，让 OnlineMappingNode 的 labelCallback 先更新 latest_label_json_
        self.label_out_pub.publish(out_label)

        if self.label_publish_delay > 0.0:
            rospy.sleep(self.label_publish_delay)

        # 再发四个需要 message_filters 同步的 topic
        self.rgb_out_pub.publish(out_rgb)
        self.depth_out_pub.publish(out_depth)
        self.mask_out_pub.publish(out_mask)
        self.odom_out_pub.publish(out_odom)

        elapsed_ms = (time.time() - self.pending_start_time) * 1000.0

        if self.print_debug:
            rospy.loginfo("[FrameGate] Publish synced frame %d | elapsed %.2f ms | dropped %d", self.seq_id, elapsed_ms, self.drop_count)

        self.clear_pending_locked()

    def timeout_check_callback(self, event):
        with self.lock:
            if not self.busy or self.pending_start_time is None:
                return

            elapsed = time.time() - self.pending_start_time

            if elapsed > self.onnx_timeout:
                self.timeout_count += 1
                rospy.logwarn("[FrameGate] ONNX timeout %.3f s. Drop frame %d. timeout_count=%d", elapsed, self.seq_id, self.timeout_count)
                self.clear_pending_locked()

    def clear_pending_locked(self):
        """
        清空当前处理帧。
        注意：调用该函数前必须已经持有 self.lock。
        """

        self.busy = False
        self.pending_rgb = None
        self.pending_depth = None
        self.pending_odom = None
        self.pending_stamp = None
        self.pending_start_time = None
        self.pending_mask = None
        self.pending_label = None


if __name__ == "__main__":
    try:
        node = SynchronizedFrameExecutor()
        rospy.spin()
    except rospy.ROSInterruptException:
        pass