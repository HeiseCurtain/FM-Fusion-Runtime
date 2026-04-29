#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import numpy as np
import rospy
import tf
from nav_msgs.msg import Odometry


class OdomImuToCameraSimple:
    def __init__(self):
        rospy.init_node("odom_imu_to_camera_simple", anonymous=False)

        # 输入：飞机 IMU/body odom
        self.odom_in_topic = rospy.get_param(
            "~odom_in_topic",
            "/mavros/local_position/odom_in_world_frame"
        )

        # 输出：相机 odom
        self.odom_out_topic = rospy.get_param(
            "~odom_out_topic",
            "/camera/odom_in_world_frame"
        )

        self.world_frame = rospy.get_param("~world_frame", "world")
        self.camera_frame = rospy.get_param("~camera_frame", "camera_color_optical_frame")
        self.publish_tf = rospy.get_param("~publish_tf", True)

        # ============================================================
        # 含义：
        #   T_body_cam0
        #
        # 用法：
        #   T_world_cam = T_world_body @ T_body_cam
        # ============================================================
        self.T_body_cam = np.array([
            [-1.0481189917520783e-02,  3.7924373580585105e-02,  9.9922564345919040e-01,  1.2278029216620909e-01],
            [-9.9931690679837848e-01,  3.5017361808551417e-02, -1.1811187869558851e-02,  2.9833175368508213e-02],
            [-3.5438177786588691e-02, -9.9866687451846992e-01,  3.7531444079290543e-02,  4.8718202914237257e-02],
            [0.0,                     0.0,                      0.0,                      1.0]
        ], dtype=np.float64)

        self.odom_pub = rospy.Publisher(
            self.odom_out_topic,
            Odometry,
            queue_size=20
        )

        self.tf_broadcaster = tf.TransformBroadcaster()

        self.odom_sub = rospy.Subscriber(
            self.odom_in_topic,
            Odometry,
            self.odom_callback,
            queue_size=50
        )

        rospy.loginfo("odom_imu_to_camera_simple started.")
        rospy.loginfo("Subscribe: %s", self.odom_in_topic)
        rospy.loginfo("Publish:   %s", self.odom_out_topic)
        rospy.loginfo("world_frame:  %s", self.world_frame)
        rospy.loginfo("camera_frame: %s", self.camera_frame)
        rospy.loginfo("T_body_cam:\n%s", self.T_body_cam)

    @staticmethod
    def odom_to_matrix(odom_msg):
        p = odom_msg.pose.pose.position
        q = odom_msg.pose.pose.orientation

        quat = [q.x, q.y, q.z, q.w]

        T = tf.transformations.quaternion_matrix(quat)
        T[0, 3] = p.x
        T[1, 3] = p.y
        T[2, 3] = p.z

        return T

    @staticmethod
    def matrix_to_odom_pose(T, odom_msg):
        q = tf.transformations.quaternion_from_matrix(T)

        odom_msg.pose.pose.position.x = float(T[0, 3])
        odom_msg.pose.pose.position.y = float(T[1, 3])
        odom_msg.pose.pose.position.z = float(T[2, 3])

        odom_msg.pose.pose.orientation.x = float(q[0])
        odom_msg.pose.pose.orientation.y = float(q[1])
        odom_msg.pose.pose.orientation.z = float(q[2])
        odom_msg.pose.pose.orientation.w = float(q[3])

    def odom_callback(self, odom_in):
        try:
            # 输入假设为 T_world_body
            T_world_body = self.odom_to_matrix(odom_in)

            # 核心转换：相机在世界系下的位姿
            T_world_cam = T_world_body @ self.T_body_cam

            odom_out = Odometry()
            odom_out.header.stamp = odom_in.header.stamp

            # 如果输入 odom 有 frame_id，就沿用；否则用参数 world_frame
            odom_out.header.frame_id = odom_in.header.frame_id if odom_in.header.frame_id else self.world_frame
            odom_out.child_frame_id = self.camera_frame

            self.matrix_to_odom_pose(T_world_cam, odom_out)

            # 协方差简单沿用
            odom_out.pose.covariance = odom_in.pose.covariance

            # twist 这里直接沿用；建图通常只用 pose
            odom_out.twist = odom_in.twist

            self.odom_pub.publish(odom_out)

            if self.publish_tf:
                q = tf.transformations.quaternion_from_matrix(T_world_cam)

                self.tf_broadcaster.sendTransform(
                    (
                        float(T_world_cam[0, 3]),
                        float(T_world_cam[1, 3]),
                        float(T_world_cam[2, 3])
                    ),
                    (
                        float(q[0]),
                        float(q[1]),
                        float(q[2]),
                        float(q[3])
                    ),
                    odom_in.header.stamp,
                    self.camera_frame,
                    odom_out.header.frame_id
                )

        except Exception as e:
            rospy.logwarn("Failed to convert odom: %s", str(e))


if __name__ == "__main__":
    node = OdomImuToCameraSimple()
    rospy.spin()