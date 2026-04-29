#!/bin/bash

# =========================
# Record AgentA mapping topics
# =========================

BAG_DIR="$HOME/RosBag/agentA"

mkdir -p "${BAG_DIR}"

TIME_STR=$(date +"%Y%m%d_%H%M%S")
BAG_NAME="${BAG_DIR}/agentA_mapping_${TIME_STR}.bag"

echo "========================================"
echo "Start recording AgentA rosbag"
echo "BAG_NAME: ${BAG_NAME}"
echo "========================================"

rosbag record -O "${BAG_NAME}" \
    /tf \
    /tf_static \
    /agentA/camera_pose \
    /agentA/centroids \
    /agentA/global_map \
    /agentA/instance_map \
    /agentA/node_annotation \
    /agentA/path \
    /agentA/pred_image \
    /agentA/rgb_image \
    /maskrcnn/raw_mask \
    /maskrcnn/raw_label \
    /camera/odom_in_world_frame