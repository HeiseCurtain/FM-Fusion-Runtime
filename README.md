## Files Summary

- `run_my_data.sh`: 完整运行 RAM + GroundingDINO + SAM 的脚本
- `convert_fmfusion_prediction_to_coco.py`: 将 SAM 生成的 label 和 mask 转为 COCO 的训练格式，并分为训练和验证集
- `train_maskrcnn.py`: 训练 Mask R-CNN
- `run_maskrcnn.py`: 将训练好的 Mask R-CNN 用于推理，生成新的 label 和 mask
- `export_onnx_from_maskrcnn_light.py`: 将 `.pth` 转为机载端能使用的 ONNX
- `odom_imu_to_camera.py`: 将采集的飞机坐标系下的位置姿态数据实时转为相机坐标系
- `synchronized_frame_executor.py`: 同步需要处理的 RGB、Depth、Pose 数据，并丢弃来不及处理的数据
- `online_maskrcnn_onnx_node.py`: 在线实时推理的脚本，生成推理数据
- `online_maskrcnn_onnx_no_ceiling_node.py`: 在线实时推理脚本，但去除了一些墙和地板特征，以提高实时性
- `OnlineMappingNode.cpp`: 参考离线的 MappingNode.cpp 文件，实时使用推理数据生成语义地图