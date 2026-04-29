
**Files Summary**
run_my_data.sh : 完整运行 RAM + GroundingDINO + SAM 的脚本
convert_fmfusion_prediction_to_coco.py : 将 SAM 生成的 label 和 mask 转为 coco 的训练格式，并分为训练和验证集
train_maskrcnn.py : 训练 maskrcnn
run_maskrcnn.py : 将训练好的 maskrcnn 用于推理，生成新的 label 和 mask 
export_onnx_from_maskrcnn_light.py : 将 pth 转为 机载端能使用的 onnx
odom_imu_to_camera.py : 将采集的 飞机 坐标系下的位置姿态数据，实时转为 相机坐标系
synchronized_frame_executor.py : 同步需要处理的 RGB Depth Pose 数据，并丢弃来不及处理的数据
online_maskrcnn_onnx_node.py : 在线实时推理的脚本，生成推理的数据
online_maskrcnn_onnx_no_ceiling_node.py : 在线实时推理的脚本，但是除去了一些墙和地板特征，生成推理的数据，提高实时性
OnlineMappingNode.cpp : 将推理的数据生成语义地图


