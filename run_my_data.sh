#!/bin/bash

# 将子目录 segment_anything 也加入路径并放在优先级最前面，这能解决重名干扰
export PYTHONPATH="${PWD}/grounded_sam/Grounded-Segment-Anything/segment_anything:${PWD}/grounded_sam/Grounded-Segment-Anything:${PYTHONPATH}"

# 国内必备：告诉 transformers 把下载链接劫持到镜像站（比如 HF-Mirror）
export HF_ENDPOINT=https://hf-mirror.com

RAM_PTH="$(pwd)/grounded_sam/Grounded-Segment-Anything/ram_swin_large_14m.pth"
GROUND_DINO_PTH="$(pwd)/grounded_sam/Grounded-Segment-Anything/groundingdino_swint_ogc.pth"
SAM_PTH="$(pwd)/grounded_sam/Grounded-Segment-Anything/sam_vit_h_4b8939.pth"
CONFIG_FILE="$(pwd)/grounded_sam/Grounded-Segment-Anything/GroundingDINO/groundingdino/config/GroundingDINO_SwinT_OGC.py"
DATA_FOLDER="$(pwd)/data/SgSlam/scans/my_data_2"

CATEGORIES_FILE="$(pwd)/grounded_sam/Grounded-Segment-Anything/categories_new.json"

python grounded_sam/Grounded-Segment-Anything/run_single_folder.py \
    --config ${CONFIG_FILE} \
    --ram_checkpoint ${RAM_PTH} \
    --grounded_checkpoint ${GROUND_DINO_PTH} \
    --sam_checkpoint ${SAM_PTH} \
    --input_folder "${DATA_FOLDER}" \
    --categories "${CATEGORIES_FILE}" \
    --run_sam \
    --save_viz