export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export NCCL_P2P_LEVEL="${NCCL_P2P_LEVEL:-NVL}"

DATA_DIR="${DATA_DIR:-/data/physense_car_data/}"
BASE_MODEL_PATH="${BASE_MODEL_PATH:-./checkpoints/physense_transolver_car_base.pth}"
MASTER_PORT="${MASTER_PORT:-10083}"

torchrun --nproc_per_node 1 --master_port "$MASTER_PORT" ddp_main_partial_obs_walk.py \
--cfd_model=physense_transolver_car_walk \
--base_model_path "$BASE_MODEL_PATH" \
--data_dir "$DATA_DIR" \
--nb_epochs 3 \
--lr 0.0025 \
--sensor_lr 0.0025 \
--sensor_num 30 \
--seed 1 \
--projection_k 16 \
--projection_interval 1 \
--projection_blend 0.5 \
--run_tag tangent_plane_final
