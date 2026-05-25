export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export NCCL_P2P_LEVEL="${NCCL_P2P_LEVEL:-NVL}"

DATA_DIR="${DATA_DIR:-/data/physense_car_data/}"
MODEL_PATH="${MODEL_PATH:-./checkpoints/physense_transolver_car_walk/3_epochs/model_ep3_tangent_plane_final_mode-tangent_plane_lr-0.0025_sensorlr-0.0025_k-16_int-1_blend-0.5_seed1.pth}"
MASTER_PORT="${MASTER_PORT:-10071}"

torchrun --nproc_per_node 1 --master_port "$MASTER_PORT" ddp_main_partial_obs_eval_walk.py \
--cfd_model=physense_transolver_car_walk \
--data_dir "$DATA_DIR" \
--nb_epochs 3 \
--lr 0.0025 \
--sensor_lr 0.0025 \
--sensor_num 30 \
--seed 1 \
--projection_k 16 \
--projection_interval 1 \
--projection_blend 0.5 \
--run_tag tangent_plane_final \
--model_path "$MODEL_PATH"
