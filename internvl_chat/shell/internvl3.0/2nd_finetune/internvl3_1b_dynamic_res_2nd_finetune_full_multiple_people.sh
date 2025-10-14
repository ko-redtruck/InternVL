set -x

GPUS=${GPUS:-2}
BATCH_SIZE=${BATCH_SIZE:-128}
PER_DEVICE_BATCH_SIZE=${PER_DEVICE_BATCH_SIZE:-2}
GRADIENT_ACC=$((BATCH_SIZE / PER_DEVICE_BATCH_SIZE / GPUS))


export PYTHONPATH="${PYTHONPATH}:$(pwd)"
export MASTER_PORT=34229
export TF_CPP_MIN_LOG_LEVEL=3
export LAUNCHER=pytorch
export PYTHONUNBUFFERED=1

export WANDB_PROJECT="internvl-chat-finetune_multiple_people_big"
#export LD_LIBRARY_PATH="/usr/local/cuda/lib64:/usr/local/cuda-12.8/lib64:$LD_LIBRARY_PATH"
#export CUDA_HOME="/usr/local/cuda"

# DATASET_METADATA_PATH='/home/kketterer/Sidewalk-Ballet/dataset_output-multi-crop-v2/metadata.json'
# RUN_NAME='multiple_people_1_big_2_v2-mlp-32-high-lr'

DATASET_METADATA_PATH='/home/kketterer/Sidewalk-Ballet/dataset_output-single-person-v1/metadata.json'
RUN_NAME='single-person-v1-mlp-32-high-lr'
OUTPUT_DIR="work_dirs/internvl_chat_v3/internvl3_1b_dynamic_res_2nd_finetune_${RUN_NAME}"

MAX_PATCHES=1
if [ ! -d "$OUTPUT_DIR" ]; then
  mkdir -p "$OUTPUT_DIR"
fi

# number of gpus: 8
# batch size per gpu: 4
# gradient accumulation steps: 4
# total batch size: 128
# epoch: 1
# Force logging without buffering

torchrun \
  --nnodes=1 \
  --node_rank=0 \
  --master_addr=127.0.0.1 \
  --nproc_per_node=${GPUS} \
  --master_port=${MASTER_PORT} \
  internvl/train/internvl_chat_finetune.py \
  --model_name_or_path "OpenGVLab/InternVL3-1B" \
  --conv_style "internvl2_5" \
  --use_fast_tokenizer False \
  --output_dir ${OUTPUT_DIR} \
  --meta_path ${DATASET_METADATA_PATH} \
 --overwrite_output_dir True \
  --force_image_size 448 \
  --max_dynamic_patch ${MAX_PATCHES} \
  --down_sample_ratio 0.5 \
  --drop_path_rate 0.0 \
  --freeze_llm False \
  --freeze_mlp False \
  --freeze_backbone True \
  --vision_select_layer -1 \
  --dataloader_num_workers 4 \
  --bf16 True \
  --num_train_epochs 2 \
  --per_device_train_batch_size ${PER_DEVICE_BATCH_SIZE} \
  --gradient_accumulation_steps ${GRADIENT_ACC} \
  --evaluation_strategy "no" \
  --save_strategy "steps" \
  --save_steps 200 \
  --save_total_limit 5 \
  --learning_rate 2e-4 \
  --weight_decay 0.05 \
  --warmup_ratio 0.03 \
  --lr_scheduler_type "cosine" \
  --logging_steps 1 \
  --use_llm_lora 32 \
  --max_seq_length 4096 \
  --do_train True \
  --group_by_length True \
  --grad_checkpoint False \
  --dynamic_image_size True \
  --use_thumbnail False \
  --ps_version 'v2' \
  --deepspeed "zero_stage1_config.json" \
  --report_to "wandb" \
  --run_name "${RUN_NAME}" \
  2>&1 | tee "${OUTPUT_DIR}/training_log_${RUN_NAME}.txt"

# --grad_checkpoint True \  # Setting this to true causes the following exception for me: AssertionError: It is illegal to call Engine.step() inside no_sync context manager \
