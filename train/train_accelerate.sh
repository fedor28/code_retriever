export NCCL_DEBUG=INFO
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export TORCH_NCCL_TRACE_BUFFER_SIZE=1048576
export NCCL_P2P_DISABLE=1
export NCCL_IB_DISABLE=1
export NCCL_TIMEOUT=6000

CUDA_VISIBLE_DEVICES=0,3 \
accelerate launch \
  --num_processes 2 \
  train.py \
2>&1 | tee train_accelerate_2.log
