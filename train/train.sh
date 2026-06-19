export NCCL_DEBUG=INFO
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export TORCH_NCCL_TRACE_BUFFER_SIZE=1048576
export NCCL_TIMEOUT=6000   # 10 минут

CUDA_VISIBLE_DEVICES=0,1,3,4 \
torchrun --nproc_per_node=4 train.py \
2>&1 | tee train_.log