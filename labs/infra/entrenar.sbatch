#!/bin/bash
#SBATCH --job-name=preentreno
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=96
#SBATCH --time=48:00:00
#SBATCH --exclusive
#SBATCH --requeue
#SBATCH --output=logs/%x-%j.out

# El primer nodo de la reserva hace de punto de encuentro | The first node of the allocation acts as the rendezvous point
export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
export MASTER_PORT=29500
export NCCL_DEBUG=WARN

# Una tarea por nodo; torchrun lanza 8 procesos en cada uno | One task per node; torchrun launches 8 processes on each
srun torchrun \
  --nnodes="$SLURM_NNODES" --nproc_per_node=8 \
  --rdzv_id="$SLURM_JOB_ID" --rdzv_backend=c10d --rdzv_endpoint="$MASTER_ADDR:$MASTER_PORT" \
  train.py --config config.toml --resume-from latest
