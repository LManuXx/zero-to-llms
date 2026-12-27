# Simula dos «nodos» de 2 procesos en una sola máquina | Simulate two 2-process "nodes" on a single machine
for nodo in 0 1; do
  torchrun --nnodes=2 --nproc_per_node=2 --node_rank=$nodo \
    --rdzv_backend=c10d --rdzv_endpoint=127.0.0.1:29500 --rdzv_id=prueba hola_dist.py &
done
wait
