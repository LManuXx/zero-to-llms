# Comprobar que todos los procesos se ven: el «hola mundo» de un clúster | Check that every process can see the others: the cluster "hello world"
import os, socket, torch, torch.distributed as dist
dist.init_process_group("nccl" if torch.cuda.is_available() else "gloo")
r, n = dist.get_rank(), dist.get_world_size()
x = torch.tensor([1.0]); dist.all_reduce(x)
print("rank %d/%d local_rank %s host %s sum=%d" % (r, n, os.environ["LOCAL_RANK"], socket.gethostname(), x.item()), flush=True)
dist.destroy_process_group()
