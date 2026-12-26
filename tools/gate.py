from lab import *
from b12x.gemm.hyperconnection_gate._kernel import projection_gate
import triton
k=locate('speculative4x3p12',lambda k,s:s=='projection_gate')
old=origfn(k)
dt=dict(device='cuda',dtype=torch.bfloat16)
H=2560;R=320;S=4
w=torch.randn((48,H*S,R),**dt)*.04
for m in [3,12,1]:
 x=torch.randn((m,R),**dt)
 z=torch.randn((m,H*S),**dt)
 y=torch.empty((m,H),**dt)
 b=torch.empty_like(y)
 def run(f,bh,warps,sh,out,i):
  launch(f,(1,H//bh,1),(warps*32,1,1),sh,[ptr(x),ptr(w[i]),ptr(z),ptr(out),ct.c_int(m),ct.c_uint64(0),ct.c_uint64(0)])
 orig=lambda i:run(old,32,4,40960,y,i)
 print('orig',m,bench_gpu(orig))
 for bh,warps,stages in [(16,2,3)]:
  q=projection_gate.warmup(*([torch.bfloat16]*4),m,H=H,S=S,R=R,BM=16,BH=bh,BK=64,num_warps=warps,num_stages=stages,grid=(1,H//bh))
  cub=q.asm['cubin'];f=load(cub,q.name)
  new=lambda i:run(f,bh,warps,q.metadata.shared,b,i)
  bad=0
  for i in range(10):
   orig(i);new(i);bad+=int((b!=y).sum())
  print('gate',m,bh,warps,q.metadata.shared,q.name,bench_gpu(new),'diff',bad)
  assert bad==0 and torch.isfinite(b).all() and q.metadata.shared==20480
  Path(f'tune/gate{bh}w{warps}.cubin').write_bytes(cub)
