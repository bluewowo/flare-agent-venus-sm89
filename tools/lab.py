from inspectcore import *
from cuda.bindings import driver as cu
import torch,ctypes as ct,subprocess
def cuda(ret):
 assert ret[0]==cu.CUresult.CUDA_SUCCESS,ret
 return ret[1] if len(ret)>1 else None
torch.manual_seed(72)
torch.cuda.init()
torch.ones(1,device="cuda")
stream=cu.CUstream(torch.cuda.current_stream().cuda_stream)
def load(b,s):
 md=cuda(cu.cuModuleLoadData(b))
 return cuda(cu.cuModuleGetFunction(md,s.encode()))
def go(f,grid,block,sh,args):
 a=(ct.c_void_p*len(args))(*[ct.addressof(o) for o in args])
 cuda(cu.cuLaunchKernel(f,grid,1,1,block,1,1,sh,stream,ct.addressof(a),0))
def ptr(t):return ct.c_uint64(t.data_ptr())
def timer(fn):
 for i in range(4):fn()
 a,b=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
 a.record()
 for i in range(50):fn()
 b.record();b.synchronize()
 return round(a.elapsed_time(b)*20,2)
def launch(f,grid,block,sh,args):
 a=(ct.c_void_p*len(args))(*[ct.addressof(o) for o in args])
 cuda(cu.cuLaunchKernel(f,*grid,*block,sh,stream,ct.addressof(a),0))
def bench_gpu(fn,count=48):
 stream0=torch.cuda.Stream()
 ev=[torch.cuda.Event(enable_timing=True) for i in range(9)]
 stream0.wait_stream(torch.cuda.current_stream())
 with torch.cuda.stream(stream0):
  global stream
  old=stream
  stream=cu.CUstream(stream0.cuda_stream)
  for i in range(3):fn(i)
  g=torch.cuda.CUDAGraph()
  with torch.cuda.graph(g,stream=stream0):
   for i in range(count):fn(i)
  g.replay()
  ev[0].record()
  for e in ev[1:]:
   for _ in range(5):g.replay()
   e.record()
  ev[-1].synchronize()
  stream=old
 return round(sorted(a.elapsed_time(b)*200/count for a,b in zip(ev,ev[1:]))[3],3)
def origfn(k):
 f=rank.functions[k.function];md=next(d for d in rank.modules if d.name==f.module)
 return load(readres(md.cubin),f.symbol)
def locate(gname,test):
 for g in rank.graphs:
  if g.name!=gname:continue
  for n in nodes(g):
   if n.HasField("kernel") and test(n.kernel,rank.functions[n.kernel.function].symbol):return n.kernel
 raise ValueError(gname)
