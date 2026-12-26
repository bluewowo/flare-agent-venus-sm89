from lab import *
# Test the actual transform cubin with real matrix sizes, noncontiguous offsets
# and BF16 bit patterns, including rows entirely outside the compressible range.
import re
tag=sys.argv[2] if len(sys.argv)>2 else 'dualbase'
for rank_id in [0,1]:
 src=Path(f'tune/{tag}r{rank_id}.cu').read_text()
 def v(n):return list(map(int,re.search(n+r'\[NMAT\]=\{([0-9,]+)\}',src).group(1).split(',')))
 off,sz,ix,kk=[v(n) for n in ['offsets','tiles','indexes','widths']]
 mod=cuda(cu.cuModuleLoadData(Path(f'tune/{tag}r{rank_id}.cubin').read_bytes()))
 def fn(n):return cuda(cu.cuModuleGetFunction(mod,n.encode()))
 xf=fn('transform')
 buf=torch.empty((sum(sz)*4096,),device='cuda',dtype=torch.bfloat16)
 # Use mapping with noncontiguous addresses via a reserved CUDA virtual range.
 from cuda.bindings import runtime
 P=cu.CUmemAllocationProp()
 P.type=cu.CUmemAllocationType.CU_MEM_ALLOCATION_TYPE_PINNED
 P.location.type=cu.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
 P.location.id=0
 grain=cuda(cu.cuMemGetAllocationGranularity(P,cu.CUmemAllocationGranularity_flags.CU_MEM_ALLOC_GRANULARITY_MINIMUM))
 high=(max(o+t*8192 for o,t in zip(off,sz))+grain-1)//grain*grain
 start=int(cuda(cu.cuMemAddressReserve(high,grain,0,0)))
 spans=[]
 for o,t in sorted(zip(off,sz)):
  lo,hi=o//grain*grain,((o+t*8192+grain-1)//grain)*grain
  if spans and spans[-1][1]>=lo:spans[-1][1]=max(spans[-1][1],hi)
  else:spans.append([lo,hi])
 handles=[]
 for lo,hi in spans:
  h=cuda(cu.cuMemCreate(hi-lo,P,0));handles.append(h)
  cuda(cu.cuMemMap(start+lo,hi-lo,0,h,0))
  d=cu.CUmemAccessDesc();d.location=P.location;d.flags=cu.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READWRITE
  cuda(cu.cuMemSetAccess(start+lo,hi-lo,[d],1))
 def mode(n):
  for u in ([4+n,n] if n else [4]):go(xf,512,256,0,[ct.c_uint64(start),ct.c_uint(u)])
 pos=0;ws=[]
 for o,t in zip(off,sz):
  vec=buf[pos:pos+t*4096];pos+=t*4096
  vec.normal_(0,.015);vec[:1024].fill_(3.0);vec[10003::4735].fill_(-7.)
  ws.append(vec)
  cuda(cu.cuMemcpyDtoDAsync(start+o,vec.data_ptr(),t*8192,stream))
 torch.cuda.synchronize()
 default=refRank=rank
 for rep in [2,2,1,2,0,1,1,0]:
  mode(rep)
  if rep==2:
   for K,N in [(2560,8192),(2560,6656),(3072,2560)]:
    j=next(i for i in range(len(kk)) if kk[i]==K and sz[i]*4096==N*K)
    for m in range(9,17):
     k=locate(f'speculative{4 if m<=12 else 6}x3p{m}',lambda k,s:'TensorCoreGemvKernel' in s and list(k.grid)==[N//16,1,1] and [int.from_bytes(a.data,'little') for a in k.arguments[6:]]==[m,K,K,N,1065353216])
     old=origfn(k);x=torch.randn((m,K),device='cuda',dtype=torch.bfloat16)
     y=torch.empty((m,N),device='cuda',dtype=torch.bfloat16);z=torch.empty_like(y)
     args=[ct.create_string_buffer(a.data) for a in k.arguments]
     for a,t in [(0,x),(1,ws[j]),(2,ws[j]),(3,y)]:ct.c_uint64.from_buffer(args[a]).value=t.data_ptr()
     for a in (4,5):ct.c_uint64.from_buffer(args[a]).value=0
     launch(old,k.grid,k.block,k.shared,args)
     launch(fn(f'tc{K}'),k.grid,k.block,0,[ptr(x),ct.c_uint64(start+off[j]),ptr(z),ct.c_int(m),ct.c_uint(ix[j])])
     assert torch.equal(y.view(torch.int16),z.view(torch.int16)),(m,K,N,int((y!=z).sum()))
  elif not rep:
   check=torch.empty_like(buf);pos=0
   for o,t in zip(off,sz):
    cuda(cu.cuMemcpyDtoDAsync(check.data_ptr()+pos,start+o,t*8192,stream));pos+=t*8192
   assert torch.equal(buf.view(torch.int16),check.view(torch.int16))
   del check
  print('PASS',rank_id,rep,flush=True)
 torch.cuda.synchronize()
 for (lo,hi),h in zip(spans,handles):
  cuda(cu.cuMemUnmap(start+lo,hi-lo));cuda(cu.cuMemRelease(h))
 cuda(cu.cuMemAddressFree(start,high));cuda(cu.cuModuleUnload(mod));del buf,ws
