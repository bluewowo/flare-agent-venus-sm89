import torch,ctypes
lib=ctypes.CDLL('./mx.so')
lib.pack.argtypes=[ctypes.c_void_p]*3+[ctypes.c_long,ctypes.c_void_p]
def pack(w):
 assert w.is_contiguous() and w.dtype==torch.bfloat16 and w.device.type=='cpu' and w.size(-1)%32==0
 q,s=[torch.empty((*w.shape[:-1],w.shape[-1]//k),dtype=torch.uint8) for k in (2,32)]
 near=torch.empty(s.numel(),dtype=torch.uint8)
 if lib.pack(w.data_ptr(),q.data_ptr(),s.data_ptr(),s.numel(),near.data_ptr()):raise ValueError('non-finite weight')
 idx=near.nonzero().flatten()
 if idx.numel():
  from ref import quantize_mxfp4_cuda
  for ix in idx.split(65536):
   a,b=quantize_mxfp4_cuda(w.view(-1,32)[ix].float().view(-1,1,32), torch.tensor([0,.5,1,1.5,2,3,4,6]))
   q.view(-1,16)[ix]=a.view(-1,16);s.view(-1)[ix]=b.flatten()
 return q,s
