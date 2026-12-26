from pathlib import Path as P
import time,os,struct,json,math,gc,fcntl,shutil
from quant import torch,pack
from safetensors.torch import load_file,save_file
from ref import quantize_mxfp4_cuda
lock=open('convert.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
src=P(os.environ['SRC']);dst=P('ckpt');work=P('work')
sizes=json.load(open('shards.json'));wm=json.load(open('src-index.json'))['weight_map'];schema=json.load(open('schema.json'))
keys={f:set(k for k,v in wm.items() if v==f) for f in sizes}
ple={f for f in sizes if any('.ngram_embedding.shard_' in k for k in keys[f])}
assert len(ple)==128 and all(len(keys[f])==1 for f in ple)
def log(*v):print(time.strftime('%T'),*v,flush=True)
def read(f):
 with open(f,'rb') as h:d=json.loads(h.read(struct.unpack('<Q',h.read(8))[0]))
 d.pop('__metadata__',None);return d
def check(d):
 for k,v in d.items():
  dtype,shape=schema[k]
  assert v['dtype'] in (dtype if isinstance(dtype,list) else [dtype]) and all(a is None or a==b for a,b in zip(shape,v['shape'],strict=True)),(k,shape,dtype,v)
def save(f,d):
 p=dst/(f+'.part')
 save_file(d,str(p),metadata={'format':'pt'})
 h=read(p);check(h);assert set(h)==set(d)
 os.replace(p,dst/f)
def process(f):
 p=work/f
 if not p.exists():
  shutil.copyfile(src/f,str(p)+'.part')
  assert os.stat(str(p)+'.part').st_size==sizes[f]
  os.replace(str(p)+'.part',p)
 t=load_file(str(p))
 assert set(t)==keys[f]
 if f in ple:
  a,b=torch.aminmax(next(iter(t.values())))
  mx=max(-float(a),float(b));assert math.isfinite(mx) and mx>0
  (work/(f+'.max')).write_text(str(mx));return
 d={}
 for k,w in t.items():
  if '.experts.' not in k:
   d[k]=w;continue
  pre,proj=k.rsplit('.',1)
  gu=proj=='gate_up_proj'
  assert list(w.shape)==([512,1280,2560] if gu else [512,2560,640]) and (gu or proj=='down_proj')
  q,s=pack(w)
  # Check real routed weights, both endpoints and middle expert.
  for ix in (0,255,511):
   a,b=quantize_mxfp4_cuda(w[ix:ix+1].float(),torch.tensor([0.,.5,1.,1.5,2.,3.,4.,6.]))
   assert torch.equal(a[0],q[ix]) and torch.equal(b[0],s[ix]),(k,ix,(b[0]!=s[ix]).sum().item())
  for e in range(512):
   for name,sl in ([('gate_proj',slice(0,640)),('up_proj',slice(640,None))] if gu else [('down_proj',slice(None))]):
    base=f'{pre}.{e}.{name}.weight';d[base]=q[e,sl];d[base+'_scale']=s[e,sl]
 save(f,d);p.unlink()
def convert_ple():
 scale=torch.tensor([max(float((work/(f+'.max')).read_text()) for f in ple)/448],dtype=torch.float32)
 b=scale.bfloat16()
 if b.float()<scale:b=torch.nextafter(b,torch.full_like(b,float('inf')))
 log('PLE scale',float(b))
 for f in sorted(ple):
  if not (dst/f).exists():
   p=work/f
   k=next(iter(keys[f]));w=load_file(str(p))[k]
   q=torch.empty(w.shape,dtype=torch.float8_e4m3fn)
   for i in range(0,len(w),131072):
    sl=slice(i,i+131072);q[sl]=(w[sl].float()/b.float()).to(q.dtype)
   d={k:q}
   if '.shard_0.' in k:d[k.split('.shard_')[0]+'.weight_scale']=b
   save(f,d);del w,q,d;p.unlink();log('PLE',f)
def finish():
 out={};total=0
 for f in sizes:
  h=read(dst/f);check(h)
  for k,v in h.items():
   assert k not in out;out[k]=f;a,b=v['data_offsets'];total+=b-a
 assert set(out)==set(schema)
 p=dst/'model.safetensors.index.json';tmp=p.with_suffix('.tmp')
 tmp.write_text(json.dumps(dict(metadata=dict(total_size=total),weight_map=out),indent=2));tmp.replace(p)
 log('indexed',len(out),total)
 from hyperflare_recipes.recipes.qwen38.checkpoint import inspect_qwen38_checkpoint
 m=inspect_qwen38_checkpoint(dst.resolve());log('validated',len(m.tensors))
todo={f for f in sizes if not (dst/f).exists() and not (f in ple and (work/(f+'.max')).exists())}
while todo:
 ready=sorted(f for f in todo if (src/f).is_file() and (src/f).stat().st_size==sizes[f])
 if not ready:raise RuntimeError('missing or incomplete shards: '+str(todo))
 for f in ready:
  process(f);todo.remove(f);gc.collect();log(f,'scanned' if f in ple else 'packed',len(todo),'left')
convert_ple();finish()
