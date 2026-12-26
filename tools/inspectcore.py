from pathlib import Path
import sys,os,json,struct,collections
from proto import decompress_zstd,load_proto_modules
c,rt=load_proto_modules(Path('src/inference/helios/proto'))
orig_dir=Path(Path(sys.argv[1]).read_text().strip()).parent
with (orig_dir/'model.safetensors').open('rb') as f:
 h=json.loads(f.read(int.from_bytes(f.read(8),'little')));tail=f.read()
def read(k):
 a,b=h[k]['data_offsets'];return tail[a:b]
m=c.ProtectedCore.FromString(read('flare.manifest'))
loca={x.payload_id:x for x in c.LocationSet.FromString(read('flare.locations')).locations}
rank=c.RankBody.FromString(m.ranks[0].body)
def readres(id):
 r=rank.resources[id];l=loca[r.stored.payload_id]
 with (orig_dir/l.file).open('rb') as f:
  d=json.loads(f.read(int.from_bytes(f.read(8),'little')))
  f.seek(d[l.tensor]['data_offsets'][0]+r.stored.offset,1)
  return decompress_zstd(f.read(r.stored.nbytes),r.decoded_nbytes)
if __name__=='__main__':
 print('graphs',[g.name for g in rank.graphs][:18])
 for i,fn in enumerate(rank.functions):
  if 'recurrentprefill' in fn.symbol.lower():print(i,fn.symbol)
 print('fields',[d[0].name for d in rank.graphs[0].ListFields()])
def nodes(g):
 raw=readres(g.resource)
 off=0
 for _ in range(g.node_count):
  sz=int.from_bytes(raw[off:off+4],'little');off+=4
  n=rt.Node.FromString(raw[off:off+sz]);off+=sz
  yield n
if __name__=='__main__':
 for g in rank.graphs:
  if g.name in ('prefill2048','speculative1x3p3'):
   ns=list(nodes(g))
   print(g.name,g.node_count,g.edge_count)
   names=collections.Counter((n.kernel.function,rank.functions[n.kernel.function].symbol.split('_object_at')[0][-43:]) for n in ns if n.HasField("kernel"))
   print([(v,i,k) for (i,k),v in names.most_common(14)])
   if g.name.startswith('spec'):print('last',[(n.kernel.function,rank.functions[n.kernel.function].symbol.split('_object_at')[0][-25:]) for n in ns[-20:] if n.HasField('kernel')])
