import sys
import inspectcore
from inspectcore import *
assert sorted(r.rank for r in m.ranks)==[0,1]
for sr in m.ranks:
 checked=set()
 rank=c.RankBody.FromString(sr.body)
 inspectcore.rank=rank
 names={g.name for g in rank.graphs}
 assert {'speculative1x3p3','speculative4x3p12','speculative6x3p18','speculative8x3p24','resume6','resume8'}<=names,sorted(names)
 print('rank',sr.rank,len(names),'graphs')
 for g in rank.graphs:
  if g.name not in ('speculative1x3p3','speculative4x3p12','speculative8x3p24','resume8','prefill4096') and not g.name.startswith(('speculative6x','speculative8x','resume6')):continue
  stats=collections.Counter()
  mode=[]
  for n in nodes(g):
   if not n.HasField('kernel'):continue
   k=n.kernel;f=rank.functions[k.function]
   if f.symbol=='transform' and f.module=='venusb16':mode.append(int.from_bytes(k.arguments[1].data,'little'))
   if f.module=='venusb16' or f.module in ('venusgate','venuswidegate'):stats[f.symbol]+=1
   if 'OneshotLaunch' in f.symbol:stats[('comm',k.grid[0],k.block[0])]+=1
  print(g.name,mode,stats)
  if g.name.startswith(('speculative6x3p','speculative8x3p')):
   p=int(g.name.split('p')[-1])
   assert stats[('comm',16,256)]==96,(sr.rank,g.name,stats)
   assert stats['projection_gate']==104
   checked.add(g.name)
   packed=p<=16
   assert mode==([6,2] if packed else [4])
   assert stats['tc2560']+stats['tc3072']==(86 if packed else 0)
  if g.name.startswith(('resume','prefill')):
   assert mode==[4] and stats['tc2560']==stats['tc3072']==stats['projection_gate']==0
  if g.name=='speculative4x3p12':
   assert mode==[6,2] and stats['tc2560']+stats['tc3072']==86 and stats[('comm',16,256)]==96
  if g.name=='speculative1x3p3':
   assert mode==[5,1] and stats['projection_gate']==104
 assert len(checked)==20, checked
print('GRAPH PASS')
