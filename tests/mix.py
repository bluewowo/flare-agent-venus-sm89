import os,sys,concurrent.futures as cf
sys.path.insert(0,os.getcwd())
import bench
bench.url=bench.url.replace(':8076/',':'+os.getenv('PORT','8076')+'/')
def work(i):
 r=bench.chat(f'Batch ID Z{i}. Add {i} and 234. Reply with just the digits of the sum.',32,seed=145+i)
 assert r.get('head','').strip()==str(i+234) and r.get('finish')=='stop',(i,r)
 return (r['cached'],r['inp'])
with cf.ThreadPoolExecutor(8) as pool:
 ids=set()
 for b,items in enumerate([range(101,109),range(101,109),range(105,113),[112],range(101,105),range(112,118),range(109,117),range(110,115),[117,118,119],range(107,114),range(101,109)]):
  batch=list(items);values=list(pool.map(work,batch))
  hits=[i for i,(cached,total) in zip(batch,values) if total==cached]
  print('GROUP',b,len(batch),len(hits),flush=True)
  if b<=2:assert set(hits)==set(batch)&ids,(b,values)
  ids.update(batch)
print('MIX PASS')
