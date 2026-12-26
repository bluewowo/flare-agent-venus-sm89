"""Check the actual eight streams in addition to advertised capacity."""
from concurrent.futures import ThreadPoolExecutor
import sys,os,time,json,threading,urllib.request as u
sys.path.insert(0,os.getcwd())
import bench,hashlib
port=os.environ.get('PORT','8076')
base='http://127.0.0.1:'+port
bench.url=base+'/v1/chat/completions'
d=json.load(u.urlopen(base+'/v1/models',timeout=6))['data'][0]
print('MODEL',d['id'],d['max_model_len'],d['flare']['max_concurrency'],d['flare']['prefill_chunk_size'])
assert d['id']=='Agent-Venus-125BA6B' and d['flare']['max_concurrency']==8 and d['flare']['prefill_chunk_size']==4096
def metrics():
 out={}
 for line in u.urlopen(base+'/metrics',timeout=3).read().decode().splitlines():
  if line.startswith('flare_'):
   key=line[6:].split('{')[0].split()[0]
   out[key]=out.get(key,0)+float(line.split()[-1])
 return out
def run(name,ps,limit):
 n=len(ps);start=threading.Barrier(n+1,timeout=10)
 def request(i):
  start.wait()
  before=time.monotonic()
  r=bench.chat(ps[i],limit,seed=311+i)
  assert r.get('finish') in ('stop','length') and r['out']>0,(i,r)
  return before+r['ttft'],time.monotonic(),r['out'],r['cached'],r['digest']
 a=metrics();samples=[]
 assert a['active_requests']==a['pending_requests']==0
 with ThreadPoolExecutor(n) as q:
  fs=[q.submit(request,i) for i in range(n)]
  t=time.monotonic();start.wait()
  while not all(f.done() for f in fs):
   m=metrics()
   samples.append([time.monotonic()-t,m['active_requests'],m['pending_requests']])
   time.sleep(.08)
  ts=[f.result() for f in fs]
 b=metrics();ends=[j[1] for j in ts];last=max(j[0] for j in ts);span=min(ends)-last
 total=sum(j[2] for j in ts);secs=max(ends)-t
 delta=lambda k:b.get(k,0)-a.get(k,0)
 rounds=delta('speculative_rounds_total')
 out=dict(group=name,n=n,peak_active=int(max(s[1] for s in samples)),peak_queue=int(max(s[2] for s in samples)),full_samples=sum(s[1]==n and s[2]==0 for s in samples),overlap_sec=round(span,3),last_ttft=round(last-t,3),tokens=total,cached=sum(j[3] for j in ts),total_wall_s=round(secs,3),tok_s=round(total/secs,1),round_ms=round(delta('speculative_gpu_nanoseconds_total')/max(rounds,1)/1e6,3),failed=delta('requests_failed_total'),rounds=rounds,emit=round(delta('speculative_emitted_tokens_total')/max(rounds,1),3),accepted=round(delta('speculative_accepted_drafts_total')/max(1,delta('speculative_offered_drafts_total')),3))
 print('DIGEST',name,[j[4] for j in ts])
 print('BATCH',json.dumps(out),flush=True)
 assert not out['failed'] and (not name.startswith('fixed') or (span>0.15 and out['peak_active']==n and out['full_samples']>=2)),out
zh='请用中文详细介绍气象卫星如何观察台风、监测云层移动并预测降水，包含具体工作原理和应用案例，写一篇两千字的文章。'
ps=[p+'。'+zh for p in ['请分节描述','请按时间顺序','请按技术分类','请先简述历史','请结合气象预报实践','请结合海面观测','请为大一学生撰写','请按观测流程组织文章']]

code='Implement a complete thread-safe bounded priority queue in Python with retries, a small CLI, and a thorough unittest suite. Include extensive docstrings. Start with code.'
if __name__=='__main__':
 for n in (6,8):
  group=[p+f' 题号 {n}{i}，请详细展开。' for i,p in enumerate(ps[:n])]
  run('cold'+str(n),group,512)
  run('hot'+str(n),group,512)
  run('fixed'+str(n),[f'Index {j+n*10}. List the integers from 1 to 1000 in order, each on one line. Do not skip numbers.' for j in range(n)],640)
  run('code'+str(n),[f'Run {n}-{i}. '+code for i in range(n)],512)
 print('PARALLEL PASS')
