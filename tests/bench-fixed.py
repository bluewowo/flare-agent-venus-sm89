from bench68 import u,base,run,code
# Hold all requests open past initial batch ramp-up, counting only simultaneous rows.
from collections import Counter
def count(n):
 r={}
 for l in u.urlopen(base+'/metrics').read().decode().splitlines():
  if ('{batch="'+str(n)+'",width="3"}') in l and l.startswith('flare_speculative_'):
   r[l.split('{')[0][18:]]=float(l.split()[-1])
 return Counter(r)
for n in [6,8]:
 names=[f'Index {j+n*10}. List the integers from 1 to 1000 in order, each on one line. Do not skip numbers.' for j in range(n)]
 pre=count(n)
 run('fixed'+str(n),names,640)
 print('COUNTER',n,dict(count(n)-pre))
for n in [6,8]:
 pre=count(n)
 run('code'+str(n),[f'Run {n}-{i}. '+code for i in range(n)],512)
 print('COUNTER',n,dict(count(n)-pre))
print('PARALLEL PASS')
