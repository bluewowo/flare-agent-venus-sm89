import os
import json,time,urllib.request as u,concurrent.futures as cf
base='http://127.0.0.1:'+os.environ.get('PORT','8076')+'/v1/'
m=json.load(u.urlopen(base+'models',timeout=5))['data'][0]
print(m['id'],m.get('max_model_len'),m.get('flare',{}).get('max_concurrency'),flush=True)
assert m['id']=='Agent-Venus-125BA6B' and m['max_model_len']==262144
assert m['flare']['max_concurrency']==8 and m['flare']['prefill_chunk_size']==4096
def chat(text,**kw):
 payload=dict(model=m['id'],messages=[dict(role='user',content=text)],max_tokens=512,temperature=.7,top_p=.8,chat_template_kwargs={'enable_thinking':False})
 payload.update(kw);start=time.monotonic()
 req=u.Request(base+'chat/completions',json.dumps(payload).encode(),{'Content-Type':'application/json'})
 data=json.load(u.urlopen(req,timeout=180))
 choice=data['choices'][0];msg=choice['message'];content=(msg.get('content') or '').strip();calls=msg.get('tool_calls') or []
 print(round(time.monotonic()-start,3),choice['finish_reason'],data.get('usage',{}).get('completion_tokens'),content[:100],len(calls),flush=True)
 assert choice['finish_reason']!='length'
 return content,calls
def add(i):
 a,b=31+i,12+i
 s,_=chat(f'Calculate {a} + {b}. Reply with only the digits of the sum.')
 return s==str(a+b)
assert add(0)
assert add(0), "full-prefix resume generated an incorrect result"
with cf.ThreadPoolExecutor(4) as pool:assert all(list(pool.map(add,range(1,5))))
tool=dict(type='function',function=dict(name='get_weather',description='Get the weather in a city',parameters=dict(type='object',properties={'city':dict(type='string')},required=['city'])))
_,calls=chat('Call get_weather for Paris. Use Paris as the city name.',tools=[tool])
assert calls and calls[0]['function']['name']=='get_weather' and json.loads(calls[0]['function']['arguments'])['city']=='Paris'
print('PASS single, four concurrent, JSON tool call')
