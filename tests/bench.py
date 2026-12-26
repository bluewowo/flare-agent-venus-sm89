import hashlib,os
import urllib.request as u,json,time,concurrent.futures as cf,base64,io,sys,random
from PIL import Image
url='http://127.0.0.1:'+os.environ.get('PORT','8076')+'/v1/chat/completions'
def chat(prompt,n=128,**args):
 d={'model':'Agent-Venus-125BA6B','messages':[{'role':'user','content':prompt}],'max_tokens':n,'stream':True,'stream_options':{'include_usage':True},'chat_template_kwargs':{'enable_thinking':False},'temperature':.7,'top_p':.8}
 d.update(args)
 start=time.monotonic();first=None;finish=None;usage={};content='';frags=0
 try:
  with u.urlopen(u.Request(url,json.dumps(d).encode(),{'Content-Type':'application/json'}),timeout=360) as r:
   for line in r:
    if not line.startswith(b'data: ') or b'[DONE]' in line:continue
    j=json.loads(line[6:]);usage=j.get('usage') or usage
    if "error" in j:raise RuntimeError(j["error"])
    for c in j.get('choices',[]):
     chunk=c.get('delta',{});s=chunk.get('content') or ''
     if s or chunk.get('reasoning_content') or chunk.get('reasoning'):
      if not first:first=time.monotonic()
      content+=s;frags+=1
     finish=c.get('finish_reason') or finish
 except u.HTTPError as e:print(e.code,e.read()[:280]);raise
 duration=time.monotonic()-start
 if first is None:print('empty',usage,finish);return {'out':0}
 ttft=first-start;p=usage.get('prompt_tokens',0);g=usage.get('completion_tokens',0)
 a=dict(digest=hashlib.sha256(content.encode()).hexdigest(),inp=p,out=g,cached=usage.get('prompt_tokens_details',{}).get('cached_tokens',0),ttft=round(ttft,3),elapsed=round(duration,3),input_over_ttft=round(p/ttft,1),decode=round((g-1)/max(.0001,duration-ttft),1),finish=finish,head=content[:65],end=content[-32:])
 print(json.dumps(a,ensure_ascii=False),flush=True)
 return a
if __name__=='__main__':
 img=Image.new("RGB",(512,512),(0,0,255));f=io.BytesIO();img.save(f,format='PNG')
 chat([dict(type='image_url',image_url={'url':'data:image/png;base64,'+base64.b64encode(f.getvalue()).decode()}),dict(type='text',text='What color is this image? Only give one English word.')],32)
 prompt='请用中文详细介绍气象卫星如何观察台风、监测云层移动并预测降水，包含具体工作原理和应用案例，写一篇两千字的文章。'
 chat(prompt,512)
 for i in [8192,32768]:
  chat(f'这是第{i}组无关资料，忽略以下样本，直接完成末尾的写作任务。\n'+(' red green blue yellow'*(i//4))+'\n'+prompt,512)
 t=time.monotonic()
 with cf.ThreadPoolExecutor(4) as pool:
  a=list(pool.map(lambda x:chat(x+'。'+prompt,384),['请分节描述','请按时间顺序','请按技术分类','请先简述历史']))
 print('aggregate',sum(r['out'] for r in a)/(time.monotonic()-t))
