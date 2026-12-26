import hashlib,os
from pathlib import Path
q=Path(os.environ['Q'])
s=Path('ckpt/chat_template.jinja').read_bytes()
for text in [b'{%- generation %}',b'{%- endgeneration %}']:
 assert s.count(text)==1
 s=s.replace(text,b'')
for text in [b'{%- set ns = namespace(multi_step_tool=',b'{%- endfor %}\n{%- if add_generation_prompt %}']:
 assert s.count(text)==1
 s=s.replace(text,b'{%- mark -%}'+text)
digest=hashlib.sha256(s).hexdigest()
from hyperflare_recipes.recipes.qwen38.bootstrap import _qwen4_template_asset
from transformers.utils.chat_template_utils import _compile_jinja_template
src=Path('ckpt/chat_template.jinja').read_text()
out=_qwen4_template_asset(src.encode())['text']
assert out.encode()==s and out.count('{%- mark -%}')==2
a,b=map(_compile_jinja_template,[src,out.replace('{%- mark -%}','')])
tool=dict(type='function',function=dict(name='city',description='look up city',parameters=dict(type='object',properties={'name':dict(type='string')})))
cases=0
for sys in ([],[dict(role='system',content='测试')]):
 for use_tool in (False,True):
  msgs=sys+[dict(role='user',content='天气？')]
  if use_tool:msgs+=[dict(role='assistant',content='',tool_calls=[dict(type='function',function=dict(name='city',arguments=dict(name='北京')))]),dict(role='tool',content='晴')]
  for e in ('low','medium','xhigh'):
   for enabled in (True,False):
    kw=dict(messages=msgs,tools=[tool] if use_tool else [],add_generation_prompt=True,reasoning_effort=e,enable_thinking=enabled)
    assert a.render(**kw)==b.render(**kw);cases+=1
print('PASS',cases,'cases',digest)
