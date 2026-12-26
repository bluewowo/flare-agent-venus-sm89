import sys,os
sys.path.insert(0,os.getcwd())
import bench
bench.url=bench.url.replace(":8076/",":"+os.getenv("PORT","8076")+"/")
s=('阅读归档并根据末尾问题输出编号。'*1+' red green blue yellow'*16384+'\n登记记录甲的编号是 CATS-73129，登记记录乙的编号是 BOWL-26518。\n')
for k,expect in [('甲','CATS-73129'),('乙','BOWL-26518')]:
 r=bench.chat(s+'只输出登记记录'+k+'的编号，不得添加解释。',48,seed=872)
 assert r['head'].strip()==expect
 print('PASS',k,'cached',r['cached'],'ttft',r['ttft'])
