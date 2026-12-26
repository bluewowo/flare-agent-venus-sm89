import os,sys,io,base64,subprocess,concurrent.futures as cf
sys.path.insert(0,os.getcwd())
from PIL import Image
import bench
port=os.environ.get('PORT','8076')
bench.url=bench.url.replace(':8076/',':'+port+'/')
def answer(item):
 i,n=item
 needle='SYRUP-'+str(328512+i)
 prompt=('Archive '+str(i)+'\n'+' apple lemon rain pear'*(n//4)+'\nThe exact parcel ID is '+needle+'.\n'+' sky wave cloud train'*(n//4)+'\nOutput only the exact parcel ID from the archive. No explanation.')
 r=bench.chat(prompt,48,seed=890+i)
 assert r['head'].strip()==needle,r
for j in (0,1):
 answer((j,8192))
 with cf.ThreadPoolExecutor(4) as pool:
  list(pool.map(answer,[(j*4+k,1024+k*4) for k in range(10,14)]))
 answer((j+30,2048))
 im=Image.new('RGB',(512,512),'blue' if j==0 else 'red')
 buf=io.BytesIO();im.save(buf,format='PNG')
 r=bench.chat([dict(type='image_url',image_url={'url':'data:image/png;base64,'+base64.b64encode(buf.getvalue()).decode()}),dict(type='text',text='What color is this image? One English word only.')],24)
 assert ('blue' if j==0 else 'red') in r['head'].lower()
 print('PASS turn',j)
src=open('smoke.py').read().replace(':8076/',':'+port+'/')
exec(compile(src,'smoke.py','exec'))
