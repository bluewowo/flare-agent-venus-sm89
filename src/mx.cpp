#include <cmath>
#include <cstdint>
#include <cstring>
static inline float val(int x){uint32_t bits=uint32_t(x)<<16;float y;memcpy(&y,&bits,4);return y;}
extern "C" int pack(const uint16_t* w,uint8_t* out,uint8_t* sc,long n,uint8_t* near){
 int bad=0;
 #pragma omp parallel for reduction(|:bad)
 for(long i=0;i<n;i++){
  const uint16_t *p=w+i*32;
  int m=0;
  #pragma omp simd reduction(max:m)
  for(int j=0;j<32;j++){int x=p[j]&32767;m=m>x?m:x;}
  if(m>=32640){bad=1;continue;}
  // amax in (3*2^h,6*2^h] => h. Normalize subnormals separately.
  int hi=m?((m>>7)-129+((m&127)>64)):0;
  if(hi< -127)hi=-127;
  int lo=hi>-127?hi-1:hi;
  float scale=std::ldexp(1.f,hi),inv=std::ldexp(1.f,-hi);
  int code[2][32];float err[2]={0,0};
  for(int t=0;t<2;t++){
    float k=t&&lo<hi?inv*2:inv,s=t&&lo<hi?scale*.5f:scale,loss=0;
    #pragma omp simd reduction(+:loss)
    for(int j=0;j<32;j++){
      float u=val(p[j]&32767),a=u*k;
      int c=(a>.25f)+(a>=.75f)+(a>1.25f)+(a>=1.75f)+(a>2.5f)+(a>=3.5f)+(a>5.f);
      float v=c<=4?c*.5f:c==5?3.f:c==6?4.f:6.f;
      code[t][j]=c|((p[j]>32768)?8:0);
      float d=u-v*s;loss+=d*d;
    }
    err[t]=loss;
  }
  near[i]=m&&fabsf(err[1]-err[0])<=1e-5f*err[0];int b=err[1]<err[0];sc[i]=(b?lo:hi)+127;
  for(int j=0;j<16;j++)out[i*16+j]=code[b][2*j]|code[b][2*j+1]<<4;
 }
 return bad;
}
