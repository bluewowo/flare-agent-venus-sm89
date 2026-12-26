#include <cuda_bf16.h>
// Each lane holds 16 BF16. The fourth word in each group of four can
// be reconstructed if all high exponent nibbles are 0x7. Otherwise
// preserve the original words, even when every lane is exceptional.
__device__ unsigned marks[MARKS];
__device__ unsigned packed[512]={};
constexpr unsigned mask=0x78007800u,hi=0x38003800u;
__device__ __forceinline__ uint4 restore(const unsigned* p, unsigned flag){
 unsigned a=__ldcs(p),b=__ldcs(p+32),c=__ldcs(p+64);
 if(flag & (1u<<(threadIdx.x&31))) return make_uint4(a,b,c,__ldcs(p+96));
 unsigned d=((a&mask)>>11)|((b&mask)>>7)|((c&0x38003800u)>>3)|((c&0x40004000u)<<1)|hi;
 return make_uint4((a&~mask)|hi,(b&~mask)|hi,(c&~mask)|hi,d);
}
// One warp owns an 8 x 64 tile. Each of the eight 128-byte segments is a plane.
// The two halves must both be read before any store, in either direction.
template<int K> __device__ __forceinline__ uint4 get4(const unsigned* p,unsigned flag){
 unsigned a=__ldcs(p),b=__ldcs(p+K/2),c=__ldcs(p+K);
 if(flag & (1u<<(threadIdx.x&31)))return make_uint4(a,b,c,__ldcs(p+3*K/2));
 unsigned d=((a&mask)>>11)|((b&mask)>>7)|((c&hi)>>3)|((c&0x40004000u)<<1)|hi;
 return make_uint4((a&~mask)|hi,(b&~mask)|hi,(c&~mask)|hi,d);
}
template<int K> __device__ __forceinline__ void permute(uint4* w,unsigned* flags,unsigned tile,bool rev){
 unsigned l=threadIdx.x&31,firstrow=(tile/(K/64))*8,col=(tile%(K/64))*8;
 unsigned row=firstrow+l/4,base=row*(K/8)+col+(l%4)*2;
 auto p=(unsigned*)w+firstrow*(K/2)+col*4+l;
 if(!rev){
  uint4 vec[2]={w[base],w[base+1]};__syncwarp();
  #pragma unroll
  for(int j=0;j<2;j++){
   auto v=vec[j];auto d=p+j*2*K;
   bool rare=((v.x^hi)|(v.y^hi)|(v.z^hi)|(v.w^hi))&mask;
   auto bits=__ballot_sync(0xffffffff,rare);
   if(!l)flags[tile*2+j]=bits;
   if(rare)d[3*K/2]=v.w;
   else{
    v.x=(v.x&~mask)|((v.w<<11)&mask);
    v.y=(v.y&~mask)|((v.w<<7)&mask);
    v.z=(v.z&~mask)|((v.w<<3)&hi)|((v.w>>1)&0x40004000u);
   }
   d[0]=v.x;d[K/2]=v.y;d[K]=v.z;
  }
 }else{
  auto a=get4<K>(p,flags[tile*2]),b=get4<K>(p+2*K,flags[tile*2+1]);
  __syncwarp();w[base]=a;w[base+1]=b;
 }
}
extern "C" __global__ void transform(char* base,unsigned mode){
 unsigned b=blockIdx.x,t=threadIdx.x,lane=t&31;
 __shared__ unsigned skip;
 // bit 2 specifies the restore phase. Each CTA owns disjoint tiles.
 unsigned want=mode&3u;
 bool undo=mode&4u;
 __shared__ unsigned prev;
 if(!t){ prev=packed[b];skip=prev==want || (undo&&prev==0); }
 __syncthreads();
 if(skip)return;
 mode=undo?0:want;
 if((undo?prev:mode)==2){
  for(unsigned m=0;m<NMAT;m++){
   if(!widths[m])continue;
   uint4* w=(uint4*)(base+offsets[m]);
   for(unsigned tile=b*8+t/32;tile<tiles[m]*8;tile+=4096){
    if(widths[m]==2560)permute<2560>(w,marks+indexes[m],tile,undo);
    else permute<3072>(w,marks+indexes[m],tile,undo);
   }
  }
  if(!t)packed[b]=mode;
  return;
 }
 for(unsigned m=0;m<NMAT;m++){
  uint4* start=(uint4*)(base+offsets[m]);
  for(unsigned tile=b;tile<tiles[m];tile+=512){
   uint4* addr=start+tile*512;
   unsigned* p=(unsigned*)addr+(t/32)*256+lane;
   unsigned id=indexes[m]+tile*16+(t/32)*2;
   if(mode){
    uint4 vec[2]={addr[2*t],addr[2*t+1]};
    __syncwarp();
    #pragma unroll
    for(int h=0;h<2;h++){
     auto v=vec[h];
     bool rare=((v.x^hi)|(v.y^hi)|(v.z^hi)|(v.w^hi))&mask;
     unsigned bits=__ballot_sync(0xffffffff,rare);
     if(!lane)marks[id+h]=bits;
     if(rare)p[128*h+96]=v.w;
     else{
      v.x=(v.x&~mask)|((v.w<<11)&mask);
      v.y=(v.y&~mask)|((v.w<<7)&mask);
      v.z=(v.z&~mask)|((v.w<<3)&hi)|((v.w>>1)&0x40004000u);
     }
     p[128*h]=v.x;p[128*h+32]=v.y;p[128*h+64]=v.z;
    }
   }else{
    auto a=restore(p,marks[id]);auto c=restore(p+128,marks[id+1]);
    __syncwarp();
    addr[2*t]=a;addr[2*t+1]=c;
   }
  }
 }
 if(!t)packed[b]=mode;
}
__device__ __forceinline__ float dot8(uint4 x,uint4 w,float v){
 #pragma unroll
 for(int j=0;j<4;j++){
  unsigned a=((unsigned*)&x)[j],b=((unsigned*)&w)[j];
  v=__fmaf_rn(__uint_as_float(a<<16),__uint_as_float(b<<16),v);
  v=__fmaf_rn(__uint_as_float(a&0xffff0000),__uint_as_float(b&0xffff0000),v);
 }
 return v;
}
template<int M,int K> __device__ __forceinline__ void gemv(const uint4* x,const unsigned* w,__nv_bfloat16* y,unsigned idx){
 constexpr int D=K/16;
 unsigned col=blockIdx.x,t=threadIdx.x,lane=t&31;
 float acc[M]={};
 #pragma unroll
 for(int i=0;i<D;i+=128){
  unsigned j=i+t;
  if(j<D){
   unsigned n=col*D+j;
   auto p=w+(n/32)*256+(n&31);
   unsigned id=idx+(n/32)*2;
   uint4 a=restore(p,marks[id]),b=restore(p+128,marks[id+1]);
   #pragma unroll
   for(int r=0;r<M;r++){
    auto q=x+2*(r*D+j);
    acc[r]=dot8(q[0],a,acc[r]);
    acc[r]=dot8(q[1],b,acc[r]);
   }
  }
 }
 __shared__ float sm[M][4];
 #pragma unroll
 for(int r=0;r<M;r++){
  float v=acc[r];
  #pragma unroll
  for(int d=1;d<32;d*=2)v+=__shfl_xor_sync(0xffffffff,v,d);
  if(!lane)sm[r][t>>5]=v;
 }
 __syncthreads();
 if(t<M){
  float z=0;
  #pragma unroll
  for(int i=0;i<4;i++)z+=sm[t][i];
  y[t*gridDim.x+col]=__float2bfloat16_rn(z);
 }
}
#define DEF(m,k) extern "C" __global__ void bf##m##_##k(const uint4* x, const unsigned* w, __nv_bfloat16* y, unsigned idx){gemv<m,k>(x,w,y,idx);}

DEF(1,2560)
DEF(2,2560)
DEF(3,2560)
DEF(1,3072)
DEF(2,3072)
DEF(3,3072)
#include <cuda_bf16.h>
using BF=__nv_bfloat16;
__device__ __forceinline__ void dot(float4& a,uint l0,uint h0,uint l1,uint h1,uint x,uint y){
 asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
  :"+f"(a.x),"+f"(a.y),"+f"(a.z),"+f"(a.w):"r"(l0),"r"(h0),"r"(l1),"r"(h1),"r"(x),"r"(y));
}
template<int K,int W>__device__ __forceinline__ void fn(const uint4* __restrict__ x,const uint4* __restrict__ w,BF* __restrict__ out,int rows,const unsigned* flags){
 int t=threadIdx.x,warp=t/32,lane=t%32,q=lane%4,g=lane/4;
 int n=blockIdx.x*16+g;
 __shared__ float4 tmp[2][W][32];
 float4 acc[2]={};
 #pragma unroll
 for(int i=0;i<K/(W*64);++i){
  int idx=(i*W+warp)*8+q*2;
  uint4 l[2],h[2];
  #pragma unroll
  for(int j=0;j<2;++j){
   unsigned tile=blockIdx.x*(K/32)+i*W+warp;
   unsigned off=blockIdx.x*16*(K/2)+(i*W+warp)*32+lane+j*2*K;
   l[j]=get4<K>((const unsigned*)w+off,flags[tile*2+j]);
   h[j]=get4<K>((const unsigned*)w+off+K*4,flags[tile*2+j+K/32]);
  }
  #pragma unroll
  for(int r=0;r<2;++r){
   #pragma unroll
   for(int j=0;j<2;++j){
    uint4 b=x[min(g+8*r,rows-1)*(K/8)+idx+j];
    dot(acc[r],l[j].x,h[j].x,l[j].y,h[j].y,b.x,b.y);
    dot(acc[r],l[j].z,h[j].z,l[j].w,h[j].w,b.z,b.w);
   }
  }
 }
 tmp[0][warp][lane]=acc[0];tmp[1][warp][lane]=acc[1];
 __syncthreads();
 if(warp<2){
  float4 z={};
  #pragma unroll
  for(int j=0;j<W;++j){
   float4 b=tmp[warp][j][lane];
   z.x+=b.x;z.y+=b.y;z.z+=b.z;z.w+=b.w;
  }
  int row=warp*8+q*2,N=gridDim.x*16;
  if(row<rows){out[row*N+n]=__float2bfloat16_rn(z.x);out[row*N+n+8]=__float2bfloat16_rn(z.z);}
  if(row+1<rows){out[(row+1)*N+n]=__float2bfloat16_rn(z.y);out[(row+1)*N+n+8]=__float2bfloat16_rn(z.w);}
 }
}
#undef DEF
#define TCDEF(k,w) extern "C" __global__ void tc##k(const uint4* x,const uint4* a,BF* y,int rows,unsigned idx){fn<k,w>(x,a,y,rows,marks+idx);}
TCDEF(2560,8)
TCDEF(3072,8)
