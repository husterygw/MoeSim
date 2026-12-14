// R03. SM100 streaming controls, one block per worker, 16 B requests per lane.
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CHECK(x) do { auto e=(x); if (e!=cudaSuccess) {fprintf(stderr,"%s\n",cudaGetErrorString(e));exit(1);} } while(0)

__global__ void init(uint4* a, int n) {
  for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=gridDim.x*blockDim.x)
    a[i]=make_uint4(i,i*19u,i*387u,17u-i);
}

template<bool store>
__global__ void stream(const uint4* __restrict__ a, uint4* __restrict__ b, int n) {
  unsigned sum=0;
  int thread=blockIdx.x*blockDim.x+threadIdx.x;
  int stride=gridDim.x*blockDim.x;
  for(int i=thread;i<n;i+=stride*8) {
    #pragma unroll
    for(int u=0;u<8;++u) {
      uint4 v=a[i+u*stride];
      if constexpr(store) b[i+u*stride]=v;
      else sum+=v.x+v.y+v.z+v.w;
    }
  }
  if constexpr(!store) b[thread].x=sum;
}

int main() {
  uint4 *a,*b;
  int max_n=32<<20;
  CHECK(cudaMalloc(&a,max_n*16));
  CHECK(cudaMalloc(&b,max_n*16));
  init<<<512,256>>>(a,max_n);
  cudaEvent_t start,end;
  CHECK(cudaEventCreate(&start));
  CHECK(cudaEventCreate(&end));
  for(int blocks:{1,8,32,74,148}) for(int size:{1<<20,max_n}) for(int rw:{0,1}) {
    int stride=blocks*256;
    int n=size/(stride*8)*(stride*8);
    std::vector<float> samples;
    for(int r=0;r<12;++r) {
      CHECK(cudaEventRecord(start));
      if(rw) stream<true><<<blocks,256>>>(a,b,n);
      else stream<false><<<blocks,256>>>(a,b,n);
      CHECK(cudaEventRecord(end));
      CHECK(cudaEventSynchronize(end));
      float ms;
      CHECK(cudaEventElapsedTime(&ms,start,end));
      if(r>=3) samples.push_back(ms*1000);
    }
    unsigned expected=0, actual;
    if(rw) expected=n-1;
    else for(unsigned j=0;j<n;j+=stride) expected+=j+j*19u+j*387u+(17u-j);
    CHECK(cudaMemcpy(&actual,b+(rw?n-1:0),4,cudaMemcpyDeviceToHost));
    if(actual!=expected) return 3;
    printf("{\"split\":\"primitive_train\",\"correct\":true,\"blocks\":%d,\"tier\":\"%s\",\"bytes\":%d,\"mixed\":%d,\"samples_us\":[",blocks,size==max_n?"hbm":"l2",n*16*(1+rw),rw);
    for(int i=0;i<samples.size();++i) printf("%s%.6g",i?",":"",samples[i]);
    puts("]}");
  }
}
