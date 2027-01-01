#include "text.hpp"
#include <omp.h>
using namespace nr;
extern "C" void permute(const u32*tok,const u64*off,const u16*tl,long N,const u32*perm,u32*otok,u64*ooff,u16*otl,int T){
  ooff[0]=0;
  for(long i=0;i<N;i++)ooff[i+1]=ooff[i]+(off[perm[i]+1]-off[perm[i]]);
#pragma omp parallel for num_threads(T) schedule(static)
  for(long i=0;i<N;i++){
    memcpy(otok+ooff[i],tok+off[perm[i]],4*(off[perm[i]+1]-off[perm[i]]));
    otl[i]=tl[perm[i]];
  }
}
