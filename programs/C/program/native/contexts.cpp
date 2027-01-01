#include <algorithm>
#include <cstdint>
#include <cstring>
#include <omp.h>
#include <vector>
namespace cls{
using namespace std; typedef uint32_t u32; typedef int64_t i64; typedef uint8_t u8;
// counts of frequent context words at offsets -1,+1 and within +-2..4 for every word id < V. out: V x 3C (+3 boundary columns folded into id 0 slot is avoided: ctx id C-1 = boundary)
extern "C" void ctxcount(const u32*tok,const i64*off,const u8*flg,i64 nd,int step,u32 V,u32 C,float*out,int T){
    #pragma omp parallel num_threads(T)
    {int t=omp_get_thread_num();u32 lo=(u32)((i64)V*t/T),hi=(u32)((i64)V*(t+1)/T);(void)lo;(void)hi;
    #pragma omp for schedule(dynamic,4096)
    for(i64 d=0;d<nd;d+=step){i64 a=off[d],b=off[d+1];for(i64 j=a;j<b;++j){u32 w=tok[j];if(w>=V)continue;float*r=out+(size_t)w*3*C;auto add=[&](u32 k){
                #pragma omp atomic
                r[k]+=1;};
            if(j==a||(flg[j]&1))add(C-1);else if(tok[j-1]<C-1)add(tok[j-1]);if(j+1>=b||(flg[j+1]&1))add(2*C-1);else if(tok[j+1]<C-1)add(C+tok[j+1]);
            for(i64 z=max(a,j-4);z<min(b,j+5);++z)if((z<j-1||z>j+1)&&tok[z]<C-1)add(2*C+tok[z]);}}}
}
}
