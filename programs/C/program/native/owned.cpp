// "owned questions": every labelled passage carries the questions it was chosen for. For (q,d): similarity of q to the questions that own d, leaving q itself (and identical texts) out.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <omp.h>
#include <vector>
namespace own_{
using namespace std; typedef uint32_t u32; typedef int64_t i64;
// po/pq: passage -> owning question rows; qo/qt: stems of owning questions (sorted unique); w: term weight; key: text hash of the question
extern "C" void own(const i64*po,const u32*pq,const i64*qo,const u32*qt,const float*w,const uint64_t*key,const i64*uo,const u32*ut,const uint64_t*uk,i64 n,const i64*co,const u32*cd,float*out,int C,int T){
    #pragma omp parallel for schedule(dynamic,64) num_threads(T)
    for(i64 q=0;q<n;++q){const u32*a=ut+uo[q],*ae=ut+uo[q+1];float A=0;for(auto p=a;p<ae;++p)A+=w[*p];
        for(i64 r=co[q];r<co[q+1];++r){float*o=out+r*C;for(int c=0;c<C;++c)o[c]=0;u32 d=cd[r];float bj=-1,bc=0,bm=0;int m=0;for(i64 z=po[d];z<po[d+1];++z){u32 x=pq[z];if(key[x]==uk[q])continue;++m;const u32*b=qt+qo[x],*be=qt+qo[x+1];float I=0,B=0;for(auto p=b;p<be;++p)B+=w[*p];auto p=a;auto s=b;while(p<ae&&s<be){if(*p<*s)++p;else if(*s<*p)++s;else{I+=w[*p];++p;++s;}}
                float j=I/max(A+B-I,1e-6f);if(j>bj){bj=j;bc=I/max(A,1e-6f);bm=B-I;}}
            if(m){o[0]=1+bj;o[1]=1+bc;o[2]=1+bm;o[3]=m;}}}}
// the most similar owner: how many of its words the question lacks, how many of its own the owner lacks (cell = lacking there * (cap+1) + lacking here, both capped), and the level of similarity. -1 without an owner
extern "C" void own_gap(const i64*po,const u32*pq,const i64*qo,const u32*qt,const float*w,const uint64_t*key,const i64*uo,const u32*ut,const uint64_t*uk,i64 n,const i64*co,const u32*cd,const float*el,int nl,int cap,int*out,int T){
    #pragma omp parallel for schedule(dynamic,64) num_threads(T)
    for(i64 q=0;q<n;++q){const u32*a=ut+uo[q],*ae=ut+uo[q+1];float A=0;for(auto p=a;p<ae;++p)A+=w[*p];
        for(i64 r=co[q];r<co[q+1];++r){out[2*r]=out[2*r+1]=-1;u32 d=cd[r];float bj=-1;int ba=0,bb=0;for(i64 z=po[d];z<po[d+1];++z){u32 x=pq[z];if(key[x]==uk[q])continue;const u32*b=qt+qo[x],*be=qt+qo[x+1];float I=0,B=0;int both=0;for(auto p=b;p<be;++p)B+=w[*p];auto p=a;auto s=b;while(p<ae&&s<be){if(*p<*s)++p;else if(*s<*p)++s;else{I+=w[*p];++both;++p;++s;}}
                float j=I/max(A+B-I,1e-6f);if(j>bj){bj=j;ba=ae-a-both;bb=be-b-both;}}
            if(bj>=0){int l=0;while(l<nl-1&&bj>=el[l])++l;out[2*r]=min(ba,cap)*(cap+1)+min(bb,cap);out[2*r+1]=l;}}}}
}
