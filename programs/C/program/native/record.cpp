// The record of a passage: what the candidate lists of all known questions say about a text that is a candidate again. A collection like the training corpus is a union of small batches, each gathered for one question; a passage that a known question
// wanted badly, but that was not chosen there, was probably gathered for that question and not for the present one.
// (a) claims: how strongly the known questions wanted the text, split by how alike they are to the present question;
// (b) memories: sums over those lists of (chosen - expected), kept per text, per beginning and ending, per sentence, per five-word piece, and per (word of the question, one of the first words of the text).
// Texts are recognised by their words, never by an id or their place in the collection; a unit cut from a longer text stands for the whole text.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <omp.h>
#include <vector>
namespace rec_{
using namespace std; typedef uint32_t u32; typedef int64_t i64; typedef uint64_t u64; typedef uint8_t u8;
static const u32 NO=0xffffffffu,MASKED=0x7ffffff5u,NONE1=0x7ffffff0u,NONE2=0x7ffffff1u; static const int LEVELS=6,FIRST=12; static const double UNIT=1<<24;      // sums are kept in whole units, so that they do not depend on the order of the threads
struct Q_{const u32*tok;const i64*off;const u8*flg;const u32*s1;const u32*unit;i64 nu;int step;const i64*qo;const u32*qt;const i64*so;const u32*st;};
struct V_{const u32*t;const u8*f;int n;};
// the whole text of a unit: windows of one text start every `step` tokens
static V_ whole(const Q_&x,u32 d,vector<u32>&a,vector<u8>&b){i64 lo=d,hi=d;while(lo&&x.unit[lo-1]==x.unit[d])--lo;while(hi+1<x.nu&&x.unit[hi+1]==x.unit[d])++hi;if(lo==hi)return{x.tok+x.off[d],x.flg+x.off[d],int(x.off[d+1]-x.off[d])};
    a.clear();b.clear();for(i64 u=lo;u<=hi;++u){i64 s=x.off[u],n=x.off[u+1]-s,m=u<hi?min<i64>(n,x.step):n;size_t z=a.size();a.insert(a.end(),x.tok+s,x.tok+s+m);b.insert(b.end(),x.flg+s,x.flg+s+m);if(u>lo&&x.off[u]-x.off[u-1]>x.step)b[z]=x.flg[x.off[u-1]+x.step];}return{a.data(),b.data(),(int)a.size()};}
static inline u32 H(u64 a,u64 b,u32 F){u64 h=(a+1)*0x9E3779B97F4A7C15ull;h^=h>>31;h=(h^(b+7))*0xBF58476D1CE4E5B9ull;h^=h>>29;h*=0x94D049BB133111EBull;return (h^(h>>32))%F;}
static inline u32 J(u32 a,u32 b){return H(a,b,1u<<31);}
// distinct cells of one memory for one (question, text)
static void cells(int kind,const Q_&x,i64 q,const V_&v,u32 F,vector<u32>&o){o.clear();const u32*t=v.t,*a=x.qt+x.qo[q],*ae=x.qt+x.qo[q+1];const int n=v.n;auto put=[&](u32 h){o.push_back(h);};auto asked=[&](u32 w){return binary_search(x.st+x.so[q],x.st+x.so[q+1],x.s1[w]);};
    if(kind==0){u32 h=81;for(int i=0;i<n;++i)h=J(h,t[i]);put(H(h,360,F));}                                                     // the text itself
    else if(kind==1){u32 h=77;for(int i=0;i<min(n,6);++i){h=J(h,t[i]);put(H(h,300+i,F));}h=78;for(int i=0;i<min(n,5);++i){h=J(h,t[n-1-i]);put(H(h,310+i,F));}h=79;for(int i=0;i<min(n,6);++i){h=J(h,asked(t[i])?MASKED:t[i]);put(H(h,320+i,F));}}      // its first 1-6 and last 1-5 words, the first ones also with the words of the question masked
    else if(kind==2){u32 h=89;int k=0;for(int i=0;i<=n;++i){if(i==n||(i&&(v.f[i]&1))){if(k>=4)put(H(h,368,F));h=89;k=0;if(i==n)break;}h=J(h,t[i]);++k;}}      // every sentence of four words or more
    else if(kind==3){for(int i=0;i+5<=n;++i){u32 h=90;for(int j=0;j<5;++j)h=J(h,t[i+j]);if((h&3)==0)put(H(h,369,F));}}         // a quarter of its five-word pieces, chosen by content
    else if(kind==4){for(auto w=a;w<ae;++w)if(*w!=NO)for(int i=0;i<min(n,FIRST);++i)put(H(H(*w,t[i],1u<<30),70,F));}           // word of the question x one of the first twelve words
    else{u32 w1=ae>a&&a[0]!=NO?a[0]:NONE1,w2=ae>a+1&&a[1]!=NO?a[1]:NONE2,b1=J(w1,901),b2=J(J(w1,w2),902);for(int i=0;i<min(n,FIRST);++i){put(H(J(b1,t[i]),330,F));put(H(J(b2,t[i]),331,F));}}      // how the question begins x one of the first twelve words
    sort(o.begin(),o.end());o.erase(unique(o.begin(),o.end()),o.end());}
#define SOURCE const u32*tok,const i64*off,const u8*flg,const u32*s1,const u32*unit,i64 nu,int step,const i64*qo,const u32*qt,const i64*so,const u32*st
#define PASS {tok,off,flg,s1,unit,nu,step,qo,qt,so,st}
// lists co, cd of questions with residuals r -> g: sum over questions of m, h: sum over questions of m^2, where m = sum of r over the rows of the question that show the cell (both in units of 2^-24)
extern "C" void rec_sum(int kind,SOURCE,i64 nq,const i64*co,const u32*cd,const float*r,u32 F,i64*g,i64*h,int T){const Q_ x PASS;
    #pragma omp parallel num_threads(T)
    {vector<pair<u32,float>> z;vector<u32> v,a;vector<u8> b;
    #pragma omp for schedule(dynamic,256)
    for(i64 q=0;q<nq;++q){z.clear();for(i64 i=co[q];i<co[q+1];++i)if(r[i]!=0){cells(kind,x,q,whole(x,cd[i],a,b),F,v);for(u32 f:v)z.push_back({f,r[i]});}stable_sort(z.begin(),z.end(),[](const pair<u32,float>&l,const pair<u32,float>&k){return l.first<k.first;});
        for(size_t i=0;i<z.size();){double m=0;u32 f=z[i].first;for(;i<z.size()&&z[i].first==f;++i)m+=z[i].second;i64 y=llround(m*UNIT),s=llround(m*m*UNIT);
            #pragma omp atomic
            g[f]+=y;
            #pragma omp atomic
            h[f]+=s;}}}}
// sum of the cell weights of one memory per row; rows whose text is unknown (at < 0) get nothing
extern "C" void rec_memory(int kind,SOURCE,i64 nq,const i64*co,const u32*cd,const int*at,u32 F,const float*w,float*o,int C,int T){const Q_ x PASS;
    #pragma omp parallel num_threads(T)
    {vector<u32> v,a;vector<u8> b;
    #pragma omp for schedule(dynamic,1)
    for(i64 q=0;q<nq;++q)for(i64 i=co[q];i<co[q+1];++i){double s=0;if(at[cd[i]]>=0){cells(kind,x,q,whole(x,cd[i],a,b),F,v);for(u32 f:v)s+=w[f];}o[i*C]=s;}}}
// how strongly the known questions wanted the text of a row, for six levels of likeness (shared share of the weighted words) between them and the present question. po, pq, pp: text -> known question, strength; ko, kt: words of the known questions
extern "C" void rec_claims(const i64*po,const u32*pq,const float*pp,const i64*ko,const u32*kt,const float*w,const float*edge,const int*at,const i64*so,const u32*st,i64 nq,const i64*co,const u32*cd,float*o,int C,int T){
    #pragma omp parallel for schedule(dynamic,1) num_threads(T)
    for(i64 q=0;q<nq;++q){const u32*a=st+so[q],*ae=st+so[q+1];float A=0;for(auto y=a;y<ae;++y)A+=w[*y];for(i64 i=co[q];i<co[q+1];++i){float*f=o+i*C;double s[LEVELS]={0};const int j=at[cd[i]];if(j>=0)for(i64 z=po[j];z<po[j+1];++z){const u32*b=kt+ko[pq[z]],*be=kt+ko[pq[z]+1];float B=0,I=0;for(auto y=b;y<be;++y)B+=w[*y];auto y=a;auto u=b;while(y<ae&&u<be){if(*y<*u)++y;else if(*u<*y)++u;else{I+=w[*y];++y;++u;}}
                float k=I/max(A+B-I,1e-6f);int l=0;while(l<LEVELS-1&&k>=edge[l])++l;s[l]+=pp[z];}
            for(int l=0;l<LEVELS;++l)f[l]=s[l];}}}
// lists of nq x K documents with strengths -> per document offsets o (nd+1), then question number and strength, in the order of the questions
extern "C" i64 rec_index(const u32*od,const float*pr,i64 nq,int K,float least,i64 nd,i64*o,u32*pq,float*pp){
    if(!pq){fill(o,o+nd+1,0);for(i64 i=0;i<nq*K;++i)if(od[i]!=NO&&pr[i]>=least)++o[od[i]+1];for(i64 i=0;i<nd;++i)o[i+1]+=o[i];return o[nd];}
    vector<i64> at(o,o+nd);for(i64 q=0;q<nq;++q)for(i64 i=q*K;i<(q+1)*K;++i)if(od[i]!=NO&&pr[i]>=least){i64 z=at[od[i]]++;pq[z]=q;pp[z]=pr[i];}return o[nd];}
}
