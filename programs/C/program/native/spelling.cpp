// neighbours of a query word in the vocabulary under Damerau-Levenshtein distance <=2, plus split/join variants
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <omp.h>
#include <vector>
namespace sp{
using namespace std; typedef uint32_t u32; typedef int64_t i64; typedef uint8_t u8;
static int osa(const u8*a,int n,const u8*b,int m,int mx){if(abs(n-m)>mx)return mx+1;int d[3][52];int*p2=d[0],*p1=d[1],*c=d[2];for(int j=0;j<=m;++j)p1[j]=j;for(int i=1;i<=n;++i){c[0]=i;int lo=c[0];for(int j=1;j<=m;++j){int x=min({p1[j]+1,c[j-1]+1,p1[j-1]+(a[i-1]!=b[j-1])});if(i>1&&j>1&&a[i-1]==b[j-2]&&a[i-2]==b[j-1])x=min(x,p2[j-2]+1);c[j]=x;lo=min(lo,x);}if(lo>mx)return mx+1;int*t=p2;p2=p1;p1=c;c=t;}return p1[m];}
// words: concatenated bytes with offsets; mask: letter bitmap; cand: ids allowed; out rows (query word, vocab id, dist)
extern "C" i64 sp_near(const u8*vb,const i64*vo,const u32*cand,i64 nc,const u8*qb,const i64*qo,i64 nq,int cap,u32*oi,u8*od,int*on,int T){
    vector<u32> mask(nc);vector<u8> len(nc);
    #pragma omp parallel for num_threads(T)
    for(i64 i=0;i<nc;++i){u32 m=0;for(i64 k=vo[cand[i]];k<vo[cand[i]+1];++k)m|=1u<<(vb[k]&31);mask[i]=m;len[i]=min<i64>(50,vo[cand[i]+1]-vo[cand[i]]);}
    #pragma omp parallel for schedule(dynamic,4) num_threads(T)
    for(i64 q=0;q<nq;++q){const u8*a=qb+qo[q];int n=min<i64>(50,qo[q+1]-qo[q]);int mx=n>=7?2:n>=4?1:0;int c=0;u32 m=0;for(int k=0;k<n;++k)m|=1u<<(a[k]&31);if(mx)for(int D=1;D<=mx&&c<cap;++D)for(i64 i=0;i<nc&&c<cap;++i){if(abs((int)len[i]-n)>D||len[i]<3)continue;u32 x=m^mask[i];if(__builtin_popcount(x&m)>D||__builtin_popcount(x&mask[i])>D)continue;int d=osa(a,n,vb+vo[cand[i]],len[i],D);if(d==D){oi[q*cap+c]=cand[i];od[q*cap+c]=d;++c;}}on[q]=c;}
    return 0;}
}
// joint document counts of term pairs, estimated on an evenly spaced sample of the shorter posting list
namespace sp{
extern "C" void sp_cooc(const i64*ptr,const u32*doc,const u32*A,int na,const u32*B,int nb,i64 cap,double*out,int T){
    #pragma omp parallel for collapse(2) schedule(dynamic,1) num_threads(T)
    for(int i=0;i<na;++i)for(int j=0;j<nb;++j){u32 a=A[i],b=B[j];i64 la=ptr[a+1]-ptr[a],lb=ptr[b+1]-ptr[b];if(a==b||!la||!lb){out[i*nb+j]=a==b?-1:0;continue;}if(la>lb){swap(a,b);swap(la,lb);}const u32*S=doc+ptr[a],*L=doc+ptr[b];i64 k=max<i64>(1,la/cap);i64 n=0,p=0;
        for(i64 z=0;z<la;z+=k){u32 x=S[z];i64 st=1;while(p+st<lb&&L[p+st]<x)st<<=1;p=lower_bound(L+p,L+min(lb,p+st+1),x)-L;if(p>=lb)break;n+=L[p]==x;}out[i*nb+j]=(double)n*k;}}
}
