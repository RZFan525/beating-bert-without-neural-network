#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <omp.h>
#include <vector>
namespace soft_{
using namespace std; typedef uint32_t u32; typedef int64_t i64; typedef uint8_t u8;
static const u32 NO=0xffffffffu;
// localized translation likelihoods and vector soft matches. V1 topical (stem ids, dim d1), V2 distributional (surface ids < n2, dim d2), both unit length
extern "C" void soft(const u32*tok,const i64*off,const u8*flg,const u32*s1,const float*idf,const i64*mp,const u32*md,const float*mv,const float*bg,i64 nS,const float*V1,int d1,i64 n1,const float*V2,int d2,i64 n2,const i64*qo,const u32*qt,i64 nq,const i64*co,const u32*cd,float*out,int T){
    #pragma omp parallel num_threads(T)
    {static thread_local vector<u32> slot,used;if((i64)slot.size()<nS){slot.assign(nS,0);used.clear();}vector<float> mat;vector<u32> Q,Qs;vector<float> t,P,ac,best1,best2,bestm;const int C=10;
    #pragma omp for schedule(dynamic,16)
    for(i64 q=0;q<nq;++q){Q.clear();Qs.clear();for(i64 j=qo[q];j<qo[q+1];++j)if(qt[j]!=NO){u32 x=s1[qt[j]];if(find(Q.begin(),Q.end(),x)==Q.end()){Q.push_back(x);Qs.push_back(qt[j]);}}int n=Q.size();for(u32 x:used)slot[x]=0;used.clear();mat.assign(n,0.f);
        for(int i=0;i<n;++i)for(i64 z=mp[Q[i]];z<mp[Q[i]+1];++z){u32 x=md[z];if(x==Q[i])continue;if(!slot[x]){used.push_back(x);slot[x]=used.size();mat.resize((used.size()+1)*n,0.f);}mat[slot[x]*n+i]=mv[z];}
        for(i64 c=co[q];c<co[q+1];++c){float*o=out+c*C;for(int k=0;k<C;++k)o[k]=0;if(!n)continue;i64 a=off[cd[c]];int m=off[cd[c]+1]-a;t.assign((size_t)m*n,0.f);vector<u8> has(n,0);vector<int> mp_;for(int j=0;j<m;++j){u32 x=s1[tok[a+j]];float*r=&t[(size_t)j*n];if(slot[x])memcpy(r,&mat[slot[x]*n],n*4);for(int i=0;i<n;++i)if(Q[i]==x){r[i]+=.6f;has[i]=1;if(idf[x]>2.2f)mp_.push_back(j);}}
            P.assign((size_t)(m+1)*n,0.f);for(int j=0;j<m;++j)for(int i=0;i<n;++i)P[(j+1)*n+i]=P[j*n+i]+t[j*n+i];auto ll=[&](int x,int y){float s=0;int L=max(1,y-x);for(int i=0;i<n;++i)s+=log(.1f*bg[Q[i]]+1e-7f+.9f*(P[y*n+i]-P[x*n+i])/L);return s;};
            int wd[3]={12,24,45};for(int w=0;w<3;++w){float b=-1e9f;for(int x=0;;x+=max(1,wd[w]/4)){int y=min(m,x+wd[w]);b=max(b,ll(x,y));if(y>=m)break;}o[w]=b;}
            {float b=-1e9f;int x=0;for(int j=1;j<=m;++j)if(j==m||(flg[a+j]&1)){if(j-x>=4)b=max(b,ll(x,j));x=j;}o[3]=b<-1e8f?ll(0,m):b;}
            ac.assign(m,.15f);for(int p:mp_)for(int j=max(0,p-20);j<min(m,p+21);++j)ac[j]+=exp(-abs(j-p)/7.f);float Z=0;for(float x:ac)Z+=x;{float s=0;for(int i=0;i<n;++i){float v=0;for(int j=0;j<m;++j)v+=ac[j]*t[j*n+i];s+=log(.1f*bg[Q[i]]+1e-7f+.9f*v/max(Z,1e-6f));}o[4]=s;}
            float W=0,s1_=0,s2_=0,s3_=0,mn=1;for(int i=0;i<n;++i){float w=idf[Q[i]];W+=w;if(has[i])continue;float b1=0,b2=0,b3=0;const float*x1=Q[i]<n1?V1+(size_t)Q[i]*d1:0,*x2=Qs[i]<n2?V2+(size_t)Qs[i]*d2:0;for(int j=0;j<m;++j){u32 u=tok[a+j],y=s1[u];if(idf[y]<2.2f)continue;float c1=0,c2=0;if(x1&&y<n1){const float*z=V1+(size_t)y*d1;for(int k=0;k<d1;++k)c1+=x1[k]*z[k];}if(x2&&u<n2){const float*z=V2+(size_t)u*d2;for(int k=0;k<d2;++k)c2+=x2[k]*z[k];}b1=max(b1,c1);b2=max(b2,c2);b3=max(b3,max(0.f,c1)*max(0.f,c2));}s1_+=w*b1;s2_+=w*b2;s3_+=w*b3;if(w>2.2f)mn=min(mn,b3);}
            o[5]=s1_/max(W,1e-6f);o[6]=s2_/max(W,1e-6f);o[7]=s3_/max(W,1e-6f);o[8]=mn;float g=0;for(int i=0;i<n;++i)if(!has[i])g+=idf[Q[i]];o[9]=(g-s3_*1.f)/max(W,1e-6f);}
    }}}
}
