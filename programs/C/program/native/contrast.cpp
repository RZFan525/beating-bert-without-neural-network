// Contrast inside crowds of near-duplicates. The best candidates of one question are grouped by token overlap; every member is described by what it adds or lacks
// relative to its siblings (prefix, suffix, distinctive words) and whether that text is about the question. Alone-standing passages get zeros.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <omp.h>
#include <vector>
namespace ctr{
using namespace std; typedef uint32_t u32; typedef uint64_t u64; typedef int64_t i64;
static const int NC=36,CAP=24;
extern "C" int contrast_dim(){return NC;}
// own: ownership similarity column (0 = nobody owns the passage, else 1+jaccard) per row; s: current score per row
extern "C" void contrast(const u32*tok,const i64*off,const u32*s1,const float*idf,const i64*rp,const u32*rd,const float*rv,i64 nt,const i64*qo,const u32*qt,i64 nq,const i64*co,const u32*cd,const float*s,const float*own,const u64*fmt,float tc,float tj,float*out,int*lab,int T){
    #pragma omp parallel num_threads(T)
    {static thread_local vector<float> lift;static thread_local vector<u32> cnt;if((i64)lift.size()<nt){lift.assign(nt,0.f);cnt.assign(nt,0);}vector<u32> used,Q;
    #pragma omp for schedule(dynamic,4)
    for(i64 q=0;q<nq;++q){int n=co[q+1]-co[q];float*O=out+co[q]*NC;memset(O,0,sizeof(float)*n*NC);if(!n)continue;Q.clear();for(i64 j=qo[q];j<qo[q+1];++j)if(qt[j]!=0xffffffffu)Q.push_back(s1[qt[j]]);sort(Q.begin(),Q.end());Q.erase(unique(Q.begin(),Q.end()),Q.end());float W=1e-6f;for(u32 t:Q)W+=idf[t];
        for(u32 t:Q)for(i64 z=rp[t];z<rp[t+1];++z){u32 x=rd[z];if(lift[x]==0)used.push_back(x);lift[x]+=rv[z]/max<size_t>(1,Q.size());}
        vector<vector<u32>> S(n),U(n);vector<int> p(n);for(int i=0;i<n;++i){u32 d=cd[co[q]+i];p[i]=i;auto&v=S[i];v.resize(off[d+1]-off[d]);for(size_t j=0;j<v.size();++j)v[j]=s1[tok[off[d]+j]];auto&u=U[i];u=v;sort(u.begin(),u.end());u.erase(unique(u.begin(),u.end()),u.end());}
        auto f=[&](int x){while(p[x]!=x)x=p[x]=p[p[x]];return x;};
        for(int i=0;i<n;++i)for(int j=i+1;j<n;++j){int a=U[i].size(),b=U[j].size();if(!a||!b)continue;int mn=min(a,b),mx=max(a,b);if(mn<tj*mx||f(i)==f(j))continue;auto x=U[i].begin(),y=U[j].begin();int I=0;while(x<U[i].end()&&y<U[j].end()){if(*x<*y)++x;else if(*y<*x)++y;else{++I;++x;++y;}}if(I>=tc*mn&&I>=tj*(a+b-I)){int u=f(i),v=f(j);p[max(u,v)]=min(u,v);}}
        vector<vector<int>> G(n);for(int i=0;i<n;++i){int r=f(i);G[r].push_back(i);lab[co[q]+i]=r;}
        auto isq=[&](u32 t){return binary_search(Q.begin(),Q.end(),t);};
        auto cov=[&](const u32*a,const u32*b){float c=0;for(u32 t:Q)if(find(a,b,t)!=b)c+=idf[t];return c/W;};auto ex=[&](const u32*a,const u32*b){if(a==b)return 0.f;float c=0;int k=0;for(auto x=a;x<b;++x){bool dup=false;for(auto y=a;y<x;++y)if(*y==*x){dup=true;break;}if(dup)continue;++k;if(!isq(*x))c+=min(3.f,logf(.3f+lift[*x]));}return c/max(k,1);};
        auto pos4=[&](const vector<u32>&v,const u32*g){for(size_t i=0;i+4<=v.size();++i)if(v[i]==g[0]&&v[i+1]==g[1]&&v[i+2]==g[2]&&v[i+3]==g[3])return (int)i;return -1;};auto rpos4=[&](const vector<u32>&v,const u32*g){for(int i=(int)v.size()-4;i>=0;--i)if(v[i]==g[0]&&v[i+1]==g[1]&&v[i+2]==g[2]&&v[i+3]==g[3])return i+4;return -1;};
        for(auto&m:G)if(m.size()>1){int M=m.size(),k=min(M,CAP);vector<int> ord(m);stable_sort(ord.begin(),ord.end(),[&](int a,int b){return s[co[q]+a]>s[co[q]+b];});double tot=0;float top=s[co[q]+ord[0]];for(int i:ord)tot+=exp((double)s[co[q]+i]-top);
            vector<u32> tch;for(int z=0;z<k;++z)for(u32 t:U[ord[z]]){if(!cnt[t])tch.push_back(t);++cnt[t];}
            for(int r=0;r<M;++r){int v=ord[r];float*o=O+(size_t)v*NC;auto&A=S[v];int L=A.size();bool in=r<k;int no=in?k-1:k;float ml=0,mxl=0,mnl=1e9;for(int z=0;z<k;++z)if(ord[z]!=v){float l=S[ord[z]].size();ml+=l;mxl=max(mxl,l);mnl=min(mnl,l);}ml/=no;o[0]=log(max(L,1)/max(ml,1.f));o[1]=L>mxl;o[2]=L<mnl;
                int best[4]={-1,-1,-1,-1},ln[4]={0,0,0,0},h[4]={0,0,0,0};int sub=0,sup=0,twin=0;float so=0,sj=0;for(int z=0;z<k;++z){int u=ord[z];if(u==v)continue;auto&B=S[u];if(L>=4&&B.size()>=4){int a=pos4(A,B.data());if(a>0){++h[0];if(a>ln[0]){ln[0]=a;best[0]=v;}}a=pos4(B,A.data());if(a>0){++h[1];if(a>ln[1]){ln[1]=a;best[1]=u;}}a=rpos4(A,B.data()+B.size()-4);if(a>=0&&a<L){++h[2];if(L-a>ln[2]){ln[2]=L-a;best[2]=v;}}a=rpos4(B,A.data()+L-4);if(a>=0&&a<(int)B.size()){++h[3];int w=B.size()-a;if(w>ln[3]){ln[3]=w;best[3]=u;}}}
                    twin+=B==A;if(includes(U[v].begin(),U[v].end(),U[u].begin(),U[u].end()))++sub;if(includes(U[u].begin(),U[u].end(),U[v].begin(),U[v].end()))++sup;float w=own[co[q]+u];so=max(so,w);sj+=w>0;}
                for(int c=0;c<4;++c)if(best[c]>=0){auto&B=S[best[c]];const u32*a=c<2?B.data():B.data()+B.size()-ln[c],*b=a+ln[c];o[3+4*c]=(float)h[c]/no;o[4+4*c]=log1p((float)ln[c]);o[5+4*c]=cov(a,b);o[6+4*c]=ex(a,b);}
                int nd=0,nm=0;float dq=0,de=0,mq=0,me=0;for(u32 t:U[v]){int c=cnt[t]-(in?1:0);if(c<.5f*no){++nd;if(isq(t))dq+=idf[t];else de+=min(3.f,logf(.3f+lift[t]));}}for(u32 t:tch){int c=cnt[t];if(c>=.5f*no&&!binary_search(U[v].begin(),U[v].end(),t)){++nm;if(isq(t))mq+=idf[t];else me+=min(3.f,logf(.3f+lift[t]));}}
                o[19]=log1p((float)nd);o[20]=dq/W;o[21]=nd?de/nd:0;o[22]=log1p((float)nm);o[23]=mq/W;o[24]=nm?me/nm:0;o[25]=(float)twin/no;o[26]=cov(A.data(),A.data()+min(L,12));o[27]=cov(A.data()+max(0,L-12),A.data()+L);o[28]=(float)sub/no;o[29]=(float)sup/no;o[30]=log((float)M);o[31]=min(r,5)+1;float e=exp((double)s[co[q]+v]-top);o[32]=log(max((tot-e)/max(e,1e-12f),1e-6)+1e-3);o[33]=so;o[34]=sj/no;u64 F=fmt?fmt[cd[co[q]+v]]:0;o[35]=1+(F>>17&1)+2*(F&1);}
            for(u32 t:tch)cnt[t]=0;}
        for(u32 x:used)lift[x]=0;used.clear();}}}
}
