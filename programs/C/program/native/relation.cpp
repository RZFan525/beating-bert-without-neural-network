// Relation block: score += sum over neighbouring content terms (a,b) of the question of xq(a,b)' M xd(a,b): how the question connects two of its terms x how the passage connects them.
// A side the passage never mentions literally takes part through the passage words that translate it best (soft places); such pairs have feature types of their own.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <omp.h>
#include <vector>
namespace p6{
using namespace std;
typedef uint32_t u32; typedef int64_t i64; typedef uint8_t u8; typedef uint64_t u64;
static const u32 NO=0xffffffffu;
struct G6{const u32*tok;const i64*off;const u8*flg;const u32*s1,*s2;const u8*cls;const float*idf;u32 topw;const uint16_t*wc;u32 nw;}g;
extern "C" void p6_init(const u32*tok,const i64*off,const u8*flg,const u32*s1,const u32*s2,const u8*cls,const float*idf,u32 topw,const uint16_t*wc,u32 nw){g={tok,off,flg,s1,s2,cls,idf,topw,wc,nw};}
struct TR{const i64*mp;const u32*md;const float*mv;const float*bg;i64 nq;}tr;extern "C" void p6_tr(const i64*mp,const u32*md,const float*mv,const float*bg,i64 nq){tr={mp,md,mv,bg,nq};}
static const float LIFT=2.f,SHARE=.5f;
struct T1{u32 s0,s1,s2;float w;int p;}; struct Q6{vector<T1> t;vector<u32> seq;vector<pair<int,int>> u;};
struct S6{vector<u32> slot,used;vector<float> mat,mx;vector<vector<pair<int,float>>> so;vector<vector<int>> occ;vector<int> mt,sid;vector<u32> sy;vector<vector<u64>> f;};
static void mkq(const i64*qo,const u32*qt,i64 q,Q6&Q){Q.t.clear();Q.u.clear();Q.seq.assign(qt+qo[q],qt+qo[q+1]);for(size_t j=0;j<Q.seq.size();++j){u32 t=Q.seq[j];if(t==NO)continue;u32 x=g.s1[t];float w=g.idf[x];if(w<2.2f)continue;bool dup=false;for(auto&z:Q.t)if(z.s1==x||z.s2==g.s2[t])dup=true;if(!dup)Q.t.push_back({t,x,g.s2[t],w,(int)j});}
    int n=min<int>(Q.t.size(),12);for(int i=0;i+1<n;++i)Q.u.push_back({i,i+1});if(n>=3)Q.u.push_back({0,n-1});}
static void translations(const Q6&Q,S6&S){int n=Q.t.size();if((i64)S.slot.size()<max<i64>(tr.nq,1)){S.slot.assign(max<i64>(tr.nq,1),0);S.used.clear();}for(u32 x:S.used)S.slot[x]=0;S.used.clear();S.mat.assign(n,0.f);if(tr.mp&&!Q.u.empty())for(int i=0;i<n;++i)for(i64 z=tr.mp[Q.t[i].s1];z<tr.mp[Q.t[i].s1+1];++z){u32 x=tr.md[z];if(x==Q.t[i].s1)continue;if(!S.slot[x]){S.used.push_back(x);S.slot[x]=S.used.size();S.mat.resize((S.used.size()+1)*n,0.f);}S.mat[S.slot[x]*n+i]=tr.mv[z];}}
#define K(ty,v) f.push_back((u64)(ty)<<56|((u64)(v)&0xffffffffffffffull))
static inline u64 mix(u64 h,u64 x){h^=x+0x9E3779B97F4A7C15ull+(h<<6)+(h>>2);h*=0xff51afd7ed558ccdull;return h^(h>>32);}
static int ib(float w){return w<3.2f?0:w<4.5f?1:w<6?2:w<8?3:w<10?4:5;}
static void qkeys(const Q6&Q,int k,vector<u64>&f){f.clear();auto&a=Q.t[Q.u[k].first];auto&b=Q.t[Q.u[k].second];int L=b.p-a.p-1,n=Q.seq.size(),far=Q.u[k].second-Q.u[k].first>1;K(1,0);K(2,far*8+min<int>(Q.t.size(),7));K(3,far*8+min(L,5));if(L<=3){u64 h=L;for(int j=a.p+1;j<b.p;++j)h=mix(h,Q.seq[j]==NO?NO:g.s1[Q.seq[j]]);K(4,h);}for(int j=a.p+1;j<b.p&&j<a.p+8;++j)if(Q.seq[j]!=NO)K(5,g.s1[Q.seq[j]]);
    K(6,a.s1);K(7,b.s1);K(8,mix(mix(7,a.s1),b.s1));int ca=a.s0<g.nw?g.wc[a.s0]:5000,cb=b.s0<g.nw?g.wc[b.s0]:5000;K(9,ca);K(10,cb);K(11,ca*8192+cb);K(12,ib(a.w)*8+ib(b.w)+64*(L==0));u32 w0=Q.seq[0],w1=n>1?Q.seq[1]:NO;K(13,w0);K(14,mix(w0,w1));K(15,a.p?Q.seq[a.p-1]:0xfffffff0u);K(16,b.p+1<n?Q.seq[b.p+1]:0xfffffff1u);}
static int db(int d){int a=abs(d),v=a==1?0:a==2?1:a==3?2:a<=5?3:a<=8?4:a<=15?5:a<=30?6:7;return v*2+(d<0);}
// closest meeting of the two sides when at least one of them is only present through a translation
static void softpair(const Q6&Q,int k,i64 a0,int m,S6&S,vector<u64>&f){static thread_local vector<int> A,B;int i=Q.u[k].first,j=Q.u[k].second;bool la=!S.occ[i].empty(),lb=!S.occ[j].empty();A.clear();B.clear();if(la)A=S.occ[i];else for(auto&z:S.so[i])A.push_back(z.first);if(lb)B=S.occ[j];else for(auto&z:S.so[j])B.push_back(z.first);int st=(la?2:A.empty()?0:1)*3+(lb?2:B.empty()?0:1);K(40,st);if(A.empty()||B.empty())return;
    int bd=1<<20,pa=0,pb=0,cnt=0;size_t y=0;for(int x:A){while(y<B.size()&&B[y]<x)++y;for(int z=(int)y-1;z<=(int)y+1;++z)if(z>=0&&z<(int)B.size()&&B[z]!=x){int e=B[z]-x;if(S.sid[B[z]]==S.sid[x])++cnt;int c=abs(e)*2+(e<0)+(S.sid[B[z]]!=S.sid[x]?40:0);if(c<bd){bd=c;pa=x;pb=B[z];}}}
    if(bd==1<<20){K(41,st*1000+999);return;}int e=pb-pa,dir=e<0,lo=min(pa,pb),hi=max(pa,pb);bool same=S.sid[pa]==S.sid[pb];K(41,st*1000+db(e)*2+same);K(42,db(e)*2+same);K(43,min(cnt,5));K(44,min(S.sid[lo],3)*2+same);
    if(same&&hi-lo-1<=8){u64 h=hi-lo;for(int z=lo+1;z<hi;++z){K(47,(u64)dir<<32|S.sy[z]);h=mix(h,S.sy[z]);}if(hi-lo<=4)K(48,h*2+dir);if(hi-lo>1){K(49,(u64)dir<<32|S.sy[lo+1]);K(50,(u64)dir<<32|S.sy[hi-1]);}}
    K(51,(u64)dir<<32|(lo&&!(g.flg[a0+lo]&1)?S.sy[lo-1]:9u));K(52,(u64)dir<<32|(hi+1<m&&!(g.flg[a0+hi+1]&1)?S.sy[hi+1]:11u));}
static void dkeys(const Q6&Q,u32 d,S6&S){int nu=Q.u.size(),n=Q.t.size();S.f.resize(nu);S.occ.resize(n);for(auto&o:S.occ)o.clear();S.so.resize(n);for(auto&o:S.so)o.clear();S.mx.assign(n,0.f);i64 a0=g.off[d];int m=g.off[d+1]-a0;S.mt.assign(m,-1);S.sid.resize(m);S.sy.resize(m);int si=-1;
    for(int j=0;j<m;++j){u32 t=g.tok[a0+j],x2=g.s2[t];u8 F=g.flg[a0+j];if((F&1)||si<0)++si;S.sid[j]=si;if(u32 z=S.slot[g.s1[t]]){const float*r=&S.mat[z*n];for(int i=0;i<n;++i)if(r[i]>0){S.so[i].push_back({j,r[i]});S.mx[i]=max(S.mx[i],r[i]);}}for(int i=0;i<n;++i)if(Q.t[i].s2==x2){S.mt[j]=i;S.occ[i].push_back(j);break;}S.sy[j]=S.mt[j]>=0?0u:g.cls[t]?2u+g.cls[t]:t<g.topw?16+t:(F&2)?8u:7u;}
    for(int i=0;i<n;++i){auto&o=S.so[i];if(!S.occ[i].empty()||S.mx[i]<LIFT*(tr.bg?tr.bg[Q.t[i].s1]+1e-7f:1e9f)){o.clear();continue;}size_t k=0;for(auto&z:o)if(z.second>=SHARE*S.mx[i]&&S.mt[z.first]<0)o[k++]=z;o.resize(k);}
    for(int k=0;k<nu;++k){auto&f=S.f[k];f.clear();auto&A=S.occ[Q.u[k].first];auto&B=S.occ[Q.u[k].second];K(20,(A.empty()?0:1)+(B.empty()?0:2));if(A.empty()||B.empty()){softpair(Q,k,a0,m,S,f);sort(f.begin(),f.end());f.erase(unique(f.begin(),f.end()),f.end());continue;}int bd=1<<20,pa=0,pb=0,cnt=0;{size_t j=0;for(int x:A){while(j<B.size()&&B[j]<x)++j;for(int z=(int)j-1;z<=(int)j;++z)if(z>=0&&z<(int)B.size()){int e=B[z]-x;if(S.sid[B[z]]==S.sid[x])++cnt;int c=abs(e)*2+(e<0)+(S.sid[B[z]]!=S.sid[x]?40:0);if(c<bd){bd=c;pa=x;pb=B[z];}}}}
        int e=pb-pa,dir=e<0,lo=min(pa,pb),hi=max(pa,pb);bool same=S.sid[pa]==S.sid[pb];K(21,db(e));K(22,db(e)*2+same);K(23,min(cnt,5));K(24,min(S.sid[lo],3)*2+same);
        if(same&&hi-lo-1<=8){u64 h=hi-lo;for(int j=lo+1;j<hi;++j){K(25,(u64)dir<<32|S.sy[j]);h=mix(h,S.sy[j]);if(j+1<hi)K(28,(u64)dir<<48|(u64)S.sy[j]<<20|S.sy[j+1]);}if(hi-lo<=4)K(26,h*2+dir);if(hi-lo>1){K(27,(u64)dir<<32|S.sy[lo+1]);K(31,(u64)dir<<32|S.sy[hi-1]);}}
        K(29,(u64)dir<<32|(lo&&!(g.flg[a0+lo]&1)?S.sy[lo-1]:9u));K(30,(u64)dir<<32|(hi+1<m&&!(g.flg[a0+hi+1]&1)?S.sy[hi+1]:11u));if(hi+2<m&&S.sid[hi+2]==S.sid[hi])K(32,(u64)S.sy[hi+1]<<20|S.sy[hi+2]);if(lo>=2&&S.sid[lo-2]==S.sid[lo])K(33,(u64)S.sy[lo-2]<<20|S.sy[lo-1]);
        sort(f.begin(),f.end());f.erase(unique(f.begin(),f.end()),f.end());}}
struct Dict{vector<u64> k;vector<u32> v;u64 mask=0;void build(const u64*a,i64 n){u64 c=1;while(c<(u64)n*4)c<<=1;k.assign(c,~0ull);v.assign(c,0);mask=c-1;for(i64 i=0;i<n;++i){u64 h=hash(a[i])&mask;while(k[h]!=~0ull)h=(h+1)&mask;k[h]=a[i];v[h]=i;}}
    static u64 hash(u64 x){x^=x>>31;x*=0x9E3779B97F4A7C15ull;x^=x>>29;return x;}int find(u64 x)const{u64 h=hash(x)&mask;while(k[h]!=~0ull){if(k[h]==x)return v[h];h=(h+1)&mask;}return -1;}}dq,dd;
extern "C" void p6_dict(const u64*a,i64 n,const u64*b,i64 m){dq.build(a,n);dd.build(b,m);}
static i64 top(vector<vector<u64>>&P,i64 F,i64 minc,u64*out,int T){const int S=64;vector<vector<pair<i64,u64>>> C(S);
    #pragma omp parallel for schedule(dynamic,1) num_threads(T)
    for(int s=0;s<S;++s){vector<u64> a;for(auto&v:P)for(u64 x:v)if((Dict::hash(x)>>58)==(u64)s)a.push_back(x);sort(a.begin(),a.end());for(size_t i=0;i<a.size();){size_t e=i;while(e<a.size()&&a[e]==a[i])++e;if((i64)(e-i)>=minc)C[s].push_back({-(i64)(e-i),a[i]});i=e;}}
    vector<pair<i64,u64>> c;for(auto&v:C)c.insert(c.end(),v.begin(),v.end());sort(c.begin(),c.end());F=min<i64>(F,c.size());for(i64 i=0;i<F;++i)out[i]=c[i].second;return F;}
extern "C" void p6_vocab(const i64*qo,const u32*qt,i64 nq,i64 nd,const i64*co,const u32*cd,i64 Fq,i64 mq,u64*oq,i64 Fd,i64 md,u64*od,i64*res,int T){vector<vector<u64>> A(T),B(T);
    #pragma omp parallel num_threads(T)
    {int t=omp_get_thread_num();Q6 Q;S6 S;vector<u64> f;
    #pragma omp for schedule(dynamic,64)
    for(i64 q=0;q<nq;++q){mkq(qo,qt,q,Q);translations(Q,S);for(size_t i=0;i<Q.u.size();++i){qkeys(Q,i,f);sort(f.begin(),f.end());f.erase(unique(f.begin(),f.end()),f.end());A[t].insert(A[t].end(),f.begin(),f.end());}if(q<nd)for(i64 r=co[q];r<co[q+1];++r){dkeys(Q,cd[r],S);for(auto&v:S.f)B[t].insert(B[t].end(),v.begin(),v.end());}}}
    res[0]=top(A,Fq,mq,oq,T);res[1]=top(B,Fd,md,od,T);}
static void look(const Dict&D,const vector<u64>&f,vector<u32>&o){o.clear();for(u64 x:f){int i=D.find(x);if(i>=0)o.push_back(i);}sort(o.begin(),o.end());o.erase(unique(o.begin(),o.end()),o.end());}
extern "C" void p6_units(const i64*qo,const u32*qt,i64 nq,i64*uo,int T){
    #pragma omp parallel num_threads(T)
    {Q6 Q;
    #pragma omp for schedule(dynamic,64)
    for(i64 q=0;q<nq;++q){mkq(qo,qt,q,Q);uo[q+1]=Q.u.size();}}
    uo[0]=0;for(i64 q=0;q<nq;++q)uo[q+1]+=uo[q];}
extern "C" void p6_qrows(const i64*qo,const u32*qt,i64 nq,const i64*uo,i64*xo,u32*xi,int T){
    #pragma omp parallel num_threads(T)
    {Q6 Q;vector<u64> f;vector<u32> o;
    #pragma omp for schedule(dynamic,64)
    for(i64 q=0;q<nq;++q){mkq(qo,qt,q,Q);for(size_t i=0;i<Q.u.size();++i){qkeys(Q,i,f);look(dq,f,o);if(!xi)xo[uo[q]+i+1]=o.size();else copy(o.begin(),o.end(),xi+xo[uo[q]+i]);}}}
    if(!xi){xo[0]=0;for(i64 u=0;u<uo[nq];++u)xo[u+1]+=xo[u];}}
extern "C" void p6_rows(const i64*qo,const u32*qt,i64 nq,const i64*co,const u32*cd,const i64*ub,i64*ro,u32*ri,int T){
    #pragma omp parallel num_threads(T)
    {Q6 Q;S6 S;vector<u32> o;
    #pragma omp for schedule(dynamic,32)
    for(i64 q=0;q<nq;++q){mkq(qo,qt,q,Q);translations(Q,S);int nt=Q.u.size();i64 n=co[q+1]-co[q];for(i64 c=0;c<n;++c){dkeys(Q,cd[co[q]+c],S);for(int i=0;i<nt;++i){look(dd,S.f[i],o);i64 r=ub[q]+i*n+c;if(!ri)ro[r+1]=o.size();else copy(o.begin(),o.end(),ri+ro[r]);}}}}
    if(!ri){ro[0]=0;for(i64 r=0;r<ub[nq];++r)ro[r+1]+=ro[r];}}
static bool same_question(const i64*qo,const u32*qt,i64 nq){if(nq<2||nq>4096)return false;i64 n=qo[1]-qo[0];for(i64 q=1;q<nq;++q){if(qo[q+1]-qo[q]!=n||memcmp(qt+qo[q],qt+qo[0],n*4))return false;}return true;}
static void project(const Q6&Q,const float*M,int Fd,vector<u64>&f,vector<u32>&xq,vector<float>&v){int nt=Q.u.size();v.assign((size_t)nt*Fd,0.f);for(int i=0;i<nt;++i){qkeys(Q,i,f);look(dq,f,xq);float*r=&v[(size_t)i*Fd];for(u32 y:xq){const float*m=M+(size_t)y*Fd;for(int j=0;j<Fd;++j)r[j]+=m[j];}}}
extern "C" void p6_score(const i64*qo,const u32*qt,i64 nq,const i64*co,const u32*cd,const float*M,int Fd,float*out,int T){
    const bool one=same_question(qo,qt,nq);vector<float> V;if(one){Q6 Q;vector<u64> f;vector<u32> xq;mkq(qo,qt,0,Q);project(Q,M,Fd,f,xq,V);}
    #pragma omp parallel num_threads(T)
    {Q6 Q;static thread_local S6 S;vector<u64> f;vector<u32> xq,xd;vector<float> v;
    #pragma omp for schedule(dynamic,1)
    for(i64 q=0;q<nq;++q){mkq(qo,qt,q,Q);translations(Q,S);int nt=Q.u.size();if(!one)project(Q,M,Fd,f,xq,v);const float*w=one?V.data():v.data();
        for(i64 r=co[q];r<co[q+1];++r){float s=0;if(nt){dkeys(Q,cd[r],S);for(int i=0;i<nt;++i){look(dd,S.f[i],xd);const float*z=w+(size_t)i*Fd;for(u32 x:xd)s+=z[x];}}out[r]=s;}}}}
}
