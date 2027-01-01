// Term-level bilinear block: score += sum_i xq_i' M xd_i. i ranges over distinct query terms; xd_i describes how passage d treats term i.
// A term the passage never mentions literally is described through its soft places: the passage words that translate it best.
// Words of the same kind (close word vectors) are recorded too: in place of a missing term they speak for another subject unless they also translate it; next to a mentioned term they are its rivals.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <omp.h>
#include <vector>
namespace p3{
using namespace std;
typedef uint32_t u32; typedef int64_t i64; typedef uint8_t u8; typedef uint64_t u64;
static const u32 NO=0xffffffffu;
struct G3{const u32*tok;const i64*off;const u8*flg;const u32*s1,*s2;const u8*cls;const float*idf;u32 topw;const i64*mp;const u32*md;const float*mv;const float*bg;i64 nq;}g;
extern "C" void p3_init(const u32*tok,const i64*off,const u8*flg,const u32*s1,const u32*s2,const u8*cls,const float*idf,u32 topw,const i64*mp,const u32*md,const float*mv,const float*bg,i64 nq){g={tok,off,flg,s1,s2,cls,idf,topw,mp,md,mv,bg,nq};}
static inline int bin(float x,const float*t,int n){int i=0;while(i<n&&x>=t[i])++i;return i;}
static const float T_idf[]={1.2f,2.2f,3.2f,4.5f,6.f,8.f,10.f}; static const float T_len[]={25,40,60,85,120}; static const float T_pos[]={1,2,3,5,9,17,33,65,100};
static const float T_lr[]={-4,-3,-2.2f,-1.5f,-.9f,-.4f,0,.4f,.9f,1.5f,2.2f,3.f,4.f}; static const float T_mx[]={.0005f,.001f,.002f,.005f,.01f,.02f,.04f,.08f,.14f,.22f,.35f,.5f,.7f};
static const float T_li[]={4,8,16,32,64,128,256,512,1024,4096,16384}; static const float LIFT=2.f,SHARE=.5f;   // a translation counts as a soft place above LIFT x background, and at least SHARE of the best one
static int tfb(int t){return t<=4?t:t<=6?5:t<=9?6:7;}
struct T1{u32 s0,s1,s2;float w;int ib;int p;};       // distinct query term, first position p in the query
struct Q3{vector<T1> t;vector<u32> seq;};
struct O3{int j;float v;};
struct S3{vector<vector<O3>> so;vector<u32> sz;vector<u32> slot,used,U,sy,sid;vector<float> mat,ts,tm;vector<vector<int>> occ;vector<int> mt;vector<vector<u64>> f;vector<pair<u32,int>> bg;vector<float> sc;};
static void mkq(const i64*qo,const u32*qt,i64 q,Q3&Q,S3&S){Q.t.clear();Q.seq.assign(qt+qo[q],qt+qo[q+1]);for(size_t j=0;j<Q.seq.size();++j){u32 t=Q.seq[j];if(t==NO)continue;u32 x=g.s1[t];bool dup=false;for(auto&z:Q.t)if(z.s1==x)dup=true;if(dup)continue;float w=g.idf[x];Q.t.push_back({t,x,g.s2[t],w,bin(w,T_idf,7),(int)j});}
    int n=Q.t.size();if((i64)S.slot.size()<max<i64>(g.nq,1)){S.slot.assign(max<i64>(g.nq,1),0);S.used.clear();}for(u32 x:S.used)S.slot[x]=0;S.used.clear();S.mat.assign(n,0.f);for(int i=0;i<n;++i)for(i64 z=g.mp[Q.t[i].s1];z<g.mp[Q.t[i].s1+1];++z){u32 x=g.md[z];if(x==Q.t[i].s1)continue;if(!S.slot[x]){S.used.push_back(x);S.slot[x]=S.used.size();S.mat.resize((S.used.size()+1)*n,0.f);}S.mat[S.slot[x]*n+i]=g.mv[z];}}
// distributional word classes at three resolutions (1000, 100, 5000): rare question terms share evidence with words used alike
static const uint16_t*WM=0,*WS=0,*WL=0;static u32 NWC=0;extern "C" void p3_wc(const uint16_t*m,const uint16_t*s,const uint16_t*l,u32 n){WM=m;WS=s;WL=l;NWC=n;}
static inline u32 kl(const uint16_t*c,u32 t){return t<NWC?c[t]:9000u;}
// word vectors of the training corpus
static const float*WV=0;static u32 NV=0;static int DV=0;extern "C" void p3_vec(const float*w,u32 n,int d){WV=w;NV=n;DV=d;}
static const float T_cos[]={.15f,.25f,.35f,.45f,.55f,.65f,.75f,.85f};
#define K(ty,v) f.push_back((u64)(ty)<<48|(u64)(v))
static void qkeys(const Q3&Q,int i,vector<u64>&f){f.clear();auto&t=Q.t[i];int L=Q.seq.size(),n=Q.t.size();K(1,0);K(2,t.ib);K(3,t.s1);u32 pv=t.p?Q.seq[t.p-1]:0xfffffff0u,nx=t.p+1<L?Q.seq[t.p+1]:0xfffffff1u;K(4,pv);K(5,nx);if(pv!=0xfffffff0u&&pv!=NO)K(6,(u64)t.s1<<24^(u64)g.s1[pv]);
    u32 a=Q.seq[0],b=L>1?Q.seq[1]:NO;K(7,a);K(8,((u64)a*1000003u^b)&0xffffffffffull);int rk=0,nc=0;for(auto&z:Q.t){rk+=z.w>t.w;nc+=z.w>2.2f;}K(9,min(rk,4)*8+min(n,7));K(10,min(rk,4)*8+min(nc,5)*64+t.ib);K(11,t.ib*8+min(L-1-t.p,3)*2+(t.p==0));u32 hd=NO;float hw=-1;for(auto&z:Q.t)if(z.s1!=t.s1&&z.w>hw){hw=z.w;hd=z.s1;}K(12,(u64)hd);if(!WM)return;
    u32 h0=NO;hw=-1;for(auto&z:Q.t)if(z.s1!=t.s1&&z.w>hw){hw=z.w;h0=z.s0;}auto nb=[&](u32 x){return x==0xfffffff0u||x==0xfffffff1u?9001u:kl(WM,x);};u32 cm=kl(WM,t.s0),cs=kl(WS,t.s0);
    K(13,cm);K(14,nb(pv));K(15,nb(nx));K(16,h0==NO?9002u:kl(WM,h0));K(17,(u64)cm<<32^a);K(18,cs);K(19,kl(WL,t.s0));K(20,(u64)cs<<32^a);K(21,(u64)cs<<16|(h0==NO?9002u:kl(WS,h0)));}
static int dist(int best){return best==99?0:best<0?(best==-1?1:best>=-3?2:best>=-6?3:4):(best==1?5:best<=3?6:best<=6?7:8);}
// how strongly, where and next to what the passage translates the missing term i
// the passage word most of the same kind as the missing term i: how close, whether it is a known translation, where it stands
static void siblings(const Q3&Q,int i,i64 a,int m,int bs,S3&S,vector<u64>&f){auto&t=Q.t[i];if(!WV||t.s0>=NV)return;auto&mt=S.mt;const float*u=WV+(size_t)t.s0*DV;float c1=-1;int j1=-1,n3=0,n4=0,n5=0;u32 last=NO;const u32 kl0=kl(WL,t.s0),km0=kl(WM,t.s0),ks0=kl(WS,t.s0);
    for(int j=0;j<m;++j){u32 w=g.tok[a+j];if(mt[j]>=0||w>=NV)continue;if(g.idf[g.s1[w]]<1.2f)continue;n5+=kl(WL,w)==kl0;n4+=kl(WM,w)==km0;n3+=kl(WS,w)==ks0;const float*v=WV+(size_t)w*DV;float c=0;for(int k=0;k<DV;++k)c+=u[k]*v[k];if(c>c1){c1=c;j1=j;}}
    if(j1<0){K(54,999);return;}u32 w1=g.tok[a+j1];float r=0;if(u32 z=S.slot[g.s1[w1]])r=S.mat[z*Q.t.size()+i];float li=r/(g.bg[t.s1]+1e-7f);int tb=r<=0?0:li<2?1:li<8?2:li<64?3:4,cb=bin(c1,T_cos,8);K(54,cb*8+tb);
    int best=99,bk=-1;for(int y=max(0,j1-12);y<min(m,j1+13);++y)if(mt[y]>=0&&Q.t[mt[y]].w>2.2f&&abs(y-j1)<abs(best)){best=y-j1;bk=mt[y];}int rel=bk<0?0:Q.t[bk].p==t.p-1?1:Q.t[bk].p==t.p+1?2:3;K(55,(cb*8+tb)*64+dist(best)*4+rel);K(56,(cb*8+tb)*2+((int)S.sid[j1]==bs&&S.sc[bs]>0));K(57,min(n5,3)*64+min(n4,3)*8+min(n3,5));K(58,min(n5,3)*32+min(n4,3)*8+tb);}
// a mentioned term next to other words of its kind: does the passage deal with this one or with a sibling?
static void rivals(const Q3&Q,int i,i64 a,int m,int bs,S3&S,vector<u64>&f){auto&t=Q.t[i];if(!WV||t.s0>=NV||t.w<=2.2f)return;auto&mt=S.mt;auto&o=S.occ[i];const float*u=WV+(size_t)t.s0*DV;float c1=-1;int j1=-1,nk=0;u32 x1=NO;for(int j=0;j<m;++j){u32 w=g.tok[a+j];if(mt[j]>=0||w>=NV||g.idf[g.s1[w]]<1.2f)continue;const float*v=WV+(size_t)w*DV;float c=0;for(int k=0;k<DV;++k)c+=u[k]*v[k];nk+=c>=.45f;if(c>c1){c1=c;j1=j;x1=g.s1[w];}}
    if(j1<0){K(62,999);return;}int cb=bin(c1,T_cos,8),tf=0;bool inb=false;for(int j=0;j<m;++j)if(g.s1[g.tok[a+j]]==x1){++tf;if((int)S.sid[j]==bs)inb=true;}int nt=o.size();K(62,cb*8+(j1<o[0])*4+(tf>nt?2:tf==nt?1:0));K(63,cb*8+min(nk,7));K(64,cb*4+inb*2+(j1<o[0]));}
static void softplaces(const Q3&Q,int i,i64 a,int m,int si,int bs,float W,S3&S,vector<u64>&f){auto&o=S.so[i];if(o.empty()){K(40,0);return;}auto&mt=S.mt;auto&t=Q.t[i];float v=0;int bj=o[0].j;for(auto&z:o)if(z.v>v){v=z.v;bj=z.j;}u32 tw=g.tok[a+bj],tx=g.s1[tw];int bv=bin(v,T_mx,13);K(40,1+bv*16+bin(v/(g.bg[t.s1]+1e-7f),T_li,11));K(41,bin(o[0].j,T_pos,9));K(42,g.cls[tw]?2u+g.cls[tw]:tw<g.topw?16+tw:(g.flg[a+bj]&2)?8u:7u);
    u32 ds[5];int nd=0;for(auto&z:o){u32 x=g.s1[g.tok[a+z.j]];bool old=false;for(int k=0;k<nd;++k)old|=ds[k]==x;if(!old&&nd<4)ds[nd++]=x;}K(50,nd*8+min<int>(o.size(),7));
    int tf=1;for(auto&u:S.bg)if(u.first==tx)tf=u.second;float x=(1+log((float)tf))*g.idf[tx];int rk=0;for(auto&u:S.bg)if((1+log((float)u.second))*g.idf[u.first]>x+1e-4f)++rk;K(49,rk==0?0:rk==1?1:rk==2?2:rk<=4?3:rk<=9?4:5);
    int best=99,bk=-1;bool inb=false;float bc=0;for(auto&z:o){for(int y=max(0,z.j-12);y<min(m,z.j+13);++y)if(mt[y]>=0&&Q.t[mt[y]].w>2.2f&&abs(y-z.j)<abs(best)){best=y-z.j;bk=mt[y];}if((int)S.sid[z.j]==bs&&S.sc[bs]>0)inb=true;bc=max(bc,S.sc[S.sid[z.j]]);}
    int rel=bk<0?0:Q.t[bk].p==t.p-1?1:Q.t[bk].p==t.p+1?2:3,cv=inb*8+min(7,(int)(8*bc/max(W,1e-6f)));K(43,dist(best)*4+rel);K(44,cv);K(45,min((int)S.sid[o[0].j],4)*2+(si==1));K(51,cv*16+bv);
    for(size_t k=0;k<o.size()&&k<6;++k){int j=o[k].j;K(46,j?S.sz[j-1]:9u);K(47,j+1<m?((g.flg[a+j+1]&1)?10u:S.sz[j+1]):11u);if(j&&(g.flg[a+j]&1))K(46,10u);for(int z=max(0,j-5);z<min(m,j+6);++z)if(abs(z-j)>1&&S.sz[z]!=7)K(48,S.sz[z]);}}
// features of all terms for passage d -> S.f[i]
static void dkeys(const Q3&Q,u32 d,S3&S){int n=Q.t.size();i64 a=g.off[d];int m=g.off[d+1]-a;S.f.resize(n);S.occ.resize(n);for(auto&o:S.occ)o.clear();S.so.resize(n);for(auto&o:S.so)o.clear();S.mt.assign(m,-1);S.ts.assign(n,0);S.tm.assign(n,0);S.sy.resize(m);S.sid.resize(m);S.U.clear();int si=-1;vector<int>&mt=S.mt;static thread_local vector<int> tf0,tf1;tf0.assign(n,0);tf1.assign(n,0);static thread_local vector<u8> fl;fl.assign(n,0);
    for(int j=0;j<m;++j){u32 t=g.tok[a+j],x1=g.s1[t],x2=g.s2[t];u8 F=g.flg[a+j];if((F&1)||si<0)++si;S.sid[j]=si;S.U.push_back(x1);if(u32 z=S.slot[x1]){const float*r=&S.mat[z*n];for(int i=0;i<n;++i)if(r[i]>0){S.ts[i]+=r[i];S.tm[i]=max(S.tm[i],r[i]);S.so[i].push_back({j,r[i]});}}
        for(int i=0;i<n;++i)if(Q.t[i].s2==x2){mt[j]=i;S.occ[i].push_back(j);if(Q.t[i].s1==x1)++tf1[i];if(Q.t[i].s0==t)++tf0[i];u8 z=0;if((F&2)&&!(F&1))z|=1;if(F&4)z|=2;if(F&8)z|=4;if(F&16)z|=8;if(F&32)z|=16;if(F&1)z|=32;fl[i]|=z;break;}
        S.sy[j]=mt[j]>=0?(Q.t[mt[j]].w>2.2f?0u:1u):g.cls[t]?2u+g.cls[t]:t<g.topw?16+t:(F&2)?8u:7u;}
    ++si;sort(S.U.begin(),S.U.end());S.bg.clear();for(size_t i=0;i<S.U.size();){size_t e=i;while(e<S.U.size()&&S.U[e]==S.U[i])++e;S.bg.push_back({S.U[i],(int)(e-i)});i=e;}
    S.sc.assign(max(si,1),0.f);{vector<u8> seen(n);int cs=-1;for(int j=0;j<m;++j){if((int)S.sid[j]!=cs){cs=S.sid[j];fill(seen.begin(),seen.end(),0);}int i=mt[j];if(i>=0&&!seen[i]){seen[i]=1;S.sc[cs]+=Q.t[i].w;}}}int bs=max_element(S.sc.begin(),S.sc.end())-S.sc.begin();int lb=bin(m,T_len,5);float W=0;for(auto&z:Q.t)W+=z.w;
    S.sz=S.sy;for(int i=0;i<n;++i){auto&o=S.so[i];if(!S.occ[i].empty()||S.tm[i]<LIFT*(g.bg[Q.t[i].s1]+1e-7f)){o.clear();continue;}size_t k=0;for(auto&z:o)if(z.v>=SHARE*S.tm[i]&&mt[z.j]<0)o[k++]=z;o.resize(k);for(auto&z:o)S.sz[z.j]=Q.t[i].w>2.2f?12:13;}
    for(int i=0;i<n;++i){auto&f=S.f[i];f.clear();auto&o=S.occ[i];auto&t=Q.t[i];float lr=log((S.ts[i]/max(m,1)+1e-6f)/(g.bg[t.s1]+1e-6f));int b1=bin(lr,T_lr,13),b2=bin(S.tm[i],T_mx,13);
        if(o.empty()){K(20,lb);K(21,b1);K(22,b2);K(23,min(4,(int)(5*S.sc[bs]/max(W,1e-6f))));softplaces(Q,i,a,m,si,bs,W,S,f);siblings(Q,i,a,m,bs,S,f);sort(f.begin(),f.end());f.erase(unique(f.begin(),f.end()),f.end());continue;}
        int tf=o.size();K(24,tfb(tf)*6+lb);K(25,bin(o[0],T_pos,9));K(26,tf0[i]?0:tf1[i]?1:2);K(27,b1);K(28,b2);float x=(1+log((float)tf))*t.w;int rk=0;for(auto&u:S.bg)if((1+log((float)u.second))*g.idf[u.first]>x+1e-4f)++rk;K(29,rk==0?0:rk==1?1:rk==2?2:rk<=4?3:rk<=9?4:5);
        int best=99,bj=-1;bool inb=false;float bc=0;for(int j:o){for(int z=max(0,j-12);z<min(m,j+13);++z)if(mt[z]>=0&&mt[z]!=i&&Q.t[mt[z]].w>2.2f&&abs(z-j)<abs(best)){best=z-j;bj=mt[z];}if((int)S.sid[j]==bs)inb=true;bc=max(bc,S.sc[S.sid[j]]);}
        int db=dist(best);int rel=bj<0?0:Q.t[bj].p==t.p-1?1:Q.t[bj].p==t.p+1?2:3;K(30,db*4+rel);K(31,inb*8+min(7,(int)(8*bc/max(W,1e-6f))));K(32,min((int)S.sid[o[0]],4)*2+(si==1));for(int z=0;z<6;++z)if(fl[i]>>z&1)K(33,z);
        for(size_t k=0;k<o.size()&&k<6;++k){int j=o[k];K(34,j?S.sy[j-1]:9u);K(35,j+1<m?((g.flg[a+j+1]&1)?10u:S.sy[j+1]):11u);if(j&&(g.flg[a+j]&1))K(34,10u);for(int z=max(0,j-5);z<min(m,j+6);++z)if(abs(z-j)>1&&S.sy[z]!=7)K(36,S.sy[z]);}
        rivals(Q,i,a,m,bs,S,f);
        sort(f.begin(),f.end());f.erase(unique(f.begin(),f.end()),f.end());}}
struct Dict{vector<u64> k;vector<u32> v;u64 mask=0;void build(const u64*a,i64 n){u64 c=1;while(c<(u64)n*4)c<<=1;k.assign(c,~0ull);v.assign(c,0);mask=c-1;for(i64 i=0;i<n;++i){u64 h=hash(a[i])&mask;while(k[h]!=~0ull)h=(h+1)&mask;k[h]=a[i];v[h]=i;}}
    static u64 hash(u64 x){x^=x>>31;x*=0x9E3779B97F4A7C15ull;x^=x>>29;return x;}int find(u64 x)const{u64 h=hash(x)&mask;while(k[h]!=~0ull){if(k[h]==x)return v[h];h=(h+1)&mask;}return -1;}}dq,dd;
extern "C" void p3_dict(const u64*a,i64 n,const u64*b,i64 m){dq.build(a,n);dd.build(b,m);}
static i64 top(vector<vector<u64>>&P,i64 F,i64 minc,u64*out,int T){const int S=64;vector<vector<pair<i64,u64>>> C(S);
    #pragma omp parallel for schedule(dynamic,1) num_threads(T)
    for(int s=0;s<S;++s){vector<u64> a;for(auto&v:P)for(u64 x:v)if((Dict::hash(x)>>58)==(u64)s)a.push_back(x);sort(a.begin(),a.end());for(size_t i=0;i<a.size();){size_t e=i;while(e<a.size()&&a[e]==a[i])++e;if((i64)(e-i)>=minc)C[s].push_back({-(i64)(e-i),a[i]});i=e;}}
    vector<pair<i64,u64>> c;for(auto&v:C)c.insert(c.end(),v.begin(),v.end());sort(c.begin(),c.end());F=min<i64>(F,c.size());for(i64 i=0;i<F;++i)out[i]=c[i].second;return F;}
extern "C" void p3_vocab(const i64*qo,const u32*qt,i64 nq,i64 nd,const i64*co,const u32*cd,i64 Fq,i64 mq,u64*oq,i64 Fd,i64 md,u64*od,i64*res,int T){vector<vector<u64>> A(T),B(T);
    #pragma omp parallel num_threads(T)
    {int t=omp_get_thread_num();Q3 Q;S3 S;vector<u64> f;
    #pragma omp for schedule(dynamic,64)
    for(i64 q=0;q<nq;++q){mkq(qo,qt,q,Q,S);for(size_t i=0;i<Q.t.size();++i){qkeys(Q,i,f);A[t].insert(A[t].end(),f.begin(),f.end());}if(q<nd)for(i64 r=co[q];r<co[q+1];++r){dkeys(Q,cd[r],S);for(auto&v:S.f)B[t].insert(B[t].end(),v.begin(),v.end());}}}
    res[0]=top(A,Fq,mq,oq,T);res[1]=top(B,Fd,md,od,T);}
static void look(const Dict&D,const vector<u64>&f,vector<u32>&o){o.clear();for(u64 x:f){int i=D.find(x);if(i>=0)o.push_back(i);}sort(o.begin(),o.end());}
static bool same_question(const i64*qo,const u32*qt,i64 nq){if(nq<2||nq>4096)return false;i64 n=qo[1]-qo[0];for(i64 q=1;q<nq;++q){if(qo[q+1]-qo[q]!=n||memcmp(qt+qo[q],qt+qo[0],n*4))return false;}return true;}
static void project(const Q3&Q,const float*M,int Fd,vector<u64>&f,vector<u32>&xq,vector<float>&v){int nt=Q.t.size();v.assign((size_t)nt*Fd,0.f);for(int i=0;i<nt;++i){qkeys(Q,i,f);look(dq,f,xq);float*r=&v[(size_t)i*Fd];for(u32 y:xq){const float*m=M+(size_t)y*Fd;for(int j=0;j<Fd;++j)r[j]+=m[j];}}}
extern "C" void p3_score(const i64*qo,const u32*qt,i64 nq,const i64*co,const u32*cd,const float*M,int Fd,float*out,int T){
    const bool one=same_question(qo,qt,nq);vector<float> V;if(one){Q3 Q;S3 S;vector<u64> f;vector<u32> xq;mkq(qo,qt,0,Q,S);project(Q,M,Fd,f,xq,V);}
    #pragma omp parallel num_threads(T)
    {Q3 Q;static thread_local S3 S;vector<u64> f;vector<u32> xq,xd;vector<float> v;
    #pragma omp for schedule(dynamic,1)
    for(i64 q=0;q<nq;++q){mkq(qo,qt,q,Q,S);int nt=Q.t.size();if(!one)project(Q,M,Fd,f,xq,v);const float*w=one?V.data():v.data();
        for(i64 r=co[q];r<co[q+1];++r){dkeys(Q,cd[r],S);float s=0;for(int i=0;i<nt;++i){look(dd,S.f[i],xd);const float*z=w+(size_t)i*Fd;for(u32 x:xd)s+=z[x];}out[r]=s;}}}}
// CSR layout for the term block. Units: distinct query terms, uo[q]..uo[q+1]. Row index of (unit u of q, candidate c) = ub[q] + (u-uo[q])*n_q + c.
extern "C" void p3_units(const i64*qo,const u32*qt,i64 nq,i64*uo,int T){
    #pragma omp parallel num_threads(T)
    {Q3 Q;S3 S;
    #pragma omp for schedule(dynamic,64)
    for(i64 q=0;q<nq;++q){mkq(qo,qt,q,Q,S);uo[q+1]=Q.t.size();}}
    uo[0]=0;for(i64 q=0;q<nq;++q)uo[q+1]+=uo[q];}
extern "C" void p3_qrows(const i64*qo,const u32*qt,i64 nq,const i64*uo,i64*xo,u32*xi,int T){
    #pragma omp parallel num_threads(T)
    {Q3 Q;S3 S;vector<u64> f;vector<u32> o;
    #pragma omp for schedule(dynamic,64)
    for(i64 q=0;q<nq;++q){mkq(qo,qt,q,Q,S);for(size_t i=0;i<Q.t.size();++i){qkeys(Q,i,f);look(dq,f,o);if(!xi)xo[uo[q]+i+1]=o.size();else copy(o.begin(),o.end(),xi+xo[uo[q]+i]);}}}
    if(!xi){xo[0]=0;for(i64 u=0;u<uo[nq];++u)xo[u+1]+=xo[u];}}
extern "C" void p3_rows(const i64*qo,const u32*qt,i64 nq,const i64*co,const u32*cd,const i64*ub,i64*ro,u32*ri,int T){
    #pragma omp parallel num_threads(T)
    {Q3 Q;S3 S;vector<u32> o;
    #pragma omp for schedule(dynamic,32)
    for(i64 q=0;q<nq;++q){mkq(qo,qt,q,Q,S);int nt=Q.t.size();i64 n=co[q+1]-co[q];for(i64 c=0;c<n;++c){dkeys(Q,cd[co[q]+c],S);for(int i=0;i<nt;++i){look(dd,S.f[i],o);i64 r=ub[q]+i*n+c;if(!ri)ro[r+1]=o.size();else copy(o.begin(),o.end(),ri+ro[r]);}}}}
    if(!ri){ro[0]=0;for(i64 r=0;r<ub[nq];++r)ro[r+1]+=ro[r];}}
}
