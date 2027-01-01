// Sparse (query,passage) feature rows + conditional-logit Newton statistics. Lab engine.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <omp.h>
#include <vector>
namespace fx{
using namespace std;
typedef uint32_t u32; typedef int64_t i64; typedef uint8_t u8; typedef uint64_t u64_;
static const u32 NO=0xffffffffu;
struct G { const u32*tok;const i64*off;const u8*flg;const u32*s1,*s2;const float*idf;i64 nd; } g;   // idf by stem1 id
extern "C" void fx_init(const u32*tok,const i64*off,const u8*flg,const u32*s1,const u32*s2,const float*idf,i64 nd){g={tok,off,flg,s1,s2,idf,nd};}
struct PT { const i64*ptr;const u32*d;const float*v;const float*bg;i64 nq; } M1={0,0,0,0,0};     // CSR by query stem1 id
extern "C" void fx_m1(const i64*ptr,const u32*d,const float*v,const float*bg,i64 nq){M1={ptr,d,v,bg,nq};}
struct EX{const u64_*hk;const float*hv;u64_ mask;const float*E;int dim;i64 nE;const u8*verb;}ex={0,0,0,0,0,0,0};      // bigram PMI hash, topical stem vectors, verb flags
extern "C" void fx_ex(const u64_*hk,const float*hv,u64_ cap,const float*E,int dim,i64 nE,const u8*verb){ex={hk,hv,cap-1,E,dim,nE,verb};}
static inline float pmi(u32 a,u32 b){u64_ k=(u64_)a<<32|b,x=k;x^=x>>31;x*=0x9E3779B97F4A7C15ull;x^=x>>29;x&=ex.mask;while(ex.hk[x]!=~0ull){if(ex.hk[x]==k)return ex.hv[x];x=(x+1)&ex.mask;}return 0;}
const int8_t*askt=0;
extern "C" void fx_ask(const int8_t*a){askt=a;}
// stored rows: one-hot features as ascending ids (repeated when several question words fall into the same bin), linear features as a short dense vector
struct Rows { vector<i64> ptr; vector<uint16_t> idx; vector<float> val; };
struct Set { vector<Rows> part; vector<i64> qo; i64 nq,nr; vector<pair<int,i64>> where; vector<u32> dn; int nb=0; };
static inline int bin(float x,const float*t,int n){int i=0;while(i<n&&x>=t[i])++i;return i;}
static const float T_idf[]={1.2f,2.2f,3.2f,4.5f,6.f,8.f,10.f}; static const float T_len[]={25,40,60,85,120}; static const float T_pos[]={1,2,3,5,9,17,33,65,100};
static const float T_cov[]={.1f,.2f,.3f,.4f,.5f,.6f,.7f,.8f,.9f,.97f,.9999f};
static int tfb(int t){return t<=4?t:t<=6?5:t<=9?6:7;}
enum { TOPW=256, G1=0, G2=G1+8*8*6, G3=G2+80, G4=G3+32, G5=G4+40, G6=G5+48, G7=G6+2*TOPW, G8=G7+48, G9=G8+96, G10=G9+12, G11=G10+12*3, G12=G11+12*3, G13=G12+16, G14=G13+20, G15=G14+40, G16=G15+4, G17=G16+16*14, G18=G17+16*14, G19=G18+4, G20=G19+48, G21=G20+36, G22=G21+48+8, G23=G22+80+16, G24=G23+48+24, G25=G24+80, G26=G25+48, G27=G26+36, G28=G27+56, G29=G28+16, G30=G29+80, G31=G30+36, G32=G31+24, G33=G32+10, G34=G33+12, G35=G34+48, G36=G35+4, NF=G36+56*30 };
static const float T_lr[]={-4,-3,-2.2f,-1.5f,-.9f,-.4f,0,.4f,.9f,1.5f,2.2f,3.f,4.f}; static const float T_mx[]={.0005f,.001f,.002f,.005f,.01f,.02f,.04f,.08f,.14f,.22f,.35f,.5f,.7f};
extern "C" int fx_dim(){return NF;}
struct AX{const float*v;int A,nb;const float*e;}ax={0,0,0,0};      // extra dense columns, nb quantile edges each -> nb+1 bins + linear term
extern "C" void fx_aux(const float*v,int A,int nb,const float*e){ax={v,A,nb,e};}
static const u64_*fmD=0;static const u32*fmQ=0;extern "C" void fx_fmt(const u64_*d,const u32*q){fmD=d;fmQ=q;}   // format masks of passages (by doc) and of the questions of the next fx_make call
struct QT { u32 s0,s1,s2; int ib; float w; };
struct Scr { vector<pair<u32,int>> bg_; vector<u32> srt; vector<u32> slot,used; vector<float> mat,ts,tm; vector<int> tf,tf0,tf2,first,nsent,lasts; vector<u32> mpos,mterm,ctx; vector<pair<u32,float>> row; };
static void setm(const vector<QT>&Q,Scr&S){int n=Q.size();if((i64)S.slot.size()<max<i64>(M1.nq,1)){S.slot.assign(max<i64>(M1.nq,1),0);S.used.clear();}for(u32 x:S.used)S.slot[x]=0;S.used.clear();S.mat.assign(n,0.f);
    if(M1.ptr)for(int i=0;i<n;++i)for(i64 z=M1.ptr[Q[i].s1];z<M1.ptr[Q[i].s1+1];++z){u32 x=M1.d[z];if(x==Q[i].s1)continue;if(!S.slot[x]){S.used.push_back(x);S.slot[x]=S.used.size();S.mat.resize((S.used.size()+1)*n,0.f);}S.mat[S.slot[x]*n+i]=M1.v[z];}}
static void feat(const vector<QT>&Q,const vector<int>&seq,u32 d,float bm,Scr&S){
    auto&R=S.row;R.clear();int n=Q.size();auto add=[&](int i,float v=1){R.push_back({(u32)i,v});};
    i64 a=g.off[d],b=g.off[d+1];int m=b-a;S.tf.assign(n,0);S.tf0.assign(n,0);S.tf2.assign(n,0);S.first.assign(n,-1);S.nsent.assign(n,0);S.lasts.assign(n,-1);S.ts.assign(n,0);S.tm.assign(n,0);S.mpos.clear();S.mterm.clear();S.ctx.clear();
    vector<u8> fl(n,0);int sent=-1,ndig=0;float bestc=0,curc=0;vector<int> insent(n,-1);float W=0;for(auto&t:Q)W+=t.w;
    for(int j=0;j<m;++j){u32 t=g.tok[a+j];u8 f=g.flg[a+j];if((f&1)||sent<0){++sent;curc=0;}u32 x2=g.s2[t],x1=g.s1[t];if(u32 z=S.slot[x1]){const float*r=&S.mat[z*n];for(int i=0;i<n;++i){S.ts[i]+=r[i];S.tm[i]=max(S.tm[i],r[i]);}}
        for(int i=0;i<n;++i)if(Q[i].s2==x2){if(Q[i].s1==x1){++S.tf[i];if(Q[i].s0==t)++S.tf0[i];}else ++S.tf2[i];
            if(S.first[i]<0)S.first[i]=j;if(S.lasts[i]!=sent){S.lasts[i]=sent;++S.nsent[i];curc+=Q[i].w;if(curc>bestc)bestc=curc;}
            u8 z=0;if((f&2)&&!(f&1))z|=1;if(f&4)z|=2;if(f&8)z|=4;if(f&16)z|=8;if(f&32)z|=16;if(f&1)z|=32;fl[i]|=z;S.mpos.push_back(j);S.mterm.push_back(i);
            if(Q[i].ib>=3){u32 pv=j?g.tok[a+j-1]:NO,nx=j+1<m?g.tok[a+j+1]:NO;if(pv<TOPW)S.ctx.push_back(G6+pv);if(nx<TOPW)S.ctx.push_back(G6+TOPW+nx);}break;}}
    ++sent;int lb=bin(m,T_len,5);float cov=0;
    for(int i=0;i<n;++i){int ib=Q[i].ib,tf=S.tf[i]+S.tf2[i];add(G1+ib*48+tfb(tf)*6+lb);int qp=i==0?0:i==n-1?1:2;add(G7+(qp*2+(tf>0))*8+ib);add(G8+(min(n,6)-1)*16+(tf>0)*8+ib);
        if(tf){cov+=Q[i].w;add(G2+ib*10+bin(S.first[i],T_pos,9));add(G3+ib*4+(S.tf0[i]?0:S.tf[i]?1:2));float fr=float(S.nsent[i])/sent;add(G4+ib*5+(sent==1?4:fr>=.99f?3:fr>=.5f?2:fr>=.25f?1:0));for(int z=0;z<6;++z)if(fl[i]>>z&1)add(G5+ib*6+z);}}
    sort(S.ctx.begin(),S.ctx.end());S.ctx.erase(unique(S.ctx.begin(),S.ctx.end()),S.ctx.end());for(u32 x:S.ctx)add(x);
    int nb=n<=2?0:n<=4?1:2;add(G9+bin(cov/max(W,1e-6f),T_cov,11));add(G10+nb*12+bin(bestc/max(W,1e-6f),T_cov,11));
    // smallest window covering all matched distinct content terms
    int need=0;vector<int> c(n,0);for(int i=0;i<n;++i)if(S.tf[i]+S.tf2[i]&&Q[i].ib>=2)++need;
    if(need>=2){int have=0,bw=1<<20;size_t l=0;for(size_t r=0;r<S.mpos.size();++r){int i=S.mterm[r];if(Q[i].ib<2)continue;if(c[i]++==0)++have;while(have==need){while(Q[S.mterm[l]].ib<2)++l;bw=min(bw,(int)S.mpos[r]-(int)S.mpos[l]+1);if(--c[S.mterm[l]]==0)--have;++l;}}
        int ex=bw-need;int z=ex<=0?0:ex==1?1:ex==2?2:ex<=4?3:ex<=7?4:ex<=11?5:ex<=17?6:ex<=27?7:ex<=45?8:9;add(G11+min(need-2,2)*12+z);}else add(G11+(need?10:11));
    // adjacent query pairs
    for(size_t k=0;k+1<seq.size();++k){int x=seq[k],y=seq[k+1];if(x<0||y<0||x==y)continue;int cl=(Q[x].ib>=3)+(Q[y].ib>=3);int best=99;if(S.first[x]>=0&&S.first[y]>=0)for(size_t r=0;r<S.mpos.size();++r)if((int)S.mterm[r]==x)for(size_t s=0;s<S.mpos.size();++s)if((int)S.mterm[s]==y){int dd=(int)S.mpos[s]-(int)S.mpos[r];int v=dd==1?0:(dd>1&&dd<=3)?1:abs(dd)<=8?2:3;best=min(best,v);}
        if(best<99)add(G12+cl*4+best);}
    add(G13+min(19,m/10));
    int qm=0,dol=0,yr=0,num=0,i_=0;(void)ndig;for(int j=0;j<m;++j){u8 f=g.flg[a+j];if(f&128)++dol;}
    add(G14+min(dol,3));(void)qm;(void)yr;(void)num;(void)i_;{int s=min(sent,9);add(G14+8+s);u8 f0=m?g.flg[a]:0;add(G14+20+((f0&2)?0:1));}
    {float bs=0;for(int i=0;i<n;++i){float f=S.tf[i];bs+=Q[i].w*f*1.6f/(f+.6f*(.4f+.6f*m/57.4f));}(void)bm;add(G15,bs);add(G15+1,bs/max(W,1e-6f));}
    // aboutness: rank of each matched term by tf*idf inside the passage, matched share of the passage's mass
    {auto&v=S.srt;v.clear();for(int j=0;j<m;++j)v.push_back(g.s1[g.tok[a+j]]);sort(v.begin(),v.end());auto&U=S.bg_;U.clear();for(size_t i=0;i<v.size();){size_t e=i;while(e<v.size()&&v[e]==v[i])++e;U.push_back({v[i],(int)(e-i)});i=e;}
        float tot=0,mat=0,topu=0;for(auto&u:U){float x=(1+log((float)u.second))*g.idf[u.first];tot+=x*x;bool q=false;for(int i=0;i<n;++i)if(Q[i].s1==u.first)q=true;if(q)mat+=x*x;else topu=max(topu,x);}
        for(int i=0;i<n;++i)if(S.tf[i]){float x=(1+log((float)S.tf[i]))*Q[i].w;int rk=0;for(auto&u:U)if((1+log((float)u.second))*g.idf[u.first]>x+1e-4f)++rk;add(G19+Q[i].ib*6+(rk==0?0:rk==1?1:rk==2?2:rk<=4?3:rk<=9?4:5));}
        static const float T_sh[]={.02f,.05f,.1f,.15f,.2f,.27f,.35f,.45f,.55f,.7f,.85f};add(G20+nb*12+bin(mat/max(tot,1e-6f),T_sh,11));
        int bs=0;float bc=-1;int bl=0;{int st=0;float c0=0;vector<u8> seen(n,0);int si=-1;size_t r=0;for(int j=0;j<=m;++j){bool nw=j==m||(g.flg[a+j]&1)||j==0;if(nw){if(si>=0&&c0>bc+1e-6f){bc=c0;bs=si;bl=j-st;}++si;st=j;c0=0;fill(seen.begin(),seen.end(),0);if(j==m)break;}while(r<S.mpos.size()&&(int)S.mpos[r]==j){int i=S.mterm[r];if(!seen[i]){seen[i]=1;c0+=Q[i].w;}++r;}}}
        add(G21+min(bs,3)*12+bin(bc/max(W,1e-6f),T_cov,11));static const float T_sl[]={4,8,12,18,25,35,50};add(G21+48+bin(bl,T_sl,7));
        int hr=0;for(int i=1;i<n;++i)if(Q[i].w>Q[hr].w)hr=i;if(n){int tf=S.tf[hr]+S.tf2[hr];if(tf){add(G22+tfb(tf)*10+bin(S.first[hr],T_pos,9));int pvc=0,nxc=0,cnt=0;for(size_t r=0;r<S.mpos.size();++r)if((int)S.mterm[r]==hr){int j=S.mpos[r];++cnt;auto cap=[&](int k){if(k<0||k>=m)return false;u32 t=g.tok[a+k];u8 f=g.flg[a+k];if(!(f&2)||(k>j&&(f&1)))return false;for(int i=0;i<n;++i)if(Q[i].s2==g.s2[t])return false;return t>=100;};pvc+=cap(j-1);nxc+=cap(j+1);}
                add(G22+80+(pvc==0?0:pvc*2<cnt?1:pvc<cnt?2:3));add(G22+84+(nxc==0?0:nxc*2<cnt?1:nxc<cnt?2:3));int ur=topu>(1+log((float)tf))*Q[hr].w?1:0;add(G22+88+ur);}
            int miss=0,nc=0;for(int i=0;i<n;++i)if(Q[i].ib>=2){++nc;if(!(S.tf[i]+S.tf2[i]))++miss;}add(G23+min(nc,5)*8+min(miss,3)*2+(S.tf[hr]+S.tf2[hr]>0));add(G23+48+min(lb,5)*4+(cov>=W*.999f?3:cov>=W*.75f?2:cov>=W*.5f?1:0));}
    }
    if(ex.E){int D=ex.dim;static thread_local vector<float> c,own;c.assign(D,0.f);for(auto&u:S.bg_)if(u.first<ex.nE){float x=(1+log((float)u.second))*g.idf[u.first];const float*e=ex.E+(size_t)u.first*D;for(int k=0;k<D;++k)c[k]+=x*e[k];}
        static const float T_ce[]={0.f,.08f,.16f,.24f,.32f,.4f,.5f,.6f,.72f};float cq=0;
        for(int i=0;i<n;++i){int oc=S.tf[i]+S.tf2[i];if(!oc||Q[i].s1>=ex.nE)continue;const float*e=ex.E+(size_t)Q[i].s1*D;float x=S.tf[i]?(1+log((float)S.tf[i]))*Q[i].w:0,dt=0,nn=0;for(int k=0;k<D;++k){float y=c[k]-x*e[k];dt+=y*e[k];nn+=y*y;}cq=dt/sqrt(nn+1e-9f);add(G24+Q[i].ib*10+bin(cq,T_ce,9));}
        // binding: is every occurrence of the term locked into a collocation with an unmatched neighbour?   verb distance inside the sentence
        for(int i=0;i<n;++i){if(!(S.tf[i]+S.tf2[i]))continue;float free_=99;int vd=99;for(size_t r=0;r<S.mpos.size();++r)if((int)S.mterm[r]==i){int j=S.mpos[r];auto un=[&](int k){for(size_t z=0;z<S.mpos.size();++z)if((int)S.mpos[z]==k)return false;return true;};float b=0;if(j>0&&!(g.flg[a+j]&1)&&un(j-1))b=max(b,pmi(g.tok[a+j-1],g.tok[a+j]));if(j+1<m&&!(g.flg[a+j+1]&1)&&un(j+1))b=max(b,pmi(g.tok[a+j],g.tok[a+j+1]));free_=min(free_,b);
                for(int k=j+1;k<m&&k<j+12&&!(g.flg[a+k]&1);++k)if(ex.verb[g.tok[a+k]]){vd=min(vd,k-j);break;}}
            static const float T_pm[]={1.f,3.f,5.f,7.f,9.f};add(G25+Q[i].ib*6+bin(free_,T_pm,5));int v=vd==99?0:vd==1?1:vd==2?2:vd==3?3:vd<=5?4:vd<=8?5:6;add(G27+Q[i].ib*7+v);}
        for(size_t k=0;k+1<seq.size();++k){int x=seq[k],y=seq[k+1];if(x<0||y<0||x==y)continue;float pm=pmi(Q[x].s0,Q[y].s0);static const float T_pq[]={1.f,2.5f,4.f,6.f,8.f};int st=5;if(S.first[x]>=0&&S.first[y]>=0){st=4;for(size_t r=0;r<S.mpos.size();++r)if((int)S.mterm[r]==x)for(size_t z=0;z<S.mpos.size();++z)if((int)S.mterm[z]==y){int dd=(int)S.mpos[z]-(int)S.mpos[r];int v=dd==1?0:(dd>1&&dd<=3)?1:abs(dd)<=8?2:3;st=min(st,v);}}add(G26+bin(pm,T_pq,5)*6+st);}
    }
    if(askt){static const float T_ak[]={-5.f,-4.f,-3.2f,-2.5f,-1.9f,-1.3f,-.7f,0.f,.8f};static const float T_as[]={.03f,.08f,.14f,.2f,.28f,.36f,.45f,.55f,.65f,.78f,.9f};static thread_local vector<pair<float,int>> ak;ak.clear();float su=0,sm=0,lu=0,ls=0,mu=-9;
        // one entry per distinct stem of the passage: (log-odds, matched?)
        static thread_local vector<pair<u32,int>> ts;ts.clear();for(int j=0;j<m;++j)ts.push_back({g.s1[g.tok[a+j]],j});sort(ts.begin(),ts.end());for(size_t i=0;i<ts.size();++i){if(i&&ts[i].first==ts[i-1].first)continue;u32 x=ts[i].first;if(g.idf[x]<2.2f)continue;float l=askt[a+ts[i].second]/16.f,pr=1/(1+exp(-l));bool q=false;for(int k=0;k<n;++k)if(Q[k].s1==x||Q[k].s2==g.s2[g.tok[a+ts[i].second]]){q=true;break;}su+=pr;if(q)sm+=pr;else{lu+=log(1-pr+1e-6f);mu=max(mu,l);}ak.push_back({-l,q});}
        for(int i=0;i<n;++i)if(S.first[i]>=0){float l=askt[a+S.first[i]]/16.f;add(G29+Q[i].ib*10+bin(l,T_ak,9));ls+=l;}
        add(G30+nb*12+bin(sm/max(su,1e-6f),T_as,11));size_t t3=min<size_t>(3,ak.size());partial_sort(ak.begin(),ak.begin()+t3,ak.end());int fl3=0;for(size_t k=0;k<t3;++k)fl3|=ak[k].second<<k;add(G31+nb*8+fl3);add(G32+bin(mu,T_ak,9));static const float T_su[]={.3f,.6f,.9f,1.2f,1.5f,1.8f,2.2f,2.6f,3.2f,4.f,5.f};add(G33+bin(su,T_su,11));add(G34+bin(sm/max(su,1e-6f),T_as,11)*4+(mu<-1.3f?0:mu<-.3f?1:mu<.6f?2:3));add(G35,lu);add(G35+1,sm);add(G35+2,ls/max(1,n));add(G35+3,sm/max(su,1e-6f));}
    if(M1.ptr){float l1=0,l2=0;for(int i=0;i<n;++i){float bgq=M1.bg[Q[i].s1]+1e-6f,ti=S.ts[i]/max(m,1);int pr=(S.tf[i]+S.tf2[i]>0)*8+Q[i].ib;add(G16+pr*14+bin(log((ti+1e-6f)/bgq),T_lr,13));add(G17+pr*14+bin(S.tm[i],T_mx,13));
        float self=.6f*S.tf[i]/max(m,1);l1+=log(.1f*bgq+.9f*(ti+self));l2+=log(.5f*bgq+.5f*(ti+self));}add(G18,l1);add(G18+1,l2);add(G18+2,l1/n);}
}
static void mkq(const u32*q0,int n,vector<QT>&Q,vector<int>&seq){Q.clear();seq.clear();for(int j=0;j<n;++j){u32 t=q0[j];if(t==NO){seq.push_back(-1);continue;}u32 x=g.s1[t];int z=-1;for(size_t i=0;i<Q.size();++i)if(Q[i].s1==x)z=i;if(z<0){z=Q.size();float w=g.idf[x];Q.push_back({t,x,g.s2[t],bin(w,T_idf,7),w});}seq.push_back(z);}}
static inline bool linear(u32 x,int nb){return (x>=(u32)G15&&x<(u32)G16)||(x>=(u32)G18&&x<(u32)G19)||(x>=(u32)G35&&x<(u32)G36)||(x>=(u32)NF&&(int)((x-NF)%(nb+2))==nb+1);}
extern "C" void* fx_make(const i64*qo,const u32*qt,i64 nq,const i64*co,const u32*cd,const float*bm,int T){
    Set*S=new Set;S->nq=nq;S->nr=co[nq];S->qo.assign(co,co+nq+1);S->part.resize(T);S->where.resize(nq);S->nb=ax.nb;const int m=NF+ax.A*(ax.nb+2);vector<int> pos(m,-1);for(int x=0;x<m;++x)if(linear(x,ax.nb)){pos[x]=S->dn.size();S->dn.push_back(x);}const size_t D=S->dn.size();
    #pragma omp parallel num_threads(T)
    {int t=omp_get_thread_num();Rows&R=S->part[t];R.ptr.push_back(0);static thread_local Scr s;vector<QT> Q;vector<int> seq;
    #pragma omp for schedule(dynamic,16)
    for(i64 q=0;q<nq;++q){mkq(qt+qo[q],qo[q+1]-qo[q],Q,seq);setm(Q,s);S->where[q]={t,(i64)R.ptr.size()-1};
        for(i64 r=co[q];r<co[q+1];++r){feat(Q,seq,cd[r],bm[r],s);for(int c=0;c<ax.A;++c){float v=ax.v[r*ax.A+c];int b0=NF+c*(ax.nb+2);s.row.push_back({(u32)(b0+bin(v,ax.e+c*ax.nb,ax.nb)),1.f});s.row.push_back({(u32)(b0+ax.nb+1),v});}if(fmD&&fmQ){u64_ dm=fmD[cd[r]];u32 qm=fmQ[q];for(u32 a=qm;a;a&=a-1){int x=__builtin_ctz(a);for(u64_ b=dm;b;b&=b-1)s.row.push_back({(u32)(G36+x*56+__builtin_ctzll(b)),1.f});}}
            size_t b=R.idx.size();R.val.resize(R.val.size()+D,0.f);float*v=R.val.data()+R.val.size()-D;for(auto&x:s.row){int k=pos[x.first];if(k<0)R.idx.push_back(x.first);else v[k]+=x.second;}sort(R.idx.begin()+b,R.idx.end());R.ptr.push_back(R.idx.size());}}
    R.idx.shrink_to_fit();R.val.shrink_to_fit();}
    return S;}
extern "C" void fx_free(void*h){delete (Set*)h;}
struct View{const uint16_t*a;int n;const float*v;};
static inline View row(const Set&S,const Rows&R,i64 r){return {R.idx.data()+R.ptr[r],(int)(R.ptr[r+1]-R.ptr[r]),R.val.data()+r*S.dn.size()};}
static inline double dot(const View&x,const double*w,const double*wd,int D){double s=0;for(int i=0;i<x.n;++i)s+=w[x.a[i]];double z=0;for(int k=0;k<D;++k)z+=wd[k]*x.v[k];return s+z;}
static vector<double> dense(const Set&S,const double*w){vector<double> v(S.dn.size());for(size_t k=0;k<v.size();++k)v[k]=w[S.dn[k]];return v;}
extern "C" void fx_score(void*h,const double*w,float*out,int T){Set&S=*(Set*)h;const int D=S.dn.size();auto wd=dense(S,w);
    #pragma omp parallel for schedule(dynamic,64) num_threads(T)
    for(i64 q=0;q<S.nq;++q){auto [t,r0]=S.where[q];Rows&R=S.part[t];i64 n=S.qo[q+1]-S.qo[q];for(i64 i=0;i<n;++i)out[S.qo[q]+i]=dot(row(S,R,r0+i),w,wd.data(),D);}}
// gradient and curvature sums of one thread; the curvature is kept as one-hot x one-hot above the diagonal, its diagonal, one-hot x linear and linear x linear
struct Acc{int m,D;vector<double> g,gd,OO,dg,OD,DD,mu,md;vector<u32> nz;vector<char> in;
    void init(int m_,int D_,bool curvature){m=m_;D=D_;g.assign(m,0);gd.assign(D,0);mu.assign(m,0);md.assign(D,0);in.assign(m,0);if(curvature){OO.assign((size_t)m*m,0);dg.assign(m,0);OD.assign((size_t)m*D,0);DD.assign((size_t)D*D,0);}}
    void grad(const View&x,double c){for(int i=0;i<x.n;++i)g[x.a[i]]+=c;for(int k=0;k<D;++k)gd[k]+=c*x.v[k];}
    void mean(const View&x,double c){for(int i=0;i<x.n;++i){u32 y=x.a[i];if(!in[y]){in[y]=1;nz.push_back(y);}mu[y]+=c;}for(int k=0;k<D;++k)md[k]+=c*x.v[k];}
    void square(const View&x,double c){for(int i=0;i<x.n;++i){const u32 y=x.a[i];dg[y]+=c;double*r=&OO[(size_t)y*m];for(int j=i+1;j<x.n;++j)r[x.a[j]]+=c;double*d=&OD[(size_t)y*D];for(int k=0;k<D;++k)d[k]+=c*x.v[k];}for(int i=0;i<D;++i){double z=c*x.v[i];double*d=&DD[(size_t)i*D];for(int k=0;k<D;++k)d[k]+=z*x.v[k];}}
    void clear(){for(u32 x:nz){mu[x]=0;in[x]=0;}nz.clear();fill(md.begin(),md.end(),0.);}
    void minus_mean_square(){sort(nz.begin(),nz.end());for(size_t i=0;i<nz.size();++i){const u32 x=nz[i];const double v=mu[x];dg[x]-=v*v;double*r=&OO[(size_t)x*m];for(size_t j=i+1;j<nz.size();++j)r[nz[j]]-=v*mu[nz[j]];double*d=&OD[(size_t)x*D];for(int k=0;k<D;++k)d[k]-=v*md[k];}for(int i=0;i<D;++i)for(int k=0;k<D;++k)DD[(size_t)i*D+k]-=md[i]*md[k];}
    void minus_cross(const View&b){for(int i=0;i<b.n;++i){const u32 x=b.a[i];double*r=&OO[(size_t)x*m];for(u32 z:nz){if(x<z)r[z]-=mu[z];else if(z<x)OO[(size_t)z*m+x]-=mu[z];else dg[x]-=2*mu[z];}double*d=&OD[(size_t)x*D];for(int k=0;k<D;++k)d[k]-=md[k];}for(u32 z:nz){double*d=&OD[(size_t)z*D];const double v=mu[z];for(int k=0;k<D;++k)d[k]-=v*b.v[k];}for(int i=0;i<D;++i)for(int k=0;k<D;++k)DD[(size_t)i*D+k]-=md[i]*b.v[k]+b.v[i]*md[k];}};
static void collect(const Set&S,vector<Acc>&A,int m,double*grad,double*hess,int T){const int D=S.dn.size();memset(grad,0,m*8);for(auto&a:A)if(a.m){for(int i=0;i<m;++i)grad[i]+=a.g[i];for(int k=0;k<D;++k)grad[S.dn[k]]+=a.gd[k];}if(!hess)return;
    #pragma omp parallel for num_threads(T) schedule(dynamic,16)
    for(int i=0;i<m;++i){double*r=hess+(size_t)i*m;memset(r,0,m*8);for(auto&a:A)if(a.m){const double*z=&a.OO[(size_t)i*m];for(int j=i;j<m;++j)r[j]+=z[j];}r[i]*=2;for(auto&a:A)if(a.m)r[i]+=a.dg[i];}
    #pragma omp parallel for num_threads(T) schedule(dynamic,16)
    for(int i=0;i<m;++i)for(int j=0;j<i;++j)hess[(size_t)i*m+j]=hess[(size_t)j*m+i];
    for(int k=0;k<D;++k){const u32 y=S.dn[k];for(int i=0;i<m;++i){double v=0;for(auto&a:A)if(a.m)v+=a.OD[(size_t)i*D+k];hess[(size_t)i*m+y]=hess[(size_t)y*m+i]=v;}}
    for(int k=0;k<D;++k)for(int l=0;l<D;++l){double v=0;for(auto&a:A)if(a.m)v+=a.DD[(size_t)k*D+l];hess[(size_t)S.dn[k]*m+S.dn[l]]=v;}}
static const double CUT=1e-4;                                                                      // rows whose curvature weight is below this only enter the gradient
// y: labelled rows; lo: importance offset per row. returns the loss, its gradient and (hess given) the softmax curvature with the labelled rows' shares held fixed
extern "C" double fx_newton(void*h,const double*w,const u8*y,const float*lo,int m,double*grad,double*hess,int T){Set&S=*(Set*)h;const int D=S.dn.size();auto wd=dense(S,w);vector<Acc> A(T);vector<double> L(T,0.);
    #pragma omp parallel num_threads(T)
    {int t0=omp_get_thread_num();Acc&a=A[t0];a.init(m,D,hess!=0);vector<double> s;
    #pragma omp for schedule(dynamic,32)
    for(i64 q=0;q<S.nq;++q){auto [t,r0]=S.where[q];Rows&R=S.part[t];i64 n=S.qo[q+1]-S.qo[q],o=S.qo[q];s.assign(n,0);double mx=-1e300;for(i64 i=0;i<n;++i){s[i]=dot(row(S,R,r0+i),w,wd.data(),D)+lo[o+i];mx=max(mx,s[i]);}
        double Z=0,P=0;for(i64 i=0;i<n;++i){s[i]=exp(s[i]-mx);Z+=s[i];if(y[o+i])P+=s[i];}if(P<=0)continue;L[t0]-=log(P/Z);
        for(i64 i=0;i<n;++i){double p=s[i]/Z,r=y[o+i]?s[i]/P:0;View x=row(S,R,r0+i);if(fabs(p-r)>1e-9)a.grad(x,p-r);if(hess&&p>CUT){a.mean(x,p);a.square(x,p);}}
        if(hess)a.minus_mean_square();a.clear();}}
    collect(S,A,m,grad,hess,T);double l=0;for(double x:L)l+=x;return l;}
// losses along w + a*p from cached scores s0 = Xw, s1 = Xp
extern "C" void fx_line(const float*s0,const float*s1,const u8*y,const float*lo,const i64*co,i64 nq,const double*al,int na,double*out,int T){
    vector<double> L(na,0.);double*l=L.data();
    #pragma omp parallel for reduction(+:l[:na]) schedule(static,256) num_threads(T)
    for(i64 q=0;q<nq;++q)for(int k=0;k<na;++k){double mx=-1e300;for(i64 i=co[q];i<co[q+1];++i)mx=max(mx,(double)s0[i]+al[k]*s1[i]+lo[i]);double Z=0,P=0;for(i64 i=co[q];i<co[q+1];++i){double e=exp((double)s0[i]+al[k]*s1[i]+lo[i]-mx);Z+=e;if(y[i])P+=e;}l[k]-=log(max(P,1e-300)/Z);}
    for(int k=0;k<na;++k)out[k]=L[k];}

// the one-hot part of the stored rows as an id list per row, ascending ids
extern "C" void fx_onehot(void*h,int nb,i64*ro,u32*ri,int T){Set&S=*(Set*)h;(void)nb;
    #pragma omp parallel for schedule(dynamic,64) num_threads(T)
    for(i64 q=0;q<S.nq;++q){auto [t,r0]=S.where[q];Rows&R=S.part[t];i64 n=S.qo[q+1]-S.qo[q];for(i64 i=0;i<n;++i){View x=row(S,R,r0+i);i64 r=S.qo[q]+i;if(!ri)ro[r+1]=x.n;else copy(x.a,x.a+x.n,ri+ro[r]);}}
    if(!ri){ro[0]=0;for(i64 r=0;r<S.nr;++r)ro[r+1]+=ro[r];}}
// score rows on the fly (no feature storage); same feature path as fx_make
extern "C" void fx_direct(const i64*qo,const u32*qt,i64 nq,const i64*co,const u32*cd,const double*w,float*out,int T){
    #pragma omp parallel num_threads(T)
    {static thread_local Scr s;vector<QT> Q;vector<int> seq;vector<double> cw(56);
    #pragma omp for schedule(dynamic,4)
    for(i64 q=0;q<nq;++q){mkq(qt+qo[q],qo[q+1]-qo[q],Q,seq);setm(Q,s);u32 qm=(fmD&&fmQ)?fmQ[q]:0;for(int b=0;b<56;++b){double z=0;for(u32 a=qm;a;a&=a-1)z+=w[G36+__builtin_ctz(a)*56+b];cw[b]=z;}
        for(i64 r=co[q];r<co[q+1];++r){feat(Q,seq,cd[r],0.f,s);double z=0;for(auto&x:s.row)z+=w[x.first]*x.second;for(int c=0;c<ax.A;++c){float v=ax.v[r*ax.A+c];int b0=NF+c*(ax.nb+2);z+=w[b0+bin(v,ax.e+c*ax.nb,ax.nb)]+w[b0+ax.nb+1]*v;}if(qm)for(u64_ b=fmD[cd[r]];b;b&=b-1)z+=cw[__builtin_ctzll(b)];out[r]=z;}}}}
// evidence block: the additive bins of a pair scored with weights that depend on the wording of the question (sum of the rows xi of M)
extern "C" void fx_evidence(const i64*qo,const u32*qt,i64 nq,const i64*co,const u32*cd,const i64*xo,const u32*xi,const float*M,int F,float*out,int T){
    #pragma omp parallel num_threads(T)
    {static thread_local Scr s;vector<QT> Q;vector<int> seq;vector<float> w(F);
    #pragma omp for schedule(dynamic,4)
    for(i64 q=0;q<nq;++q){fill(w.begin(),w.end(),0.f);for(i64 z=xo[q];z<xo[q+1];++z){const float*m=M+(size_t)xi[z]*F;for(int i=0;i<F;++i)w[i]+=m[i];}mkq(qt+qo[q],qo[q+1]-qo[q],Q,seq);setm(Q,s);u32 qm=(fmD&&fmQ)?fmQ[q]:0;
        for(i64 r=co[q];r<co[q+1];++r){feat(Q,seq,cd[r],0.f,s);float z=0;for(auto&x:s.row)z+=w[x.first]*x.second;for(int c=0;c<ax.A;++c)z+=w[NF+c*(ax.nb+2)+bin(ax.v[r*ax.A+c],ax.e+c*ax.nb,ax.nb)];if(qm){u64_ dm=fmD[cd[r]];for(u32 a=qm;a;a&=a-1){const float*f=&w[G36+__builtin_ctz(a)*56];for(u64_ b=dm;b;b&=b-1)z+=f[__builtin_ctzll(b)];}}out[r]=z;}}}}
static double DEPTH=1;                                                                             // ranks up to about this depth count alike
extern "C" void fx_depth(double d){DEPTH=d;}
// smoothed reciprocal rank of the best labelled row: U = d/(d+sum_j c_j sigma((s_j-s_+)/tau)), d = DEPTH. loss = -sum U; gradient, positive curvature surrogate (c sigma(1-sigma)/tau^2/R^2)
extern "C" double fx_rr(void*h,const double*w,const u8*y,const float*lo,int m,double tau,double*grad,double*hess,int T){Set&S=*(Set*)h;const int D=S.dn.size();auto wd=dense(S,w);vector<Acc> A(T);vector<double> L(T,0.);
    #pragma omp parallel num_threads(T)
    {int t0=omp_get_thread_num();Acc&a=A[t0];a.init(m,D,hess!=0);vector<double> s;
    #pragma omp for schedule(dynamic,32)
    for(i64 q=0;q<S.nq;++q){auto [t,r0]=S.where[q];Rows&R=S.part[t];i64 n=S.qo[q+1]-S.qo[q],o=S.qo[q];s.assign(n,0);i64 b=-1;for(i64 i=0;i<n;++i){s[i]=dot(row(S,R,r0+i),w,wd.data(),D);if(y[o+i]&&(b<0||s[i]>s[b]))b=i;}if(b<0)continue;
        double rk=DEPTH;for(i64 i=0;i<n;++i)if(!y[o+i])rk+=exp(lo[o+i])/(1+exp(-(s[i]-s[b])/tau));L[t0]-=DEPTH/rk;double f=DEPTH/(rk*rk),V=0,G=0;
        for(i64 i=0;i<n;++i)if(!y[o+i]){double sg=1/(1+exp(-(s[i]-s[b])/tau)),g=f*exp(lo[o+i])*sg*(1-sg)/tau;if(g<1e-9)continue;View x=row(S,R,r0+i);a.grad(x,g);G+=g;if(hess&&g>CUT){double v=g/tau;a.mean(x,v);a.square(x,v);V+=v;}}
        View x=row(S,R,r0+b);a.grad(x,-G);if(hess&&V>0){a.square(x,V);a.minus_cross(x);}a.clear();}}
    collect(S,A,m,grad,hess,T);double l=0;for(double x:L)l+=x;return l;}
extern "C" void fx_rrline(const float*s0,const float*s1,const u8*y,const float*lo,const i64*co,i64 nq,double tau,const double*al,int na,double*out,int T){
    vector<double> L(na,0.);double*l=L.data();
    #pragma omp parallel for reduction(+:l[:na]) schedule(static,256) num_threads(T)
    for(i64 q=0;q<nq;++q)for(int k=0;k<na;++k){double b=-1e300;for(i64 i=co[q];i<co[q+1];++i)if(y[i])b=max(b,(double)s0[i]+al[k]*s1[i]);if(b<-1e299)continue;double rk=DEPTH;for(i64 i=co[q];i<co[q+1];++i)if(!y[i])rk+=exp(lo[i])/(1+exp(-(s0[i]+al[k]*s1[i]-b)/tau));l[k]-=DEPTH/rk;}
    for(int k=0;k<na;++k)out[k]=L[k];}
}
