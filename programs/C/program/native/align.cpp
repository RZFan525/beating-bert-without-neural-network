// Alignment evidence. (1) IBM Model 1 in which the words of the labelled passage explain question words in proportion to their askability.
// (2) The question read as a walk along the passage: hidden Markov alignment with jump weights by distance and sentence crossing, learned by Baum-Welch; the evidence is its forward likelihood.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <omp.h>
#include <parallel/algorithm>
#include <vector>
namespace align_{
using namespace std; typedef uint32_t u32; typedef uint64_t u64; typedef int64_t i64; typedef uint8_t u8;
static const u32 NO=0xffffffffu;
static const float*prior(){static float t[256];static bool ok=[]{for(int k=-128;k<128;++k)t[k+128]=1/(1+exp(-k/16.f))+1e-4f;return true;}();(void)ok;return t+128;}      // askability in 1/16 log-odds -> weight
// ---- weighted Model 1. ao/ask: askability of the passage words of every pair, from a model that never saw the pair
struct Tab{vector<u64> key;vector<float> t;};
extern "C" void* al_fit(const u32*tok,const i64*off,const u32*map,const i64*qo,const u32*qt,const u32*pd,const i64*ao,const int8_t*ask,i64 np,int iters,float kappa,float selfp,int T){const float*PR=prior();
    vector<i64> st(np+1,0);vector<vector<u32>> D(np);vector<vector<float>> P(np);
    #pragma omp parallel for schedule(dynamic,256) num_threads(T)
    for(i64 i=0;i<np;++i){i64 a=off[pd[i]];int L=off[pd[i]+1]-a;vector<pair<u32,float>> v;for(int j=0;j<L;++j)v.push_back({map[tok[a+j]],PR[ask[ao[i]+j]]});sort(v.begin(),v.end());for(size_t j=0;j<v.size();){size_t e=j;float w=0;while(e<v.size()&&v[e].first==v[j].first)w+=v[e++].second;D[i].push_back(v[j].first);P[i].push_back(w);j=e;}}
    for(i64 i=0;i<np;++i)st[i+1]=st[i]+(qo[i+1]-qo[i])*D[i].size();
    vector<u64> occ(st[np]);
    #pragma omp parallel for schedule(dynamic,256) num_threads(T)
    for(i64 i=0;i<np;++i){i64 z=st[i];for(i64 a=qo[i];a<qo[i+1];++a)for(u32 x:D[i])occ[z++]=(u64)qt[a]<<32|x;}
    Tab*B=new Tab;B->key=occ;omp_set_num_threads(T);__gnu_parallel::sort(B->key.begin(),B->key.end());B->key.erase(unique(B->key.begin(),B->key.end()),B->key.end());size_t K=B->key.size();vector<u32> ix(occ.size());
    #pragma omp parallel for schedule(static) num_threads(T)
    for(size_t i=0;i<occ.size();++i)ix[i]=lower_bound(B->key.begin(),B->key.end(),occ[i])-B->key.begin();
    vector<u64>().swap(occ);u32 nd=0;for(u64 k:B->key)nd=max(nd,(u32)k);++nd;B->t.assign(K,1.f);vector<vector<float>> cs(T);
    for(int it=0;it<iters;++it){
        // fixed blocks of pairs per thread and a sum in thread order: the counts do not depend on scheduling
        #pragma omp parallel num_threads(T)
        {int t=omp_get_thread_num();auto&c=cs[t];c.assign(K,0.f);for(i64 i=np*t/T;i<np*(t+1)/T;++i){size_t m=D[i].size();i64 z=st[i];const float*w=P[i].data();for(i64 a=qo[i];a<qo[i+1];++a,z+=m){float s=1e-9f;for(size_t j=0;j<m;++j)s+=w[j]*B->t[ix[z+j]];float v=1.f/s;for(size_t j=0;j<m;++j){u32 k=ix[z+j];c[k]+=w[j]*B->t[k]*v;}}}
        #pragma omp barrier
        #pragma omp for schedule(static)
        for(size_t k=0;k<K;++k){float s=0;for(int u=0;u<T;++u)s+=cs[u][k];cs[0][k]=s;}}
        vector<double> sd(nd,0);for(size_t k=0;k<K;++k)sd[(u32)B->key[k]]+=cs[0][k];
        #pragma omp parallel for num_threads(T)
        for(size_t k=0;k<K;++k){u32 d=B->key[k],q=B->key[k]>>32;B->t[k]=(cs[0][k]+(q==d?kappa*selfp:0.f))/(sd[d]+kappa);}}
    return B;}
extern "C" i64 al_get(void*h,float minp,u32*q,u32*d,float*t){Tab*B=(Tab*)h;i64 n=0;for(size_t k=0;k<B->key.size();++k)if(B->t[k]>=minp){if(q){q[n]=B->key[k]>>32;d[n]=(u32)B->key[k];t[n]=B->t[k];}++n;}return n;}
extern "C" void al_free(void*h){delete (Tab*)h;}
// ---- the walk
static const int NB=17,LM=160,QM=24;                                                             // distance bins, longest passage prefix and longest question looked at
static const float SELF=.5f;                                                                     // a literal word explains itself at least this well
static int bin_of(int d){static const int e[]={-24,-12,-6,-3,-2,-1,0,1,2,3,4,6,9,14,24,40};int i=0;while(i<16&&d>e[i])++i;return i;}
struct Table{const i64*p;const u32*d;const float*t;const float*bg;};                             // rows by question stem, ascending passage stems
struct Jumps{float in[2*LM+1],out[2*LM+1];int bin[2*LM+1];void set(const float*c){for(int d=-LM;d<=LM;++d){int b=bin_of(d);bin[d+LM]=b;in[d+LM]=c[b];out[d+LM]=c[NB+b];}}};
// dense view of the rows of a few question stems: passage stem -> one value per stem
struct Lookup{vector<u32> slot,used;vector<float> mat;int n=0;
    void set(const Table&t,const vector<u32>&q,i64 nS,bool self){if((i64)slot.size()<nS)slot.assign(nS,0);for(u32 x:used)slot[x]=0;used.clear();n=q.size();mat.assign(n,0.f);for(int i=0;i<n;++i)for(i64 z=t.p[q[i]];z<t.p[q[i]+1];++z){u32 x=t.d[z];if(!self&&x==q[i])continue;if(!slot[x]){used.push_back(x);slot[x]=used.size();mat.resize((used.size()+1)*n,0.f);}mat[(size_t)slot[x]*n+i]=t.t[z];}}
    const float*row(u32 x)const{u32 s=slot[x];return s?&mat[(size_t)s*n]:nullptr;}};
struct Walk{int n,L;vector<float> E,A,B,W,f,nu,s;vector<int> sid;vector<double> sc;
    void place(const u8*flg,const Jumps&J){sid.resize(L);int k=-1;for(int j=0;j<L;++j){if((flg[j]&1)||k<0)++k;sid[j]=k;}A.resize((size_t)L*L);W.resize(L);
        for(int a=0;a<L;){int b=a;while(b<L&&sid[b]==sid[a])++b;for(int i=a;i<b;++i){float*r=&A[(size_t)i*L];memcpy(r,J.out+LM-i,L*4);memcpy(r+a,J.in+LM-i+a,(b-a)*4);float w=0;for(int j=0;j<L;++j)w+=r[j];W[i]=1/w;}a=b;}}
    // scaled forward pass: f explained by position j, nu explained by nothing while standing at j
    double forward(float p0){f.assign((size_t)n*L,0.f);nu.assign((size_t)n*L,0.f);sc.assign(n,0.);s.resize(L);double ll=0;float iL=1.f/L;
        for(int i=0;i<n;++i){float*a=&f[(size_t)i*L],*b=&nu[(size_t)i*L];const float*e=&E[(size_t)i*L];float q0=p0*B[i];
            if(i==0){for(int j=0;j<L;++j){a[j]=(1-p0)*iL*e[j];b[j]=q0*iL;}}
            else{const float*pa=&f[(size_t)(i-1)*L],*pb=&nu[(size_t)(i-1)*L];bool any=false;for(int j=0;j<L&&!any;++j)any=e[j]>0;
                if(any){fill(s.begin(),s.end(),0.f);float*S=s.data();for(int k=0;k<L;++k){float v=(pa[k]+pb[k])*W[k];if(v<1e-10f)continue;const float*r=&A[(size_t)k*L];for(int j=0;j<L;++j)S[j]+=v*r[j];}for(int j=0;j<L;++j)a[j]=(1-p0)*S[j]*e[j];}
                for(int j=0;j<L;++j)b[j]=q0*(pa[j]+pb[j]);}
            double z=0;for(int j=0;j<L;++j)z+=a[j]+b[j];z=max(z,1e-30);sc[i]=z;ll+=log(z);float iz=1/z;for(int j=0;j<L;++j){a[j]*=iz;b[j]*=iz;}}
        return ll;}};
static void question(const u32*q,int n,const u32*s1,vector<u32>&w){w.clear();for(int i=0;i<n&&(int)w.size()<QM;++i)if(q[i]!=NO)w.push_back(s1[q[i]]);}
static void emissions(Walk&x,const Lookup&K,const vector<u32>&w,const u32*tok,const u32*s1){int n=x.n,L=x.L;x.E.assign((size_t)n*L,0.f);for(int j=0;j<L;++j){u32 y=s1[tok[j]];const float*r=K.row(y);if(r)for(int i=0;i<n;++i)x.E[(size_t)i*L+j]=r[i];for(int i=0;i<n;++i)if(w[i]==y){float&e=x.E[(size_t)i*L+j];e=max(e,SELF);}}}
// one Baum-Welch round over question-passage pairs: updates the jump weights c (2*NB) and the probability p0 that a question word needs no explanation; returns the log likelihood per pair
extern "C" double al_walk(const u32*tok,const i64*off,const u8*flg,const u32*s1,const i64*tp,const u32*td,const float*tt,const float*bg,i64 nS,const i64*qo,const u32*qt,const u32*pd,i64 np,float*c,float*p0_,int T){
    const int C=2*NB;const float p0=*p0_;Table tb{tp,td,tt,bg};Jumps J;J.set(c);const int BL=512;i64 nb=(np+BL-1)/BL;vector<double> cnt(nb*C,0.),avail(nb*C,0.),N(nb,0.),M(nb,0.),LL(nb,0.);      // sums per block of pairs, so the result does not depend on scheduling
    #pragma omp parallel num_threads(T)
    {Walk x;Lookup K;vector<u32> w;
    #pragma omp for schedule(dynamic,1)
    for(i64 bl=0;bl<nb;++bl)for(i64 r=bl*BL;r<min(np,(bl+1)*BL);++r){question(qt+qo[r],qo[r+1]-qo[r],s1,w);i64 a0=off[pd[r]];x.n=w.size();x.L=min<i64>(LM,off[pd[r]+1]-a0);int n=x.n,L=x.L;if(!n||!L)continue;K.set(tb,w,nS,true);emissions(x,K,w,tok+a0,s1);x.B.resize(n);for(int i=0;i<n;++i)x.B[i]=bg[w[i]]+1e-6f;x.place(flg+a0,J);LL[bl]+=x.forward(p0);
        vector<float> be(L,1.f),bn(L,1.f),be2(L),bn2(L),h(L);double*ct=&cnt[bl*C],*av=&avail[bl*C];
        for(int i=n-1;i>=0;--i){const float*a=&x.f[(size_t)i*L],*b=&x.nu[(size_t)i*L];for(int j=0;j<L;++j){N[bl]+=b[j]*bn[j];M[bl]+=a[j]*be[j]+b[j]*bn[j];}if(i==0)break;
            const float*pa=&x.f[(size_t)(i-1)*L],*pb=&x.nu[(size_t)(i-1)*L],*e=&x.E[(size_t)i*L];float iz=1/x.sc[i];for(int j=0;j<L;++j)h[j]=(1-p0)*e[j]*be[j]*iz;
            for(int k=0;k<L;++k){const float*A=&x.A[(size_t)k*L];auto cl=[&](int j){return J.bin[j-k+LM]+(x.sid[j]!=x.sid[k]?NB:0);};float v=(pa[k]+pb[k])*x.W[k],q=0,mass=0;for(int j=0;j<L;++j)if(h[j]>0){float y=A[j]*h[j];q+=y;ct[cl(j)]+=v*y;mass+=v*y;}if(mass>0)for(int j=0;j<L;++j)av[cl(j)]+=mass*A[j]*x.W[k];float o=q*x.W[k]+p0*x.B[i]*bn[k]*iz;be2[k]=o;bn2[k]=o;}be=be2;bn=bn2;}}}
    vector<double> a(C,0.),v(C,0.);double ll=0,n0=0,m0=0;for(i64 b=0;b<nb;++b){for(int k=0;k<C;++k){a[k]+=cnt[b*C+k];v[k]+=avail[b*C+k];}ll+=LL[b];n0+=N[b];m0+=M[b];}
    double z=0;for(int k=0;k<C;++k){c[k]*=(a[k]+1)/(v[k]+1);z+=c[k];}for(int k=0;k<C;++k)c[k]*=C/z;*p0_=n0/max(m0,1e-9);return ll/np;}
// ---- evidence of (question, passage) rows. Table A: walk; table B: weighted Model 1, searched with the askability `ask` of every passage word
// 0 walk likelihood ratio per word, 1 what the order adds to it, then for the missing words: 2 mean, 3 weakest, 4 rarest word's translated mass; 5 smoothed likelihood of all words, 6 number of words without support, 7 mean of the best single translation
extern "C" void al_feat(const u32*tok,const i64*off,const u8*flg,const u32*s1,const float*idf,const int8_t*ask,const i64*ap,const u32*ad,const float*at,const float*abg,const i64*bp,const u32*bd,const float*bt,const float*bbg,i64 nS,const float*c,float p0,const i64*qo,const u32*qt,i64 nq,const i64*co,const u32*cd,float*out,int T){
    const int C=8;const float*PR=prior();Table ta{ap,ad,at,abg},tb{bp,bd,bt,bbg};Jumps J;J.set(c);
    #pragma omp parallel num_threads(T)
    {static thread_local Lookup KA,KB;static thread_local Walk x;vector<u32> w,u;vector<float> M,X;vector<char> in;
    #pragma omp for schedule(dynamic,4)
    for(i64 q=0;q<nq;++q){question(qt+qo[q],qo[q+1]-qo[q],s1,w);u.clear();for(i64 i=qo[q];i<qo[q+1];++i)if(qt[i]!=NO)u.push_back(s1[qt[i]]);sort(u.begin(),u.end());u.erase(unique(u.begin(),u.end()),u.end());int n=w.size(),m=u.size();KA.set(ta,w,nS,true);KB.set(tb,u,nS,false);x.n=n;x.B.resize(n);double b0=0;for(int i=0;i<n;++i){x.B[i]=abg[w[i]]+1e-6f;b0+=log((double)x.B[i]);}float I=1e-6f;for(u32 y:u)I+=max(0.f,idf[y]);
        for(i64 r=co[q];r<co[q+1];++r){float*o=out+r*C;for(int k=0;k<C;++k)o[k]=0;i64 a0=off[cd[r]];int Lf=off[cd[r]+1]-a0;if(!n||!Lf)continue;const u32*tk=tok+a0;
            x.L=min(LM,Lf);emissions(x,KA,w,tk,s1);x.place(flg+a0,J);double h=x.forward(p0),m1=0;for(int i=0;i<n;++i){const float*e=&x.E[(size_t)i*x.L];float z=0;for(int j=0;j<x.L;++j)z+=e[j];m1+=log((1-p0)*z/x.L+p0*x.B[i]);}o[0]=(h-b0)/n;o[1]=(h-m1)/n;
            M.assign(m,0.f);X.assign(m,0.f);in.assign(m,0);float Z=0;for(int j=0;j<Lf;++j){u32 y=s1[tk[j]];float g=PR[ask[a0+j]];Z+=g;const float*t=KB.row(y);if(t)for(int i=0;i<m;++i){M[i]+=g*t[i];X[i]=max(X[i],t[i]);}for(int i=0;i<m;++i)if(u[i]==y)in[i]=1;}
            float s0=0,mn=30,rare=-1,rr=0,lm=0,mx=0;int weak=0,miss=0;for(int i=0;i<m;++i){float iw=max(0.f,idf[u[i]]),y=M[i]/Z,bq=bbg[u[i]],l=log1p(y*50/(bq*50+1e-3f));lm+=iw*log((in[i]?.5f:0.f)+.5f*y+.02f*bq+1e-7f);if(!in[i]){++miss;s0+=iw*l;mx+=iw*log1p(100*X[i]);mn=min(mn,l);if(iw>rare){rare=iw;rr=l;}weak+=l<1;}}
            o[2]=s0/I;o[3]=miss?mn:-1;o[4]=miss?rr:-1;o[5]=lm/I;o[6]=weak;o[7]=mx/I;}}}}
}
