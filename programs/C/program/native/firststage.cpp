// First stage over the WHOLE collection: per query term, exact-term frequency and translated mass from other words are accumulated from posting lists, turned into bins and scored by a small additive table.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <omp.h>
#include <immintrin.h>
#include <vector>
namespace fs{
using namespace std; typedef uint32_t u32; typedef int64_t i64; typedef uint8_t u8; typedef uint16_t u16; typedef uint64_t u64;
static const u32 NO=0xffffffffu; static const int IB=8,TB=7,LB=6,NL=40,CB=11,NC=5;   // idf bins, tf bins, length bins, translation bins, coverage bins, content-count classes
static const int O1=0,O2=O1+IB*TB*LB,O3=O2+IB*2*NL,O4=O3+CB*NC,O5=O4+5*NC,DIM=O5+10;  // groups: exact, translation(absent/present), coverage share, missing count, length
struct FS{const i64*ptr;const u32*doc;const u8*tf;const u32*dl;const float*idf;i64 nd;const i64*mp;const u32*md;const float*mv;const float*bg;const u32*tok;const i64*off;const u32*s1;i64 nt;float minlift;int maxsrc;const i64*df;}g;
static int lbinf(u32 n){return n<25?0:n<40?1:n<60?2:n<85?3:n<120?4:5;} static int lbin2f(u32 n){static const u32 t[]={15,25,35,45,55,70,90,120,180};int i=0;while(i<9&&n>=t[i])++i;return i;}
static vector<u8> gLB,gL2;static vector<float> gIL;
extern "C" int fs_dim(){return DIM;}
extern "C" void fs_init(const i64*ptr,const u32*doc,const u8*tf,const u32*dl,const float*idf,i64 nd,const i64*mp,const u32*md,const float*mv,const float*bg,const u32*tok,const i64*off,const u32*s1,i64 nt,float minlift,int maxsrc){g={ptr,doc,tf,dl,idf,nd,mp,md,mv,bg,tok,off,s1,nt,minlift,maxsrc,nullptr};if((i64)gLB.size()!=nd+64){gLB.assign(nd+64,0);gL2.assign(nd+64,0);gIL.assign(nd+64,0);
    #pragma omp parallel for
    for(i64 i=0;i<nd;++i){gLB[i]=lbinf(dl[i]);gL2[i]=lbin2f(dl[i]);gIL[i]=1.f/max<u32>(dl[i],1);}}}
static inline int ibin(float w){static const float t[]={1.2f,2.2f,3.2f,4.5f,6.f,8.f,10.f};int i=0;while(i<7&&w>=t[i])++i;return i;}
static inline int lbin(u32 n){return n<25?0:n<40?1:n<60?2:n<85?3:n<120?4:5;} static inline int lbin2(u32 n){static const u32 t[]={15,25,35,45,55,70,90,120,180};int i=0;while(i<9&&n>=t[i])++i;return i;}
static inline int tbin(int t){return t<=0?0:t<=4?t-1:t<=6?4:t<=9?5:6;}
static inline int tr(float x){int b;memcpy(&b,&x,4);b=(b>>22)-(2*127-12);return b<0?0:b>=NL?NL-1:b;}        // two bins per octave, 2^-6 .. 2^14
struct T1{u32 t;float w,cb;int ib;vector<pair<u32,float>> src;};
struct Q1{vector<T1> t;float W;int nc,cls;};
static void mkq(const u32*qt,i64 n,Q1&Q){Q.t.clear();Q.W=0;Q.nc=0;for(i64 j=0;j<n;++j){if(qt[j]==NO)continue;u32 t=g.s1[qt[j]];bool dup=false;for(auto&z:Q.t)dup|=z.t==t;if(dup)continue;T1 z;z.t=t;z.w=g.idf[t];z.ib=ibin(z.w);z.cb=1.f/(g.bg[t]+1e-6f);
        for(i64 k=g.mp[t];k<g.mp[t+1];++k){u32 d=g.md[k];if(d==t)continue;if(g.mv[k]*z.cb<g.minlift)continue;z.src.push_back({d,g.mv[k]});}if((int)z.src.size()>g.maxsrc){nth_element(z.src.begin(),z.src.begin()+g.maxsrc,z.src.end(),[](auto&a,auto&b){return a.second>b.second;});z.src.resize(g.maxsrc);}Q.t.push_back(z);Q.W+=z.w;Q.nc+=z.w>2.2f;}Q.cls=min(max(Q.nc,1),NC)-1;}
// feature ids of explicit pairs, through the forward index
extern "C" void fs_rows(const i64*qo,const u32*qt,i64 nq,const i64*co,const u32*cd,i64*ro,u16*ri,int T){
    #pragma omp parallel num_threads(T)
    {Q1 Q;vector<u32> slot(g.nt,0),used;vector<float> mat;vector<u16> f;vector<float> ts;vector<int> tf;
    #pragma omp for schedule(dynamic,32)
    for(i64 q=0;q<nq;++q){mkq(qt+qo[q],qo[q+1]-qo[q],Q);int n=Q.t.size();for(u32 x:used)slot[x]=0;used.clear();mat.assign(n,0.f);for(int i=0;i<n;++i)for(auto&s:Q.t[i].src){if(!slot[s.first]){used.push_back(s.first);slot[s.first]=used.size();mat.resize((used.size()+1)*n,0.f);}mat[slot[s.first]*n+i]=s.second;}
        for(i64 r=co[q];r<co[q+1];++r){u32 d=cd[r];ts.assign(n,0);tf.assign(n,0);for(i64 j=g.off[d];j<g.off[d+1];++j){u32 x=g.s1[g.tok[j]];if(u32 z=slot[x])for(int i=0;i<n;++i)ts[i]+=mat[z*n+i];for(int i=0;i<n;++i)tf[i]+=Q.t[i].t==x;}
            f.clear();u32 L=g.dl[d];float il=1.f/max<u32>(L,1);int lb=lbin(L);float m=0;int miss=0;for(int i=0;i<n;++i){auto&t=Q.t[i];int k=tr((ts[i]*il+1e-6f)*t.cb);if(tf[i]){f.push_back(O1+(t.ib*TB+tbin(tf[i]))*LB+lb);m+=t.w;}else miss+=t.w>2.2f;f.push_back(O2+(t.ib*2+(tf[i]>0))*NL+k);}
            f.push_back(O3+Q.cls*CB+min(CB-1,(int)(10.f*m/max(Q.W,1e-6f)+1e-4f)));f.push_back(O4+Q.cls*5+min(miss,4));f.push_back(O5+lbin2(L));if(!ri)ro[r+1]=f.size();else copy(f.begin(),f.end(),ri+ro[r]);}}}
    if(!ri){ro[0]=0;for(i64 r=0;r<co[nq];++r)ro[r+1]+=ro[r];}}
static const int BS=1<<14;
struct Heap{int k;vector<pair<float,u32>> v;float th=-1e30f;void push(float s,u32 d){if((int)v.size()<2*k){v.push_back({s,d});if((int)v.size()==2*k)cut();}}void cut(){if((int)v.size()<=k)return;nth_element(v.begin(),v.begin()+k,v.end(),[](auto&a,auto&b){return a.first!=b.first?a.first>b.first:a.second<b.second;});v.resize(k);th=1e30f;for(auto&x:v)th=min(th,x.first);}};
struct Scratch{vector<float> a,s,m;vector<u8> t;vector<const u32*> c,e;};
static void range(const Q1&Q,const float*w,u32 d0,u32 d1,Heap&H,Scratch&S){
    int n=Q.t.size();if(!n)return;S.a.resize(BS+32);S.s.resize(BS+32);S.m.resize(BS+32);S.t.resize(BS+32);vector<vector<const u32*>> cur(n);vector<const u32*> self(n);
    auto seek=[&](u32 t){const u32*b=g.doc+g.ptr[t],*e=g.doc+g.ptr[t+1];return d0?lower_bound(b,e,d0):b;};for(int i=0;i<n;++i){for(auto&s:Q.t[i].src)cur[i].push_back(seek(s.first));self[i]=seek(Q.t[i].t);}
    vector<float> we(n*256*LB),wt(n*2*NL);for(int i=0;i<n;++i){for(int f=1;f<256;++f)for(int l=0;l<LB;++l)we[(i*256+f)*LB+l]=w[O1+(Q.t[i].ib*TB+tbin(f))*LB+l];for(int z=0;z<2*NL;++z)wt[i*2*NL+z]=w[O2+Q.t[i].ib*2*NL+z];}
    static thread_local vector<u8> mi;mi.resize(BS+32);
    for(u32 b=d0;b<d1;b+=BS){u32 e=min<u64>(d1,(u64)b+BS);int N=e-b;const u8*lb=gLB.data()+b;const float*il=gIL.data()+b;{const float*w5=w+O5;const u8*l2=gL2.data()+b;float*sp=S.s.data();for(int x=0;x<N;x+=8)_mm256_storeu_ps(sp+x,_mm256_i32gather_ps(w5,_mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(l2+x))),4));}memset(S.m.data(),0,N*4);memset(mi.data(),0,N);
        for(int i=0;i<n;++i){auto&t=Q.t[i];float*a=S.a.data();u8*tf=S.t.data();memset(a,0,N*4);memset(tf,0,N);for(size_t k=0;k<t.src.size();++k){const u32*p=cur[i][k],*pe=g.doc+g.ptr[t.src[k].first+1];const u8*F=g.tf+(p-g.doc);float v=t.src[k].second;while(p<pe&&*p<e){a[*p-b]+=v**F;++p;++F;}cur[i][k]=p;}
            {const u32*p=self[i],*pe=g.doc+g.ptr[t.t+1];const u8*F=g.tf+(p-g.doc);while(p<pe&&*p<e){tf[*p-b]=*F;++p;++F;}self[i]=p;}
            const float*W1=&we[i*256*LB],*W2=&wt[i*2*NL];float cb=t.cb,wi=t.w;u8 ct=t.w>2.2f;float*s=S.s.data(),*m=S.m.data();u8*M=mi.data();
            {const __m256 e6=_mm256_set1_ps(1e-6f),vcb=_mm256_set1_ps(cb),vwi=_mm256_set1_ps(wi);const __m256i off=_mm256_set1_epi32(2*127-12),zr=_mm256_setzero_si256(),top=_mm256_set1_epi32(NL-1),six=_mm256_set1_epi32(LB),vnl=_mm256_set1_epi32(NL);const float*il_=il;const u8*lb_=lb;
            for(int x=0;x<N;x+=8){__m256i tv=_mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(tf+x)));__m256 z=_mm256_mul_ps(_mm256_add_ps(_mm256_mul_ps(_mm256_loadu_ps(a+x),_mm256_loadu_ps(il_+x)),e6),vcb);__m256i k=_mm256_sub_epi32(_mm256_srli_epi32(_mm256_castps_si256(z),22),off);k=_mm256_min_epi32(_mm256_max_epi32(k,zr),top);__m256i ab=_mm256_cmpeq_epi32(tv,zr);k=_mm256_add_epi32(k,_mm256_andnot_si256(ab,vnl));
                __m256 v=_mm256_i32gather_ps(W2,k,4);__m256i j=_mm256_add_epi32(_mm256_mullo_epi32(tv,six),_mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(lb_+x))));if(_mm256_movemask_epi8(ab)!=-1){v=_mm256_add_ps(v,_mm256_i32gather_ps(W1,j,4));_mm256_storeu_ps(m+x,_mm256_add_ps(_mm256_loadu_ps(m+x),_mm256_andnot_ps(_mm256_castsi256_ps(ab),vwi)));}
                _mm256_storeu_ps(s+x,_mm256_add_ps(_mm256_loadu_ps(s+x),v));}
            if(ct){int x=0;const __m256i z8=_mm256_setzero_si256(),o8=_mm256_set1_epi8(1);for(;x<N;x+=32){__m256i t8=_mm256_loadu_si256((const __m256i*)(tf+x));_mm256_storeu_si256((__m256i*)(M+x),_mm256_add_epi8(_mm256_loadu_si256((const __m256i*)(M+x)),_mm256_and_si256(_mm256_cmpeq_epi8(t8,z8),o8)));}}}}
        float iw=10.f/max(Q.W,1e-6f);const float*w3=w+O3+Q.cls*CB,*w4=w+O4+Q.cls*5;{const __m256 viw=_mm256_set1_ps(iw),e4=_mm256_set1_ps(1e-4f);const __m256i cb1=_mm256_set1_epi32(CB-1),f4=_mm256_set1_epi32(4);alignas(32) float o[8];const float*sp=S.s.data(),*mp=S.m.data();const u8*M=mi.data();
            for(int x=0;x<N;x+=8){__m256 v=_mm256_loadu_ps(sp+x);__m256i c=_mm256_min_epi32(_mm256_cvttps_epi32(_mm256_add_ps(_mm256_mul_ps(_mm256_loadu_ps(mp+x),viw),e4)),cb1);v=_mm256_add_ps(v,_mm256_i32gather_ps(w3,c,4));v=_mm256_add_ps(v,_mm256_i32gather_ps(w4,_mm256_min_epi32(_mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(M+x))),f4),4));int g_=_mm256_movemask_ps(_mm256_cmp_ps(v,_mm256_set1_ps(H.th),_CMP_GT_OQ));if(g_){_mm256_store_ps(o,v);while(g_){int i=__builtin_ctz(g_);g_&=g_-1;if(x+i<N&&o[i]>H.th)H.push(o[i],b+x+i);}}}}}}
// batch search: parallel over queries (inner=0) or inside each query (inner=1)
extern "C" void fs_search(const i64*qo,const u32*qt,i64 nq,const float*w,int K,u32*od,float*os,int inner,int T){
    if(!inner){
        #pragma omp parallel num_threads(T)
        {Q1 Q;Scratch S;
        #pragma omp for schedule(dynamic,1)
        for(i64 q=0;q<nq;++q){mkq(qt+qo[q],qo[q+1]-qo[q],Q);Heap H;H.k=K;range(Q,w,0,g.nd,H,S);H.cut();sort(H.v.begin(),H.v.end(),[](auto&a,auto&b){return a.first!=b.first?a.first>b.first:a.second<b.second;});for(int i=0;i<K;++i){od[q*K+i]=i<(int)H.v.size()?H.v[i].second:NO;os[q*K+i]=i<(int)H.v.size()?H.v[i].first:-1e9f;}}}
    }else for(i64 q=0;q<nq;++q){Q1 Q;mkq(qt+qo[q],qo[q+1]-qo[q],Q);const int P=T*4;vector<Heap> H(P);u32 st=(g.nd/P/BS+1)*BS;
        #pragma omp parallel for schedule(dynamic,1) num_threads(T)
        for(int z=0;z<P;++z){static thread_local Scratch S;u64 a=(u64)z*st;if(a>=(u64)g.nd)continue;H[z].k=K;range(Q,w,a,min<u64>(g.nd,a+st),H[z],S);}
        Heap R;R.k=K;for(auto&h:H)for(auto&x:h.v)if(x.first>R.th)R.push(x.first,x.second);R.cut();sort(R.v.begin(),R.v.end(),[](auto&a,auto&b){return a.first!=b.first?a.first>b.first:a.second<b.second;});for(int i=0;i<K;++i){od[q*K+i]=i<(int)R.v.size()?R.v[i].second:NO;os[q*K+i]=i<(int)R.v.size()?R.v[i].first:-1e9f;}}}
// conditional logit on id-list rows: loss, gradient, Hessian
extern "C" double cl_newton(i64 nq,const i64*co,const i64*ro,const u16*ri,const u8*y,const float*lo,const double*w,int m,double*G,double*H,int T){
    memset(G,0,m*8);if(H)memset(H,0,(size_t)m*m*8);double L=0;
    #pragma omp parallel num_threads(T) reduction(+:L)
    {vector<double> g1(m,0.),h1(H?(size_t)m*m:0,0.),mu(m,0.),s;vector<int> nz;
    #pragma omp for schedule(dynamic,64)
    for(i64 q=0;q<nq;++q){i64 a=co[q],n=co[q+1]-a;s.resize(n);double mx=-1e300;for(i64 c=0;c<n;++c){double z=lo?lo[a+c]:0;for(i64 k=ro[a+c];k<ro[a+c+1];++k)z+=w[ri[k]];s[c]=z;mx=max(mx,z);}double Z=0,P=0;for(i64 c=0;c<n;++c){s[c]=exp(s[c]-mx);Z+=s[c];if(y[a+c])P+=s[c];}L-=log(P/Z);nz.clear();
        for(i64 c=0;c<n;++c){double p=s[c]/Z,r=y[a+c]?s[c]/P:0;for(i64 k=ro[a+c];k<ro[a+c+1];++k){int f=ri[k];g1[f]+=p-r;if(H){if(mu[f]==0)nz.push_back(f);mu[f]+=p;}}if(H&&p>1e-9)for(i64 k=ro[a+c];k<ro[a+c+1];++k)for(i64 l=ro[a+c];l<ro[a+c+1];++l)h1[(size_t)ri[k]*m+ri[l]]+=p;}
        if(H){for(int i:nz)for(int j:nz)h1[(size_t)i*m+j]-=mu[i]*mu[j];for(int i:nz)mu[i]=0;}}
    #pragma omp critical
    {for(int i=0;i<m;++i)G[i]+=g1[i];if(H)for(size_t i=0;i<h1.size();++i)H[i]+=h1[i];}}
    return L;}
extern "C" void cl_score(i64 nr,const i64*ro,const u16*ri,const double*w,float*o,int T){
    #pragma omp parallel for num_threads(T)
    for(i64 r=0;r<nr;++r){double z=0;for(i64 k=ro[r];k<ro[r+1];++k)z+=w[ri[k]];o[r]=z;}}
}
