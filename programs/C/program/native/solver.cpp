// Generic bilinear block over units: pair score = sum_u xq(u)' M xd(u,cand). Sufficient statistics and scoring for the ridge conditional logit solver in blocks.py.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <omp.h>
#include <vector>
namespace blk{
using namespace std; typedef uint32_t u32; typedef int64_t i64; typedef uint64_t u64;
// co: query->cands; uo: query->units; ub: query->row base; row(u,c)=ub[q]+(u-uo[q])*n+c; (ro,ri) row features; (xo,xi) unit features
extern "C" void b_grad(i64 nq,const i64*co,const i64*uo,const i64*ub,const i64*ro,const u32*ri,const i64*xo,const u32*xi,const float*coef,int Fq,int F,float*G,int T){const int LK=8192;vector<omp_lock_t> lk(LK);for(auto&l:lk)omp_init_lock(&l);
    #pragma omp parallel num_threads(T)
    {vector<float> acc(F,0.f);vector<u32> nz;
    #pragma omp for schedule(dynamic,64)
    for(i64 q=0;q<nq;++q){i64 a=co[q],n=co[q+1]-a;for(i64 u=uo[q];u<uo[q+1];++u){nz.clear();for(i64 c=0;c<n;++c){float w=coef[a+c];if(fabs(w)<1e-5f)continue;i64 r=ub[q]+(u-uo[q])*n+c;for(i64 z=ro[r];z<ro[r+1];++z){u32 f=ri[z];if(acc[f]==0)nz.push_back(f);acc[f]+=w;if(acc[f]==0)acc[f]=1e-30f;}}
        for(i64 z=xo[u];z<xo[u+1];++z){float*g=G+(size_t)xi[z]*F;omp_lock_t*l=&lk[xi[z]%LK];omp_set_lock(l);for(u32 f:nz)g[f]+=acc[f];omp_unset_lock(l);}for(u32 f:nz)acc[f]=0;}}}}
extern "C" void b_cov(i64 nq,const i64*co,const i64*uo,const i64*ub,const i64*ro,const u32*ri,const float*pr,const float*qw,int pairs,int F,float*C,u64 seed,int T){
    typedef vector<pair<u32,float>> SV;vector<vector<SV>> loc(T);
    #pragma omp parallel num_threads(T)
    {int t=omp_get_thread_num();SV df;
    #pragma omp for schedule(static)
    for(i64 q=0;q<nq;++q){i64 a=co[q],n=co[q+1]-a;u64 h=(u64)q*0x9E3779B97F4A7C15ull+seed;auto draw=[&]{h^=h<<13;h^=h>>7;h^=h<<17;double x=(h>>11)*(1.0/9007199254740992.0),s=0;for(i64 i=0;i<n;++i){s+=pr[a+i];if(x<s)return i;}return n-1;};
        for(int k=0;k<pairs;++k){i64 i=draw(),j=draw();if(i==j)continue;for(i64 u=uo[q];u<uo[q+1];++u){i64 b=ub[q]+(u-uo[q])*n;const u32*P=ri+ro[b+i],*Pe=ri+ro[b+i+1],*N=ri+ro[b+j],*Ne=ri+ro[b+j+1];df.clear();while(P<Pe||N<Ne){if(N==Ne||(P<Pe&&*P<*N))df.push_back({*P++,1.f});else if(P==Pe||*N<*P)df.push_back({*N++,-1.f});else{++P;++N;}}if(!df.empty()){float h_=qw?sqrtf(qw[q]):1.f;for(auto&x:df)x.second*=h_;loc[t].push_back(df);}}}}}
    float w=.5f/pairs;const int BL=T*16;
    #pragma omp parallel for schedule(dynamic,1) num_threads(T)
    for(int b=0;b<BL;++b)for(auto&L:loc)for(auto&d:L)for(auto&x:d)if((int)(x.first%BL)==b){float*r=C+(size_t)x.first*F;float v=x.second*w;for(auto&y:d)r[y.first]+=v*y.second;}}
extern "C" void b_score(i64 nq,const i64*co,const i64*uo,const i64*ub,const i64*ro,const u32*ri,const i64*xo,const u32*xi,const float*M,int F,float*out,int T){
    #pragma omp parallel num_threads(T)
    {vector<float> v(F);
    #pragma omp for schedule(dynamic,32)
    for(i64 q=0;q<nq;++q){i64 a=co[q],n=co[q+1]-a;for(i64 c=0;c<n;++c)out[a+c]=0;for(i64 u=uo[q];u<uo[q+1];++u){fill(v.begin(),v.end(),0.f);for(i64 z=xo[u];z<xo[u+1];++z){const float*m=M+(size_t)xi[z]*F;for(int i=0;i<F;++i)v[i]+=m[i];}
        i64 b=ub[q]+(u-uo[q])*n;for(i64 c=0;c<n;++c){float s=0;for(i64 z=ro[b+c];z<ro[b+c+1];++z)s+=v[ri[z]];out[a+c]+=s;}}}}}
extern "C" void b_cqq(i64 nu,const i64*xo,const u32*xi,int Fq,float*Q,int T){const int BL=T*16;
    #pragma omp parallel for schedule(dynamic,1) num_threads(T)
    for(int b=0;b<BL;++b)for(i64 u=0;u<nu;++u)for(i64 z=xo[u];z<xo[u+1];++z)if((int)(xi[z]%BL)==b){float*r=Q+(size_t)xi[z]*Fq;for(i64 y=xo[u];y<xo[u+1];++y)r[xi[y]]+=1;}}
// List objective: -log(probability of the labelled rows) - mu * U,  U = 1/(1+sum_j e^lo_j sigma((s_j-s_+)/tau)), a smooth reciprocal rank of the best labelled row.
struct Tilt{double mu,tau;};
template<class F> static double one(const float*s,const uint8_t*y,const float*lo,i64 n,Tilt t,vector<double>&p,F row){double mx=-1e300,Z=0,P=0;i64 b=-1;for(i64 i=0;i<n;++i){double z=(double)s[i]+lo[i];mx=max(mx,z);if(y[i]&&(b<0||s[i]>s[b]))b=i;}
    if(b<0){for(i64 i=0;i<n;++i)row(i,0.,0.,0.,b);return 0;}
    p.resize(n);for(i64 i=0;i<n;++i){p[i]=exp((double)s[i]+lo[i]-mx);Z+=p[i];if(y[i])P+=p[i];}double L=-log(max(P/Z,1e-30)),U=0,S=0;
    if(t.mu>0){double k=1;for(i64 i=0;i<n;++i)if(!y[i])k+=exp((double)lo[i])/(1+exp(min(50.,-((double)s[i]-s[b])/t.tau)));U=1/k;L-=t.mu*U;}
    for(i64 i=0;i<n;++i){double q=p[i]/Z,g=0;if(t.mu>0&&!y[i]){double a=1/(1+exp(min(50.,-((double)s[i]-s[b])/t.tau)));g=t.mu*U*U*exp((double)lo[i])*a*(1-a)/t.tau;S+=g;}row(i,q,(y[i]?p[i]/P:0.)-q-g,g/t.tau,b);}
    if(S>0)row(b,-1.,S,0.,b);return L;}
// residuals (minus the derivative of the objective by the row score); returns the objective
extern "C" double rk_resid(const i64*co,i64 nq,const float*s,const uint8_t*y,const float*lo,double mu,double tau,float*r,int T){double L=0;
    #pragma omp parallel num_threads(T) reduction(+:L)
    {vector<double> p;
    #pragma omp for schedule(static,512)
    for(i64 q=0;q<nq;++q){i64 a=co[q];L+=one(s+a,y+a,lo+a,co[q+1]-a,{mu,tau},p,[&](i64 i,double w,double d,double,i64){if(!r)return;if(w<0)r[a+i]+=d;else r[a+i]=d;});}}
    return L;}
// objective, gradient g and curvature H at s + X a for K dense directions X (positive curvature surrogate for the tilt)
extern "C" double rk_span(const i64*co,i64 nq,const float*s,const float*X,int K,const double*a,const uint8_t*y,const float*lo,double mu,double tau,double*g,double*H,int T){double L=0;if(g){fill(g,g+K,0.);fill(H,H+K*K,0.);}
    #pragma omp parallel num_threads(T) reduction(+:L)
    {vector<double> p,G(K,0.),h(K*K,0.),m(K),d(K);vector<float> v;
    #pragma omp for schedule(static,512)
    for(i64 q=0;q<nq;++q){i64 o=co[q],n=co[q+1]-o;v.resize(n);for(i64 i=0;i<n;++i){double z=s[o+i];const float*x=X+(o+i)*K;for(int k=0;k<K;++k)z+=a[k]*x[k];v[i]=z;}
        fill(m.begin(),m.end(),0.);L+=one(v.data(),y+o,lo+o,n,{mu,tau},p,[&](i64 i,double w,double e,double c,i64 b){if(!g)return;const float*x=X+(o+i)*K;for(int k=0;k<K;++k)G[k]+=e*x[k];if(w>0)for(int k=0;k<K;++k){m[k]+=w*x[k];for(int l=0;l<K;++l)h[k*K+l]+=w*x[k]*x[l];}if(c>0){const float*u=X+(o+b)*K;for(int k=0;k<K;++k)d[k]=x[k]-u[k];for(int k=0;k<K;++k)for(int l=0;l<K;++l)h[k*K+l]+=c*d[k]*d[l];}});
        if(g)for(int k=0;k<K;++k)for(int l=0;l<K;++l)h[k*K+l]-=m[k]*m[l];}
    if(g)
    #pragma omp critical
    {for(int k=0;k<K;++k)g[k]+=G[k];for(int k=0;k<K*K;++k)H[k]+=h[k];}}
    return L;}
}
