// Pattern block: score += x_q' M x_d. x_d lists the symbol patterns of a passage in which the question's own terms are abstracted; feature extraction and scoring.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <omp.h>
#include <parallel/algorithm>
#include <vector>
namespace p2{
using namespace std;
typedef uint32_t u32; typedef int64_t i64; typedef uint8_t u8; typedef uint64_t u64;
static const u32 NO=0xffffffffu;static const u64*DFM=0;extern "C" void p2_fmt(const u64*d){DFM=d;}
struct G2{const u32*tok;const i64*off;const u8*flg;const u32*s1,*s2;const u8*cls;const float*idf;u32 topw;}g;
extern "C" void p2_init(const u32*tok,const i64*off,const u8*flg,const u32*s1,const u32*s2,const u8*cls,const float*idf,u32 topw){g={tok,off,flg,s1,s2,cls,idf,topw};}
// symbols: 0 rarest matched term,1 other matched content,2 matched function word,3 number,4 year,5 long number,6 month,7 rare lower,8 rare capitalised,9 passage start,10 sentence start,11 passage end,16+w frequent word
static const uint16_t*WC=0;static u32 NW=0;extern "C" void p2_wc(const uint16_t*w,u32 n){WC=w;NW=n;}
struct QX{vector<u32> s2;vector<float> w;float mx;};
static void qx(const i64*qo,const u32*qt,i64 q,QX&o){o.s2.clear();o.w.clear();o.mx=0;for(i64 j=qo[q];j<qo[q+1];++j)if(qt[j]!=NO){u32 x=g.s2[qt[j]];if(find(o.s2.begin(),o.s2.end(),x)==o.s2.end()){float w=g.idf[g.s1[qt[j]]];o.s2.push_back(x);o.w.push_back(w);o.mx=max(o.mx,w);}}}
struct Buf{vector<u32> s,w;vector<u64> f;vector<int> m0,m1;vector<u8> n0,n1;};
static void feats(const QX&q,u32 d,int mode,Buf&B){auto&s=B.s;auto&f=B.f;s.clear();f.clear();B.m0.clear();B.m1.clear();B.w.clear();i64 a=g.off[d],b=g.off[d+1];s.push_back(9);B.w.push_back(NO);int sb=1,se=1,cs=1;float bw=-1,cw=0;u64 seen=0;auto shut=[&](int e){if(e>cs&&cw>bw){bw=cw;sb=cs;se=e;}cs=e;cw=0;seen=0;};
    for(i64 j=a;j<b;++j){u32 t=g.tok[j];u8 fl=g.flg[j];if(j>a&&(fl&1)){shut(s.size());s.push_back(10);B.w.push_back(NO);}int m=-1;u32 x2=g.s2[t];for(size_t k=0;k<q.s2.size();++k)if(q.s2[k]==x2){m=q.w[k]>=q.mx-1e-6f?0:q.w[k]>2.2f?1:2;if(!(seen>>(k&63)&1)){seen|=1ull<<(k&63);cw+=q.w[k];}break;}
        u32 y=m>=0?(u32)m:g.cls[t]?2u+g.cls[t]:t<g.topw?16+t:(fl&2)?8u:7u;if(m==0)B.m0.push_back(s.size());if(m==1)B.m1.push_back(s.size());if(m>=0&&t<g.topw)f.push_back((u64)5<<60|t);s.push_back(y);B.w.push_back(t);}
    shut(s.size());s.push_back(11);int n=s.size();auto rare=[](u32 x){return x==7||x==8;};
    for(int i=0;i<n;++i){if(s[i]!=9&&s[i]!=11&&s[i]!=7)f.push_back(s[i]);if(i+1<n&&!(rare(s[i])&&rare(s[i+1])))f.push_back((u64)1<<60|(u64)s[i]<<20|s[i+1]);
        if((mode&2)&&i+2<n&&!(rare(s[i])&&rare(s[i+2]))&&!(rare(s[i+1])&&(rare(s[i])||rare(s[i+2]))))f.push_back((u64)2<<60|(u64)s[i]<<40|(u64)s[i+1]<<20|s[i+2]);}
    if(mode&4){B.n0.assign(n,0);for(int c:B.m0)for(int i=max(0,c-5);i<min(n,c+6);++i)B.n0[i]|=1;for(int c:B.m1)for(int i=max(0,c-5);i<min(n,c+6);++i)B.n0[i]|=2;for(int i=0;i<n;++i){if((B.n0[i]&1)&&s[i]!=0)f.push_back((u64)3<<60|s[i]);if((B.n0[i]&2)&&s[i]!=1)f.push_back((u64)4<<60|s[i]);}}
    if((mode&64)&&WC)for(int i=0;i<n;++i)if(rare(s[i])&&B.w[i]<NW){u64 k=WC[B.w[i]];f.push_back((u64)10<<60|k);if(B.n0[i]&1)f.push_back((u64)11<<60|k);if(B.n0[i]&2)f.push_back((u64)12<<60|k);if(i+1<n&&!rare(s[i+1]))f.push_back((u64)13<<60|k<<20|s[i+1]);if(i&&!rare(s[i-1]))f.push_back((u64)14<<60|(u64)s[i-1]<<20|k);}
    if(mode&128){for(int c:B.m0){for(int i=max(0,c-5);i<c;++i)f.push_back((u64)15<<60|(u64)1<<56|s[i]);for(int i=c+1;i<min(n,c+6);++i)f.push_back((u64)15<<60|(u64)2<<56|s[i]);}for(int c:B.m1){for(int i=max(0,c-5);i<c;++i)f.push_back((u64)15<<60|(u64)3<<56|s[i]);for(int i=c+1;i<min(n,c+6);++i)f.push_back((u64)15<<60|(u64)4<<56|s[i]);}}
    if(mode&256)for(int i=1;i<n&&s[i]!=10&&s[i]!=11;++i)f.push_back((u64)15<<60|(u64)5<<56|s[i]);
    if(mode&512){static thread_local vector<u32> z;z.assign(s.begin(),s.end());sort(z.begin(),z.end());for(size_t i=0;i<z.size();){size_t e=i;while(e<z.size()&&z[e]==z[i])++e;if(e-i>=3)f.push_back((u64)15<<60|(u64)6<<56|z[i]);i=e;}}
    if((mode&32)&&bw>0)for(int i=sb;i<se;++i){if(s[i]!=7&&s[i]!=10)f.push_back((u64)8<<60|s[i]);if(i+1<se&&!rare(s[i])&&!rare(s[i+1]))f.push_back((u64)9<<60|(u64)s[i]<<20|s[i+1]);}   // sentence that covers the question best
    if((mode&16)&&DFM)for(u64 b=DFM[d];b;b&=b-1)f.push_back((u64)7<<60|__builtin_ctzll(b));
    if(mode&8)for(int i=1;i<min(n,5);++i)f.push_back((u64)6<<60|(u64)min(i,2)<<30|s[i]);
    sort(f.begin(),f.end());f.erase(unique(f.begin(),f.end()),f.end());}
struct Dict{vector<u64> k;vector<u32> v;u64 mask;void build(const u64*a,i64 n){u64 c=1;while(c<(u64)n*4)c<<=1;k.assign(c,~0ull);v.assign(c,0);mask=c-1;for(i64 i=0;i<n;++i){u64 h=hash(a[i])&mask;while(k[h]!=~0ull)h=(h+1)&mask;k[h]=a[i];v[h]=i;}}
    static u64 hash(u64 x){x^=x>>31;x*=0x9E3779B97F4A7C15ull;x^=x>>29;return x;}int find(u64 x)const{u64 h=hash(x)&mask;while(k[h]!=~0ull){if(k[h]==x)return v[h];h=(h+1)&mask;}return -1;}}dic;
extern "C" i64 p2_vocab(const i64*qo,const u32*qt,i64 nq,const i64*co,const u32*cd,int mode,i64 F,u64*out,int T){
    const int S=64;vector<vector<vector<u64>>> P(T,vector<vector<u64>>(S));
    #pragma omp parallel num_threads(T)
    {auto&v=P[omp_get_thread_num()];Buf B;QX x;
    #pragma omp for schedule(dynamic,64)
    for(i64 q=0;q<nq;++q){qx(qo,qt,q,x);for(i64 r=co[q];r<co[q+1];++r){feats(x,cd[r],mode,B);for(u64 z:B.f)v[Dict::hash(z)>>58].push_back(z);}}}
    vector<vector<pair<i64,u64>>> C(S);
    #pragma omp parallel for schedule(dynamic,1) num_threads(T)
    for(int s=0;s<S;++s){vector<u64> a;for(auto&v:P){a.insert(a.end(),v[s].begin(),v[s].end());vector<u64>().swap(v[s]);}sort(a.begin(),a.end());for(size_t i=0;i<a.size();){size_t e=i;while(e<a.size()&&a[e]==a[i])++e;if(e-i>=20)C[s].push_back({-(i64)(e-i),a[i]});i=e;}}
    vector<pair<i64,u64>> c;for(auto&v:C)c.insert(c.end(),v.begin(),v.end());F=min<i64>(F,c.size());partial_sort(c.begin(),c.begin()+F,c.end());for(i64 i=0;i<F;++i)out[i]=c[i].second;return F;}
extern "C" void p2_dict(const u64*a,i64 n){dic.build(a,n);}
static void ids(const QX&x,u32 d,int mode,Buf&B,vector<u32>&o){feats(x,d,mode,B);o.clear();for(u64 z:B.f){int i=dic.find(z);if(i>=0)o.push_back(i);}sort(o.begin(),o.end());}
static bool same_question(const i64*qo,const u32*qt,i64 nq){if(nq<2||nq>4096)return false;i64 n=qo[1]-qo[0];for(i64 q=1;q<nq;++q){if(qo[q+1]-qo[q]!=n||memcmp(qt+qo[q],qt+qo[0],n*4))return false;}return true;}
extern "C" void p2_score(const i64*qo,const u32*qt,i64 nq,const i64*co,const u32*cd,const i64*xo,const u32*xi,const float*M,int F,int mode,float*out,int T){
    const bool one=same_question(qo,qt,nq);vector<float> V;if(one){V.assign(F,0.f);
        #pragma omp parallel for num_threads(T) schedule(static)
        for(int b=0;b<F;b+=1024)for(i64 z=xo[0];z<xo[1];++z){const float*m=M+(size_t)xi[z]*F;for(int i=b;i<min(F,b+1024);++i)V[i]+=m[i];}}
    #pragma omp parallel num_threads(T)
    {Buf B;QX x;vector<u32> o;vector<float> v(one?0:F);
    #pragma omp for schedule(dynamic,1)
    for(i64 q=0;q<nq;++q){qx(qo,qt,q,x);if(!one){fill(v.begin(),v.end(),0.f);for(i64 z=xo[q];z<xo[q+1];++z){const float*m=M+(size_t)xi[z]*F;for(int i=0;i<F;++i)v[i]+=m[i];}}const float*w=one?V.data():v.data();
        for(i64 r=co[q];r<co[q+1];++r){ids(x,cd[r],mode,B,o);float z=0;for(u32 i:o)z+=w[i];out[r]=z;}}}}
// CSR of passage-block features for every (query,candidate) row: two calls, first counts then fills
extern "C" void p2_rows(const i64*qo,const u32*qt,i64 nq,const i64*co,const u32*cd,int mode,i64*ro,u32*ri,int T){
    #pragma omp parallel num_threads(T)
    {Buf B;QX x;vector<u32> o;
    #pragma omp for schedule(dynamic,32)
    for(i64 q=0;q<nq;++q){qx(qo,qt,q,x);for(i64 r=co[q];r<co[q+1];++r){ids(x,cd[r],mode,B,o);if(!ri)ro[r+1]=o.size();else copy(o.begin(),o.end(),ri+ro[r]);}}}
    if(!ri){ro[0]=0;for(i64 r=0;r<co[nq];++r)ro[r+1]+=ro[r];}}
}
