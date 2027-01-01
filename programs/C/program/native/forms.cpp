// Word pairs related by form, the raw material of a prior for the translation tables: (0) common beginning and short different endings, (1) small edit distance, and words that are two neighbouring words written together.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <omp.h>
#include <parallel/algorithm>
#include <string_view>
#include <unordered_map>
#include <vector>
namespace fo{
using namespace std; typedef uint32_t u32; typedef int64_t i64; typedef uint8_t u8; typedef uint64_t u64;
struct FP{u32 w,d,key,grp;}; static vector<FP> O;
static inline u32 h32(const u8*a,int n,u32 h=2166136261u){for(int i=0;i<n;++i)h=(h^a[i])*16777619u;return h;}
static int osa(const u8*a,int n,const u8*b,int m,int mx){if(abs(n-m)>mx)return mx+1;int d[3][52];int*p2=d[0],*p1=d[1],*c=d[2];for(int j=0;j<=m;++j)p1[j]=j;for(int i=1;i<=n;++i){c[0]=i;int lo=c[0];for(int j=1;j<=m;++j){int x=min({p1[j]+1,c[j-1]+1,p1[j-1]+(a[i-1]!=b[j-1])});if(i>1&&j>1&&a[i-1]==b[j-2]&&a[i-2]==b[j-1])x=min(x,p2[j-2]+1);c[j]=x;lo=min(lo,x);}if(lo>mx)return mx+1;int*t=p2;p2=p1;p1=c;c=t;}return p1[m];}
// words sb/so (bytes, offsets), stem s1 of every word, frequency df per stem; one side of a pair needs df >= mindf.
// key: class (2 bits) | common beginning << 2 (5) | length of w << 7 (5) | length of d << 12 (5) | edit distance << 17 (2); grp: hash of the two parts that differ
extern "C" i64 form_make(const u8*sb,const i64*so,i64 nw,const u32*s1,const u32*df,int mindf,int T){
    vector<u32> al;al.reserve(nw);for(i64 i=0;i<nw;++i){int n=so[i+1]-so[i];if(n<4||n>24)continue;bool ok=true;for(i64 k=so[i];k<so[i+1];++k){u8 c=sb[k];if(!((c>='a'&&c<='z')||c>=128)){ok=false;break;}}if(ok&&df[s1[i]])al.push_back(i);}
    i64 n=al.size();auto len=[&](u32 x){return (int)(so[x+1]-so[x]);};auto sv=[&](u32 x){return string_view((const char*)sb+so[x],so[x+1]-so[x]);};omp_set_num_threads(T);__gnu_parallel::sort(al.begin(),al.end(),[&](u32 a,u32 b){return sv(a)<sv(b);});
    vector<u8> lc(n+1,0);
    #pragma omp parallel for num_threads(T)
    for(i64 i=0;i<n-1;++i){int m=min(len(al[i]),len(al[i+1])),k=0;const u8*a=sb+so[al[i]],*b=sb+so[al[i+1]];while(k<m&&a[k]==b[k])++k;lc[i]=k;}
    vector<vector<FP>> P(T);auto M=[&](int p,int lw,int ld){int mx=max(lw,ld);return p>=4&&5*p>=3*mx&&lw-p<=6&&ld-p<=6;};
    struct B{vector<u32> id,mask;};vector<B> bk(256*26);auto mk=[&](u32 x){u32 m=0;for(i64 k=so[x];k<so[x+1];++k)m|=1u<<(sb[k]&31);return m;};for(u32 x:al){auto&b=bk[sb[so[x]]*26+len(x)];b.id.push_back(x);b.mask.push_back(mk(x));}      // by first letter and length
    #pragma omp parallel num_threads(T)
    {auto&o=P[omp_get_thread_num()];
    #pragma omp for schedule(dynamic,256)
    for(i64 i=0;i<n;++i){u32 w=al[i];int lw=len(w);const u8*a=sb+so[w];bool fw=(int)df[s1[w]]>=mindf;int pm=max(4,(3*lw+4)/5);
        auto put=[&](u32 d,int p){int ld=len(d);if(!M(p,lw,ld)||s1[w]==s1[d]||(!fw&&(int)df[s1[d]]<mindf))return;const u8*b=sb+so[d];u32 h=h32(a+p,lw-p);h=(h^'|')*16777619u;h=h32(b+p,ld-p,h);o.push_back({w,d,0u|p<<2|lw<<7|ld<<12,h});};
        int r=lw;for(i64 j=i+1;j<n;++j){r=min<int>(r,lc[j-1]);if(r<pm)break;put(al[j],r);}r=lw;for(i64 j=i-1;j>=0;--j){r=min<int>(r,lc[j]);if(r<pm)break;put(al[j],r);}
        u32 mw=mk(w);for(int l=max(4,lw-2);l<=min(24,lw+2);++l){int mx=min(lw,l)>=7?2:1;if(abs(l-lw)>mx)continue;auto&b=bk[a[0]*26+l];for(size_t k=0;k<b.id.size();++k){u32 x=mw^b.mask[k];if(__builtin_popcount(x)>2*mx)continue;u32 d=b.id[k];if(d==w||s1[d]==s1[w]||(!fw&&(int)df[s1[d]]<mindf))continue;const u8*z=sb+so[d];int e=osa(a,lw,z,l,mx);if(e>mx)continue;
            int p=0,m=min(lw,l);while(p<m&&a[p]==z[p])++p;if(M(p,lw,l))continue;int q=0;while(q<m-p&&a[lw-1-q]==z[l-1-q])++q;u32 h=h32(a+p,lw-p-q,86777u);h=(h^'|')*16777619u;h=h32(z+p,l-p-q,h);o.push_back({w,d,1u|p<<2|lw<<7|l<<12|(u32)e<<17,h});}}
    }}
    size_t N=0;for(auto&v:P)N+=v.size();O.clear();O.reserve(N);for(auto&v:P){O.insert(O.end(),v.begin(),v.end());vector<FP>().swap(v);}return O.size();}
extern "C" void form_get(u32*w,u32*d,u32*key,u32*grp,int T){
    #pragma omp parallel for num_threads(T)
    for(size_t i=0;i<O.size();++i){w[i]=O[i].w;d[i]=O[i].d;key[i]=O[i].key;grp[i]=O[i].grp;}vector<FP>().swap(O);}
// words that are two neighbouring words written together: whole, first and second part, strength of the bigram (hash table bk/bv). Very short parts need a strong bigram
static u64 hx(u64 x){x^=x>>31;x*=0x9E3779B97F4A7C15ull;x^=x>>29;return x;}
extern "C" i64 form_joined(const u8*sb,const i64*so,i64 nw,const u64*bk,const float*bv,u64 cap,u32*ow,u32*oa,u32*ob,float*ov,i64 room,int T){unordered_map<string_view,u32> H;H.reserve(nw*2);for(i64 i=0;i<nw;++i)H.emplace(string_view((const char*)sb+so[i],so[i+1]-so[i]),(u32)i);struct J{u32 w,a,b;float v;};vector<vector<J>> P(T);
    #pragma omp parallel for schedule(static) num_threads(T)
    for(i64 i=0;i<nw;++i){int n=so[i+1]-so[i];if(n<3||n>30)continue;string_view s((const char*)sb+so[i],n);for(int k=1;k<n;++k){bool tiny=n<5||((k<2||n-k<2)&&max(k,n-k)<4);auto x=H.find(s.substr(0,k));if(x==H.end())continue;auto y=H.find(s.substr(k));if(y==H.end())continue;u64 key=(u64)x->second<<32|y->second,z=hx(key)&(cap-1);float v=0;while(bk[z]!=~0ull){if(bk[z]==key){v=bv[z];break;}z=(z+1)&(cap-1);}if(v>(tiny?5.f:0.f))P[omp_get_thread_num()].push_back({(u32)i,x->second,y->second,v});}}
    i64 m=0;for(auto&v:P)for(auto&z:v){if(m>=room)return m;ow[m]=z.w;oa[m]=z.a;ob[m]=z.b;ov[m]=z.v;++m;}return m;}
// in how many passages two stems occur together: counted on at most cap evenly spaced passages of the rarer one, scaled up
extern "C" void form_cooc(const i64*ptr,const u32*doc,const u32*tok,const i64*off,const u32*s1,const u32*a,const u32*b,i64 n,int cap,float*out,int T){
    #pragma omp parallel for schedule(dynamic,512) num_threads(T)
    for(i64 i=0;i<n;++i){u32 x=a[i],y=b[i];i64 la=ptr[x+1]-ptr[x],lb=ptr[y+1]-ptr[y];if(la>lb){swap(x,y);swap(la,lb);}if(!la){out[i]=0;continue;}i64 k=max<i64>(1,la/cap),c=0,m=0;for(i64 z=ptr[x];z<ptr[x+1];z+=k){++m;u32 d=doc[z];for(i64 j=off[d];j<off[d+1];++j)if(s1[tok[j]]==y){++c;break;}}out[i]=(float)c*la/m;}}
// sum of the topical directions of the passages a stem occurs in (at most cap of them, evenly spaced), the stem itself left out
extern "C" void form_topic(const i64*ptr,const u32*doc,const u32*tok,const i64*off,const u32*s1,const float*idf,i64 nE,const float*E,int dim,int cap,i64 n,const u32*ids,float*out,int T){
    #pragma omp parallel for schedule(dynamic,256) num_threads(T)
    for(i64 i=0;i<n;++i){u32 x=ids[i];float*o=out+i*dim;i64 l=ptr[x+1]-ptr[x],k=max<i64>(1,l/cap);vector<float> v(dim);for(i64 z=ptr[x];z<ptr[x+1];z+=k){u32 d=doc[z];fill(v.begin(),v.end(),0.f);for(i64 j=off[d];j<off[d+1];++j){u32 t=s1[tok[j]];if(t==x||t>=nE)continue;const float*e=E+(size_t)t*dim;float w=idf[t];for(int a=0;a<dim;++a)v[a]+=w*e[a];}float m=1e-9f;for(float a:v)m+=a*a;m=1/sqrt(m);for(int a=0;a<dim;++a)o[a]+=v[a]*m;}}}
// E-step of Model 1 on the support of a sparse table (rows: question stems, sorted passage stems): expected count per entry, explained mass per passage stem
extern "C" double form_estep(const u32*tok,const i64*off,const u32*map,const i64*qo,const u32*qt,const u32*pd,i64 np,const i64*ptr,const u32*d,const float*t,i64 nt,float*c,double*sd,int T){
    memset(c,0,ptr[nt]*4);memset(sd,0,nt*8);double L=0;
    #pragma omp parallel num_threads(T) reduction(+:L)
    {vector<u32> D;vector<pair<i64,float>> h;
    #pragma omp for schedule(dynamic,256)
    for(i64 i=0;i<np;++i){D.clear();for(i64 j=off[pd[i]];j<off[pd[i]+1];++j)D.push_back(map[tok[j]]);sort(D.begin(),D.end());D.erase(unique(D.begin(),D.end()),D.end());
        for(i64 a=qo[i];a<qo[i+1];++a){u32 q=qt[a];const u32*b=d+ptr[q],*e=d+ptr[q+1];if(b==e)continue;float s=1e-9f;h.clear();for(u32 x:D){b=lower_bound(b,e,x);if(b==e)break;if(*b==x){float v=t[b-d];s+=v;h.push_back({b-d,v});}}L+=log(s/D.size());for(auto&z:h){float v=z.second/s;
            #pragma omp atomic
            c[z.first]+=v;
            #pragma omp atomic
            sd[d[z.first]]+=v;}}}}
    return L;}
}
