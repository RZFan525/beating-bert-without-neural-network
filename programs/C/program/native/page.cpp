// The page around a unit. Units of one collection are often overlapping windows of the same page, and long texts are cut into windows by this program itself; the words that explain a question may stand just outside the window.
// (a) neighbours: units that share word 8-grams; (b) bags: words that other windows of the page have before, after or (pages made from one template) in place of the words of this unit; (c) evidence columns of (question, unit) pairs read from the bags.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <omp.h>
#include <vector>
namespace page_{
using namespace std; typedef uint32_t u32; typedef int64_t i64; typedef uint64_t u64; typedef uint8_t u8;
static const u32 NO=0xffffffffu; static const int GRAM=8,SAMPLE=4,MAXDF=40,RUN=12,SHORT=6,LONGEST=400;      // gram length, one gram in SAMPLE (chosen by content), grams in more units are common phrases, least equal stretch, gram length for aligning two texts
static inline u64 roll(const u32*t,int n){u64 h=1469598103934665603ull;for(int k=0;k<n;++k){h=(h^t[k])*0x9E3779B97F4A7C15ull;h^=h>>29;}return h;}
struct E{u64 h;u32 d;}; struct S{vector<i64> o;vector<u32> w;vector<u8> k;};
static S* join(vector<S>&P){S*r=new S();size_t n=0,m=0;for(auto&b:P)n+=b.w.size(),m+=b.o.size();r->w.reserve(n);r->k.reserve(n);r->o.reserve(m+1);for(auto&b:P){i64 z=r->w.size();for(i64 x:b.o)r->o.push_back(z+x);r->w.insert(r->w.end(),b.w.begin(),b.w.end());r->k.insert(r->k.end(),b.k.begin(),b.k.end());S().w.swap(b.w);}r->o.push_back(r->w.size());return r;}
// neighbours of every unit, those with most shared grams first (at most M, k = number of shared grams); text: the text a unit is cut from
extern "C" void* pg_graph(const u32*tok,const i64*off,const u32*text,i64 nu,int M,int T){
    const int B=1024,C=T*8;auto each=[&](i64 d,auto f){for(i64 j=off[d];j+GRAM<=off[d+1];++j){u64 h=roll(tok+j,GRAM);if((h>>7)%SAMPLE==0)f(h);}};vector<vector<i64>> n(C,vector<i64>(B,0));
    #pragma omp parallel for schedule(dynamic,1) num_threads(T)
    for(int c=0;c<C;++c)for(i64 d=nu*c/C;d<nu*(c+1)/C;++d)each(d,[&](u64 h){++n[c][h>>54];});
    vector<i64> at(B+1,0);{i64 z=0;for(int b=0;b<B;++b){at[b]=z;for(int c=0;c<C;++c){i64 x=n[c][b];n[c][b]=z;z+=x;}}at[B]=z;}vector<E> A(at[B]);
    #pragma omp parallel for schedule(dynamic,1) num_threads(T)
    for(int c=0;c<C;++c)for(i64 d=nu*c/C;d<nu*(c+1)/C;++d)each(d,[&](u64 h){A[n[c][h>>54]++]={h,(u32)d};});
    vector<vector<u64>> L(B);
    #pragma omp parallel for schedule(dynamic,1) num_threads(T)
    for(int b=0;b<B;++b){sort(A.begin()+at[b],A.begin()+at[b+1],[](const E&x,const E&y){return x.h!=y.h?x.h<y.h:x.d<y.d;});vector<u32> u;for(i64 i=at[b];i<at[b+1];){i64 j=i;u.clear();while(j<at[b+1]&&A[j].h==A[i].h){if(u.empty()||u.back()!=A[j].d)u.push_back(A[j].d);++j;}if(u.size()>1&&(int)u.size()<=MAXDF)for(u32 x:u)for(u32 y:u)if(text[x]!=text[y])L[b].push_back((u64)x<<32|y);i=j;}}
    vector<E>().swap(A);vector<i64> o(nu+1,0);for(auto&v:L)for(u64 x:v)++o[(x>>32)+1];for(i64 i=0;i<nu;++i)o[i+1]+=o[i];vector<u32> l(o[nu]);{auto w=o;for(auto&v:L){for(u64 x:v)l[w[x>>32]++]=(u32)x;vector<u64>().swap(v);}}vector<S> P(C);
    #pragma omp parallel for schedule(dynamic,1) num_threads(T)
    for(int c=0;c<C;++c){vector<pair<int,u32>> z;for(i64 d=nu*c/C;d<nu*(c+1)/C;++d){P[c].o.push_back(P[c].w.size());auto a=l.begin()+o[d],e=l.begin()+o[d+1];sort(a,e);z.clear();for(auto i=a;i<e;){auto j=i;while(j<e&&*j==*i)++j;z.push_back({-(int)(j-i),*i});i=j;}sort(z.begin(),z.end());for(int k=0;k<M&&k<(int)z.size();++k){P[c].w.push_back(z[k].second);P[c].k.push_back(min(255,-z[k].first));}}}
    return join(P);}
// words around every unit, at most cap, the closest windows first. kind bits: 1 before, 2 after the text both share, 4 in place of it. Windows cut from the same text by this program: the first window, then the nearest ones
extern "C" void* pg_bags(const u32*tok,const i64*off,const u32*s1,const u32*text,i64 nu,const i64*no,const u32*nb,int cap,int T){
    const int C=T*8;vector<S> P(C);
    #pragma omp parallel for schedule(dynamic,1) num_threads(T)
    for(int c=0;c<C;++c){S&b=P[c];vector<pair<u64,int>> h;vector<u8> cov;vector<u32> own;vector<pair<u32,int>> z;
        for(i64 d=nu*c/C;d<nu*(c+1)/C;++d){b.o.push_back(b.w.size());bool cut=(d&&text[d-1]==text[d])||(d+1<nu&&text[d+1]==text[d]);if(!cut&&no[d]==no[d+1])continue;const u32*a=tok+off[d];int n=min<i64>(off[d+1]-off[d],LONGEST);own.clear();for(int i=0;i<n;++i)own.push_back(s1[a[i]]);sort(own.begin(),own.end());z.clear();
            auto add=[&](u32 y,int k){if(binary_search(own.begin(),own.end(),y))return;for(auto&x:z)if(x.first==y){x.second|=k;return;}if((int)z.size()<cap)z.push_back({y,k});};
            if(cut){i64 f=d,e=d+1;while(f&&text[f-1]==text[d])--f;while(e<nu&&text[e]==text[d])++e;auto window=[&](i64 v){for(i64 j=off[v];j<off[v+1];++j)add(s1[tok[j]],v<d?1:2);};if(f<d)window(f);for(i64 g=1;(int)z.size()<cap&&(d-g>f||d+g<e);++g){if(d-g>f)window(d-g);if(d+g<e)window(d+g);}}
            if(n>=SHORT&&no[d]<no[d+1]){h.clear();for(int i=0;i+SHORT<=n;++i)h.push_back({roll(a+i,SHORT),i});sort(h.begin(),h.end());
                for(i64 r=no[d];r<no[d+1];++r){const u32*t=tok+off[nb[r]];int m=min<i64>(off[nb[r]+1]-off[nb[r]],LONGEST),f=m,l=-1,best=0,cur=0;cov.assign(m,0);for(int j=0;j+SHORT<=m;++j){u64 x=roll(t+j,SHORT);auto i=lower_bound(h.begin(),h.end(),make_pair(x,-1));if(i!=h.end()&&i->first==x){for(int g=0;g<SHORT;++g)cov[j+g]=1;f=min(f,j);l=j+SHORT-1;}}
                    for(int j=0;j<m;++j){cur=cov[j]?cur+1:0;best=max(best,cur);}if(best<RUN)continue;for(int j=0;j<m;++j)if(!cov[j])add(s1[t[j]],j<f?1:j>l?2:4);}}
            sort(z.begin(),z.end());for(auto&x:z){b.w.push_back(x.first);b.k.push_back(x.second);}}}
    return join(P);}
extern "C" i64 pg_n(void*h){return ((S*)h)->w.size();}
extern "C" void pg_get(void*h,i64*o,u32*w,u8*k){S*s=(S*)h;memcpy(o,s->o.data(),s->o.size()*8);memcpy(w,s->w.data(),s->w.size()*4);if(k)memcpy(k,s->k.data(),s->k.size());delete s;}
static const int C_=8;
extern "C" int pg_dim(){return C_;}
// columns for the question words the unit itself lacks. Explained: log(1 + 100 x best translation strength); every column is weighted by rarity and zero when nothing is known about the page
// 0 how much better the words before and after explain them than the unit does, 1 the same for words in place of its own, 2 share found literally before, 3 after, 4 in place, 5 share not found although the page is known, 6 column 0 for the rarest missing word, 7 rarity of the rarest word found before or after
extern "C" void pg_cols(const u32*tok,const i64*off,const u32*s1,const float*idf,i64 nS,const i64*bo,const u32*bw,const u8*bk,const i64*ptr,const u32*td,const float*tt,const i64*qo,const u32*qt,i64 nq,const i64*co,const u32*cd,float*out,int T){
    #pragma omp parallel num_threads(T)
    {static thread_local vector<int> slot;if((i64)slot.size()<nS)slot.assign(nS,-1);vector<float> tab,X,Y,Z;vector<u32> used,u;vector<u8> in,fd;
    #pragma omp for schedule(dynamic,4)
    for(i64 q=0;q<nq;++q){tab.clear();u.clear();for(i64 i=qo[q];i<qo[q+1];++i)if(qt[i]!=NO)u.push_back(s1[qt[i]]);sort(u.begin(),u.end());u.erase(unique(u.begin(),u.end()),u.end());int m=u.size();float I=1e-6f;for(u32 y:u)I+=max(0.f,idf[y]);
        auto row=[&](u32 x)->float*{if(slot[x]<0){slot[x]=used.size();used.push_back(x);tab.resize(tab.size()+m,0.f);}return &tab[(size_t)slot[x]*m];};for(int i=0;i<m;++i){row(u[i]);for(i64 k=ptr[u[i]];k<ptr[u[i]+1];++k)row(td[k])[i]=tt[k];}
        for(i64 r=co[q];r<co[q+1];++r){float*o=out+r*C_;for(int k=0;k<C_;++k)o[k]=0;u32 d=cd[r];if(!m||bo[d]==bo[d+1])continue;X.assign(m,0.f);Y.assign(m,0.f);Z.assign(m,0.f);in.assign(m,0);fd.assign(m,0);
            for(i64 j=off[d];j<off[d+1];++j){u32 y=s1[tok[j]];int s=slot[y];if(s<0)continue;const float*t=&tab[(size_t)s*m];for(int i=0;i<m;++i){X[i]=max(X[i],t[i]);in[i]|=u[i]==y;}}
            for(i64 j=bo[d];j<bo[d+1];++j){u32 y=bw[j];int s=slot[y];if(s<0)continue;const float*t=&tab[(size_t)s*m];for(int i=0;i<m;++i){float&b=bk[j]&3?Y[i]:Z[i];b=max(b,t[i]);if(u[i]==y)fd[i]|=bk[j];}}
            float rare=-1;for(int i=0;i<m;++i){if(in[i])continue;float w=max(0.f,idf[u[i]]),l=log1p(100*X[i]),g=max(0.f,log1p(100*Y[i])-l);o[0]+=w*g/I;o[1]+=w*max(0.f,log1p(100*Z[i])-l)/I;if(fd[i]&1)o[2]+=w/I;if(fd[i]&2)o[3]+=w/I;if(fd[i]==4)o[4]+=w/I;if(!fd[i])o[5]+=w/I;if(fd[i]&3)o[7]=max(o[7],w/10);if(w>rare){rare=w;o[6]=g;}}}
        for(u32 x:used)slot[x]=-1;
        used.clear();}}}
}
