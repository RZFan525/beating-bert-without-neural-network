// Query/document text analysis against a unified vocabulary; query-side factor bins.
#include "doc.hpp"
#include <omp.h>
#include <algorithm>
using namespace nr;
using namespace std;
// frequent words indexed by their one-letter deletions; finds words at (Damerau) edit distance one
struct Speller {
  vector<pair<u64,u32>> ix;
  const StrMap*m=nullptr;
  vector<float> df;
  static bool letters(const char*p,size_t n){
    for(size_t i=0;i<n;i++)if(p[i]<'a'||p[i]>'z')return false;
    return true;
  }
  static u64 h(const char*p,size_t n,size_t skip){
    u64 x=1469598103934665603ull;
    for(size_t i=0;i<n;i++)if(i!=skip){
      x^=(u8)p[i];
      x*=1099511628211ull;
    }
    return x^(x>>31);
  }
  void build(const StrMap&s,const double*d,double lo){
    m=&s;
    df.assign(d,d+s.size());
    ix.clear();
    for(u32 i=0;i<s.size();i++){
      size_t n=s.len(i);
      if(d[i]<lo||n<4||n>24||!letters(s.str(i),n))continue;
      for(size_t k=0;k<=n;k++)ix.push_back({h(s.str(i),n,k),i});
    }
    sort(ix.begin(),ix.end());
  }
  static bool one(const char*a,size_t n,const char*b,size_t m){
    size_t i=0;
    while(i<n&&i<m&&a[i]==b[i])i++;
    size_t x=n,y=m;
    while(x>i&&y>i&&a[x-1]==b[y-1]){
      x--;
      y--;
    }
    size_t p=x-i,q=y-i;
    if(p<=1&&q<=1)return p+q>0;
    return p==2&&q==2&&a[i]==b[i+1]&&a[i+1]==b[i];
  }
  // up to two most frequent neighbours that are at least ratio times as frequent
  int find(const char*p,size_t n,double own,double ratio,u32*o)const{
    if(ix.empty()||n<5||n>24||!letters(p,n))return 0;
    u32 b[2]={
      0xFFFFFFFFu,0xFFFFFFFFu
    };
    float v[2]={
      0,0
    };
    for(size_t k=0;k<=n;k++){
      u64 x=h(p,n,k);
      for(auto it=lower_bound(ix.begin(),ix.end(),make_pair(x,0u));it!=ix.end()&&it->first==x;++it){
        u32 u=it->second;
        if(u==b[0]||u==b[1]||df[u]<ratio*max(1.0,own)||!one(p,n,m->str(u),m->len(u)))continue;
        if(df[u]>v[0]){
          v[1]=v[0];
          b[1]=b[0];
          v[0]=df[u];
          b[0]=u;
      } else if(df[u]>v[1]){
          v[1]=df[u];
          b[1]=u;
        }
      }
    }
    int c=0;
    for(int i=0;i<2;i++)if(v[i]>0)o[c++]=b[i];
    return c;
  }
};
struct An {
  StrMap surf,stem;
  vector<char> fm;
  vector<u8> fc;
  Speller sp;
  const u32*st=nullptr;
};
static inline int qlb(int m){
  return m<=2?0:m<=6?m-2:m<=8?5:m<=12?6:7;
}
extern "C" {
  void* an_new(const char*sp,const u64*so,u32 ns,const char*tp,const u64*to,u32 nt,const char*fm,const u8*fc){
    An*a=new An;
    a->surf.pool.assign(sp,sp+so[ns]);
    a->surf.off.assign(so,so+ns+1);
    a->surf.rehash((size_t)ns*2+16);
    a->stem.pool.assign(tp,tp+to[nt]);
    a->stem.off.assign(to,to+nt+1);
    a->stem.rehash((size_t)nt*2+16);
    a->fm.assign(fm,fm+4*FOLDN);
    a->fc.assign(fc,fc+FOLDN);
    return a;
  }
  // a word whose stem is unknown everywhere is read as its most frequent one-edit neighbour, or dropped
  long an_run(void*h,const char*buf,const u64*off,long n,u32*surf,u32*stem,u64 cap,u64*qo,int T){
    An&a=*(An*)h;
    Fold f{
      a.fm.data(),a.fc.data()
    };
    vector<vector<pair<u32,u32>>> out(n);
#pragma omp parallel for schedule(dynamic,256) num_threads(T) if(n>64)
    for(long i=0;i<n;i++){
      Porter po;
      tokenize(buf+off[i],off[i+1]-off[i],f,[&](const string&w,u32){
        u32 s=a.surf.find(w.data(),w.size());
        string t=po(w);
        u32 g=a.stem.find(t.data(),t.size());
        if(g==0xFFFFFFFFu){
          u32 o[2];
          if(!a.st||!a.sp.find(w.data(),w.size(),0,1,o))return;
          s=o[0];
          g=a.st[s];
        }
        out[i].push_back({s==0xFFFFFFFFu?OOV:s,g});
      });
    }
    u64 z=0;
    qo[0]=0;
    for(long i=0;i<n;i++){
      for(auto&p:out[i]){
        if(z<cap){
          surf[z]=p.first;
          stem[z]=p.second;
        }
        z++;
      }
      qo[i+1]=z;
    }
    return z;
  }
  void an_speller(void*h,const double*cf,double lo,const u32*stem){
    An&a=*(An*)h;
    a.st=stem;
    a.sp.build(a.surf,cf,lo);
  }
  // for every rare word (count<=hi): up to two frequent one-edit neighbours. o: 2 per word
  void spell_pairs(void*h,const double*df,double hi,double ratio,u32*o,int T){
    An&a=*(An*)h;
    long S=a.surf.size();
#pragma omp parallel for schedule(dynamic,1024) num_threads(T)
    for(long i=0;i<S;i++){
      o[2*i]=o[2*i+1]=0xFFFFFFFFu;
      if(df[i]>0&&df[i]<=hi)a.sp.find(a.surf.str(i),a.surf.len(i),df[i],ratio,o+2*i);
    }
  }
  void surf_lookup(void*h,const char*buf,const u64*off,long n,u32*out){
    An&a=*(An*)h;
    for(long i=0;i<n;i++)out[i]=a.surf.find(buf+off[i],off[i+1]-off[i]);
  }
  // bins: position x length (48), rarity rank x length (40), rarity (16), rarity in texts of more than 40 words (16)
  void query_bins(const u64*qp,const u32*qt,const u8*ub,long n,int*out,int T){
#pragma omp parallel for schedule(static) num_threads(T) if(n>64)
    for(long q=0;q<n;q++){
      int m=qp[q+1]-qp[q];
      const u32*t=qt+qp[q];
      int*o=out+qp[q]*3;
      int l=qlb(m);
      vector<int> r(m);
      for(int i=0;i<m;i++)r[i]=i;
      stable_sort(r.begin(),r.end(),[&](int x,int y){
        return ub[t[x]]>ub[t[y]];
      });
      for(int k=0;k<m;k++)o[r[k]*3+1]=48+min(k,4)*8+l;
      for(int i=0;i<m;i++){
        o[i*3]=min(i,5)*8+l;
        o[i*3+2]=(m>40?104:88)+ub[t[i]];
      }
    }
  }
}
