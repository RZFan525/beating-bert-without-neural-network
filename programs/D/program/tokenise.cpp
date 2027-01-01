// Corpus -> binary token store. Deterministic regardless of thread count.
#include "text.hpp"
#include <cstdio>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <omp.h>
#include <atomic>
using namespace nr;
using namespace std;
namespace {
  struct MMap {
    const char*p=nullptr;
    size_t n=0;
    int fd=-1;
    bool open_(const char*path){
      fd=::open(path,O_RDONLY);
      if(fd<0)return false;
      struct stat st;
      fstat(fd,&st);
      n=st.st_size;
      p=n?(const char*)mmap(0,n,PROT_READ,MAP_PRIVATE,fd,0):nullptr;
      if(n)madvise((void*)p,n,MADV_SEQUENTIAL);
      return true;
    }
    ~MMap(){
      if(p)munmap((void*)p,n);
      if(fd>=0)::close(fd);
    }
  };
  void put_utf8(u32 c,string&s){
    enc(c,s);
  }
  int hx(char c){
    return c<='9'?c-'0':(c|32)-'a'+10;
  }
  // parse JSON string starting after the opening quote; returns pointer after closing quote
  const char* jstr(const char*p,const char*e,string&out){
    out.clear();
    while(p<e&&*p!='"'){
      if(*p!='\\'){
        const char*q=p;
        while(q<e&&*q!='"'&&*q!='\\')++q;
        out.append(p,q-p);
        p=q;
        continue;
      }
      ++p;
      if(p>=e)break;
      char c=*p++;
      switch(c){
        case 'n':out+='\n';
        break;
        case 't':out+='\t';
        break;
        case 'r':out+='\r';
        break;
        case 'b':case 'f':out+=' ';
        break;
        case 'u': {
          if(e-p<4)return e;
          u32 v=0;
          for(int i=0;i<4;i++)v=v*16+hx(p[i]);
          p+=4;
          if(v>=0xD800&&v<0xDC00&&e-p>=6&&p[0]=='\\'&&p[1]=='u'){
            u32 lo=0;
            for(int i=0;i<4;i++)lo=lo*16+hx(p[2+i]);
            if(lo>=0xDC00&&lo<0xE000){
              v=0x10000+((v-0xD800)<<10)+(lo-0xDC00);
              p+=6;
            }
          }
          if(v>=0xD800&&v<0xE000)v=0xFFFD;
          if(v==0)v=' ';
          put_utf8(v,out);
          break;
        }
        default: out+=c;
      }
    }
    return p<e?p+1:e;
  }
  struct Rec {
    string id,title,text;
  };
  void parse_line(const char*p,const char*e,Rec&r){
    r.id.clear();
    r.title.clear();
    r.text.clear();
    string key,val;
    while(p<e&&*p!='{')++p;
    if(p<e)++p;
    while(p<e){
      while(p<e&&*p!='"'&&*p!='}')++p;
      if(p>=e||*p=='}')break;
      p=jstr(p+1,e,key);
      while(p<e&&(*p==' '||*p==':'||*p=='\t'))++p;
      if(p<e&&*p=='"'){
        p=jstr(p+1,e,val);
      }
      else {
        const char*q=p;
        int depth=0;
        while(q<e){
          if(*q=='"'){
            string tmp;
            q=jstr(q+1,e,tmp);
            continue;
          }
          if(*q=='['||*q=='{')depth++;
          else if(*q==']'||*q=='}'){
            if(!depth)break;
            depth--;
          } else if(*q==','&&!depth)break;
          ++q;
        }
        val.assign(p,q-p);
        if(val=="null")val.clear();
        p=q;
      }
      if(key=="id")r.id=val;
      else if(key=="title")r.title=val;
      else if(key=="text")r.text=val;
      while(p<e&&*p!=','&&*p!='}')++p;
      if(p<e&&*p==',')++p;
    }
  }
  struct Out {
    FILE*f;
    string path;
    Out(const string&p):path(p){
      f=fopen(p.c_str(),"wb");
    }
    ~Out(){
      if(f)fclose(f);
    }
    template<class T> void w(const T*x,size_t n){
      if(n&&fwrite(x,sizeof(T),n,f)!=n)abort();
    }
  };
}
extern "C" {
  // returns number of docs, or -1
  long prep_corpus(const char*path,const char*fmap,const u8*fcls,const char*outdir,int threads){
    MMap m;
    if(!m.open_(path))return -1;
    Fold fold{
      fmap,fcls
    };
    string od(outdir);
    int T=threads;
    size_t blocks=T*8;
    vector<size_t> cut(blocks+1);
    cut[0]=0;
    cut[blocks]=m.n;
    for(size_t i=1;i<blocks;i++){
      size_t p=m.n/blocks*i;
      while(p<m.n&&p>0&&m.p[p-1]!='\n')++p;
      cut[i]=p;
    }
    for(size_t i=1;i<=blocks;i++) cut[i]=max(cut[i],cut[i-1]);
    struct Part {
      StrMap v;
      vector<u32> cf;
      vector<u32> tok;
      vector<u32> len;
      vector<u16> tl;
      string ids;
      vector<u32> idl;
    };
    vector<Part> parts(blocks);
#pragma omp parallel for schedule(dynamic,1) num_threads(T)
    for(size_t b=0;b<blocks;b++){
      Part&P=parts[b];
      Rec r;
      const char*p=m.p+cut[b],*e=m.p+cut[b+1];
      while(p<e){
        const char*q=(const char*)memchr(p,'\n',e-p);
        if(!q)q=e;
        if(q-p>2){
          parse_line(p,q,r);
          size_t n0=P.tok.size();
          auto em=[&](const string&w,u32 fl){
            u32 id=P.v.add(w.data(),w.size());
            if(id==P.cf.size())P.cf.push_back(0);
            P.cf[id]++;
            P.tok.push_back(id|fl<<24);
          };
          if(r.title.size()) tokenize(r.title.data(),r.title.size(),fold,em);
          size_t n1=P.tok.size();
          tokenize(r.text.data(),r.text.size(),fold,em);
          P.len.push_back(P.tok.size()-n0);
          P.tl.push_back(min<size_t>(65535,n1-n0));
          P.ids+=r.id;
          P.idl.push_back(r.id.size());
        }
        p=q+1;
      }
    }
    // merge vocab
    StrMap g;
    vector<u64> cf;
    vector<vector<u32>> mp(blocks);
    for(size_t b=0;b<blocks;b++){
      auto&P=parts[b];
      mp[b].resize(P.v.size());
      for(u32 i=0;i<P.v.size();i++){
        u32 id=g.add(P.v.str(i),P.v.len(i));
        if(id==cf.size())cf.push_back(0);
        cf[id]+=P.cf[i];
        mp[b][i]=id;
      }
      P.v=StrMap();
      P.cf.clear();
    }
    u32 V=g.size();
    vector<u32> ord(V);
    for(u32 i=0;i<V;i++)ord[i]=i;
    auto cmp=[&](u32 a,u32 b){
      if(cf[a]!=cf[b])return cf[a]>cf[b];
      size_t la=g.len(a),lb=g.len(b);
      int c=memcmp(g.str(a),g.str(b),min(la,lb));
      return c?c<0:la<lb;
    };
    sort(ord.begin(),ord.end(),cmp);
    u32 VK=min<u32>(V,VMASK-1);
    vector<u32> inv(V,OOV);
    for(u32 i=0;i<VK;i++)inv[ord[i]]=i;
    // write
    {
      Out a(od+"/vocab.bin"),b(od+"/vocab.off"),c(od+"/cf.u32");
      u64 o=0;
      b.w(&o,1);
      for(u32 i=0;i<VK;i++){
        u32 s=ord[i];
        a.w(g.str(s),g.len(s));
        o+=g.len(s);
        b.w(&o,1);
        u32 x=min<u64>(cf[s],0xFFFFFFFFull);
        c.w(&x,1);
      }
    }
    // stems
    {
      StrMap sm;
      vector<u32> st(VK);
      vector<u64> scf;
      Porter po;
      for(u32 i=0;i<VK;i++){
        string s(g.str(ord[i]),g.len(ord[i]));
        string t=po(s);
        u32 id=sm.add(t.data(),t.size());
        if(id==scf.size())scf.push_back(0);
        scf[id]+=cf[ord[i]];
        st[i]=id;
      }
      vector<u32> so(sm.size()),si(sm.size());
      for(u32 i=0;i<so.size();i++)so[i]=i;
      stable_sort(so.begin(),so.end(),[&](u32 a,u32 b){
        return scf[a]>scf[b];
      });
      for(u32 i=0;i<so.size();i++)si[so[i]]=i;
      for(auto&x:st)x=si[x];
      Out a(od+"/stem.u32"),b(od+"/svocab.bin"),c(od+"/svocab.off");
      a.w(st.data(),st.size());
      u64 o=0;
      c.w(&o,1);
      for(u32 i=0;i<so.size();i++){
        b.w(sm.str(so[i]),sm.len(so[i]));
        o+=sm.len(so[i]);
        c.w(&o,1);
      }
    }
    long N=0;
    {
      Out t(od+"/tok.u32"),o(od+"/off.u64"),l(od+"/tlen.u16"),i(od+"/ids.bin"),j(od+"/ids.off");
      u64 z=0,y=0;
      o.w(&z,1);
      j.w(&y,1);
      for(size_t b=0;b<blocks;b++){
        auto&P=parts[b];
#pragma omp parallel for num_threads(T)
        for(size_t x=0;x<P.tok.size();x++){
          u32 v=P.tok[x];
          P.tok[x]=(v&0xFF000000u)|inv[mp[b][v&VMASK]];
        }
        t.w(P.tok.data(),P.tok.size());
        for(u32 L:P.len){
          z+=L;
          o.w(&z,1);
        }
        l.w(P.tl.data(),P.tl.size());
        i.w(P.ids.data(),P.ids.size());
        for(u32 L:P.idl){
          y+=L;
          j.w(&y,1);
        }
        N+=P.len.size();
        P=Part();
      }
    }
    return N;
  }
  // Tokenise many texts against an existing vocabulary. buf: concatenated utf8, off: n+1. OOV words -> OOV id; writes tokens (cap) and token offsets.
  long tok_texts(const char*buf,const u64*off,long n,const char*fmap,const u8*fcls,const char*vpool,const u64*voff,u32 V,u32*tok,u64 cap,u64*toff,int threads){
    Fold fold{
      fmap,fcls
    };
    StrMap g;
    g.pool.assign(vpool,vpool+voff[V]);
    g.off.assign(voff,voff+V+1);
    g.rehash((size_t)V*2+16);
    vector<vector<u32>> out(n);
#pragma omp parallel for schedule(dynamic,256) num_threads(threads)
    for(long i=0;i<n;i++) tokenize(buf+off[i],off[i+1]-off[i],fold,[&](const string&w,u32 fl){
      u32 id=g.find(w.data(),w.size());
      out[i].push_back((id==0xFFFFFFFFu?OOV:id)|fl<<24);
    });
    u64 z=0;
    toff[0]=0;
    for(long i=0;i<n;i++){
      for(u32 t:out[i]){
        if(z<cap)tok[z]=t;
        z++;
      }
      toff[i+1]=z;
    }
    return z;
  }
}
