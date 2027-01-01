// Token-level view of a document: units (stems, number classes, frequent bigrams) with multiplicative context factors.
#pragma once
#include "text.hpp"
#include <cmath>
namespace nr {
  static const int NCTX=3000;
  // factor layout (offsets into alpha)
  enum {
    F_POS=0, F_SENT=16, F_NEXT=32, F_PREV=32+NCTX+8, F_CASE=32+2*(NCTX+8), F_TF=F_CASE+64, F_LEN=F_TF+8, F_KIND=F_LEN+16, F_BPOS=F_KIND+4, F_BLEN=F_BPOS+16, NALPHA=F_BLEN+16
  };
  struct Corpus {
    const u32*tok;
    const u64*off;
    long N;
    const u32*stem;
    u32 V;
    u32 S;
    const u8*isnum;
    const u8*idfb;
    const u32*ctxid;  // vid -> context word id (<NCTX) or NCTX
    const u64*bkey;
    const u32*bval;
    u64 bmask;
    u32 base_b;
    const u8*ub;
    float ls,lp;
};  // ls, lp: trend of the length factors (stems, phrases) beyond the last length bin // bigram hash: key (a<<24|b)+1
  static inline int posbin(int i){
    static const int t[8]={
      0,1,2,3,4,4,5,5
    };
    if(i<8)return t[i];
    if(i<12)return 6;
    if(i<16)return 7;
    if(i<24)return 8;
    if(i<32)return 9;
    if(i<48)return 10;
    if(i<64)return 11;
    if(i<96)return 12;
    if(i<128)return 13;
    if(i<256)return 14;
    return 15;
  }
  static inline int lenbin(int n){
    if(n<8)return 0;
    if(n<16)return 1;
    if(n<24)return 2;
    if(n<32)return 3;
    if(n<40)return 4;
    if(n<48)return 5;
    if(n<56)return 6;
    if(n<64)return 7;
    if(n<80)return 8;
    if(n<96)return 9;
    if(n<112)return 10;
    if(n<128)return 11;
    if(n<160)return 12;
    if(n<224)return 13;
    if(n<400)return 14;
    return 15;
  }
  static inline int sentbin(int k,bool first){
    int b=k<4?k:k<6?4:k<9?5:k<14?6:7;
    return b+(first?0:8);
  }
  static inline u32 bfind(const Corpus&c,u32 a,u32 b){
    if(!c.bkey)return 0xFFFFFFFFu;
    u64 k=((u64)a<<24|b)+1;
    u64 h=(k*0x9E3779B97F4A7C15ull)>>20&c.bmask;
    while(c.bkey[h]){
      if(c.bkey[h]==k)return c.bval[h];
      h=(h+1)&c.bmask;
    }
    return 0xFFFFFFFFu;
  }
  struct Occ {
    u32 unit;
    u16 nb;
    int b[8];
  };
  struct DocBuf {
    std::vector<u8> tf,oc;
    std::vector<int> sp;
    std::vector<u8> fs;
    std::vector<std::pair<u32,u32>> so;
    int cur=0;
  };
  // calls cb(unit, bins*, nbins) for each occurrence. want(unit) filters cheaply before bins are computed.
  template<class W,class F> static inline void doc_occ(const Corpus&c,long d,DocBuf&z,W want,F cb){
    const u32*t=c.tok+c.off[d];
    int n=c.off[d+1]-c.off[d];
    if(!n)return;
    if(n>4000)n=4000;
    z.tf.assign(n,1);
    z.oc.assign(n,0);
    z.sp.resize(n);
    z.fs.resize(n);
    // tf and occurrence index per stem
    z.so.resize(n);
    for(int i=0;i<n;i++)z.so[i]={
      (t[i]&VMASK)<c.V? c.stem[t[i]&VMASK]:0xFFFFFFFFu,(u32)i
    };
    std::sort(z.so.begin(),z.so.end());
    for(int i=0;i<n;){
      int j=i;
      while(j<n&&z.so[j].first==z.so[i].first)j++;
      for(int k=i;k<j;k++){
        z.tf[z.so[k].second]=std::min(255,j-i);
        z.oc[z.so[k].second]=std::min(255,k-i);
      }
      i=j;
    }
    int sp=0;
    bool first=true;
    for(int i=0;i<n;i++){
      int sep=t[i]>>26&7;
      if(i&&sep==SENT){
        sp=0;
        first=false;
      } else if(i)sp++;
      z.sp[i]=sp;
      z.fs[i]=first;
    }
    int lb=lenbin(n);
    int b[10];
    float l1=n,l2=n;
    if(n>600){
      l1=600*powf(n/600.f,1-c.ls);
      l2=600*powf(n/600.f,1-c.lp);
    }
    // effective length: 1/len times the continued trend
    for(int i=0;i<n;i++){
      z.cur=i;
      u32 v=t[i]&VMASK;
      if(v>=c.V)continue;
      u32 u=c.stem[v];
      int nc=-1;
      if(c.isnum&&c.isnum[v]){
        int sym=t[i]>>29;
        nc= sym==CUR?0:sym==PCT?1:sym==DEG?2:c.isnum[v]==2?3:4;
      }
      bool w1=want(u), w2=nc>=0&&want(c.S+nc);
      if(w1||w2){
        int nx,pv;
        if(i+1<n){
          int s=t[i+1]>>26&7;
          nx= s!=SP? NCTX+s-1 : (int)c.ctxid[t[i+1]&VMASK];
          if(s==JOIN)nx=NCTX+7;
          if((t[i+1]&VMASK)>=c.V)nx=NCTX;
          if(s==SP&&nx==NCTX)nx=NCTX+6;
        } else nx=NCTX+1;
        int s=t[i]>>26&7;
        if(i==0)pv=NCTX+1;
        else if(s!=SP) pv= s==JOIN?NCTX+7:NCTX+s-1;
        else {
          u32 a=t[i-1]&VMASK;
          pv= a<c.V?(int)c.ctxid[a]:NCTX;
          if(pv==NCTX)pv=NCTX+6;
        }
        b[0]=F_POS+posbin(i);
        b[1]=F_SENT+sentbin(z.sp[i],z.fs[i]);
        b[2]=F_NEXT+nx;
        b[3]=F_PREV+pv;
        b[4]=F_CASE+(t[i]>>24&3)*16+std::min<int>(15,c.idfb[v]);
        b[5]=F_TF+std::min<int>(4,z.tf[i])-1+(z.oc[i]?4:0);
        b[6]=F_LEN+lb;
        if(w1){
          b[7]=F_KIND;
          cb(u,b,8,l1);
        }
        if(w2){
          b[7]=F_KIND+1;
          cb(c.S+nc,b,8,l1);
        }
      }
      if(i+1<n&&c.bkey&&(t[i+1]&VMASK)<c.V&&(t[i+1]>>26&7)!=SENT){
        u32 g=bfind(c,v,t[i+1]&VMASK);
        if(g!=0xFFFFFFFFu&&want(c.base_b+g)){
          b[0]=F_BPOS+posbin(i);
          b[1]=F_SENT+sentbin(z.sp[i],z.fs[i]);
          b[2]=F_KIND+2;
          b[3]=F_BLEN+lb;
          cb(c.base_b+g,b,4,l2);
        }
      }
    }
  }
  // Query-dependent context of one occurrence: how many / how much of the query is strongly supported nearby, and exact phrase continuation. 32 extra log-factors.
  static const int NX=32;
  struct Near {
    std::vector<u64> pm,sm;
    std::vector<int> sid;
    std::vector<float> jw;
    const Corpus*c;
    const u32*t,*tk;
    int m,L;
    void query(const Corpus&c_,const u32*t_,const float*qw,int m_){
      c=&c_;
      t=t_;
      m=m_;
      jw.assign(m,0);
      double z=0;
      for(int j=0;j<m;j++){
        jw[j]=qw[j]*(1+c->ub[t[j]]);
        z+=jw[j];
      }
      for(auto&x:jw)x/=std::max(z,1e-9);
    }
    void doc(const u32*tk_,int n){
      tk=tk_;
      L=std::min(n,4000);
      pm.assign(L+1,0);
    }
    int strong(int pos,int j,u32 unit,float x){
      if(x>0.5f&&j<64)pm[pos]|=1ull<<j;
      int f=0;
      if(unit<c->S&&t[j]==unit){
        if(j+1<m&&pos+1<L&&(tk[pos+1]&VMASK)<c->V&&c->stem[tk[pos+1]&VMASK]==t[j+1])f|=1;
        if(j&&pos&&(tk[pos-1]&VMASK)<c->V&&c->stem[tk[pos-1]&VMASK]==t[j-1])f|=2;
      }
      return f;
    }
    void close(){
      sm.assign(1,0);
      sid.assign(L+1,0);
      int k=0;
      for(int e=0;e<L;e++){
        if(e&&(tk[e]>>26&7)==SENT){
          k++;
          sm.push_back(0);
        }
        sid[e]=k;
        sm[k]|=pm[e];
      }
    }
    int share(u64 mk)const{
      float v=0;
      while(mk){
        int j=__builtin_ctzll(mk);
        mk&=mk-1;
        v+=jw[j];
      }
      return std::min(7,(int)(v*7.999f));
    }
    void bins(int pos,int fl,int*o)const{
      u64 mk=0;
      for(int e=std::max(0,pos-8);e<=std::min(L-1,pos+8);e++)mk|=pm[e];
      o[0]=std::min(7,__builtin_popcountll(mk));
      o[1]=8+fl;
      o[2]=12+share(mk);
      o[3]=20+share(sm[sid[pos]]);
    }
  };
}
