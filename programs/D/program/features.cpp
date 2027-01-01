// Dense (query,document) evidence features for the second stage.
#include "doc.hpp"
#include <omp.h>
#include <cfloat>
using namespace nr;
using namespace std;
static const int NF=64;
extern "C" {
  // qp/qt: unigram stems; qs: surface ids; ep/et: all targets (first unigrams in the same order); tw: per-target weight (w*beta product already applied)
  // gk: parameter row of every question (mv: pair classes, al: occurrence factors, dg: length prior, ax: occurrence-context factors). gf: its answer-form tables in up (first estimate) and up2 (residual)
  void feats(const Corpus*c,u32 NU,const u64*qp,const u32*qt,const u32*qs,const u64*ep,const u32*et,const float*tw,const u64*cq,const u32*cd,long n,const u64*tp,const u32*src,const float*V,const u16*cls,const int*gk,const float*mv_,int NV,const float*al_,const float*dg_,const float*ax_, const float*idf,const float*surfidf,double avgdl,const int*gf,const float*const*up,const float*const*up2,float*out,int T){
#pragma omp parallel num_threads(T)
    {
      static thread_local vector<u32> slot,qsl;
      if(slot.size()<NU)slot.assign(NU,0);
      if(qsl.size()<c->S+8)qsl.assign(c->S+8,0);
      vector<u32> used;
      struct Row{
        u32 c;
        float v;
        int nx;
      };
      vector<Row> rows;
      vector<int> head;
      vector<float> a,aid;
      DocBuf z;
      vector<int> tf,tfs,fp;
      vector<pair<int,int>> mt;
      vector<int> imp;
      vector<float> es,ct,yy;
      Near nr_;
      struct Hit{
        u32 j,o;
        float x;
        bool self;
      };
      vector<Hit> hs;
      struct Oc{
        int pos,fl;
      };
      vector<Oc> oc;
      vector<float> tu,sa;
#pragma omp for schedule(dynamic,1)
      for(long q=0;q<n;q++){
        int m=qp[q+1]-qp[q], me=ep[q+1]-ep[q];
        const float*mv=mv_+(size_t)gk[q]*NV,*al=al_+(size_t)gk[q]*NALPHA,*dg=dg_+gk[q]*32,*ax=ax_+gk[q]*NX,*uprior=up?up[gf[q]]:nullptr,*uprior2=up2?up2[gf[q]]:nullptr;
        const u32*t=qt+qp[q];
        const u32*sf=qs+qp[q];
        const u32*e=et+ep[q];
        const float*w=tw+ep[q];
        used.clear();
        rows.clear();
        head.assign(1,-1);
        nr_.query(*c,t,w,m);
        for(int j=0;j<me;j++) for(u64 x=tp[e[j]];x<tp[e[j]+1];x++){
          u32 u=src[x];
          if(!slot[u]){
            slot[u]=head.size();
            head.push_back(-1);
            used.push_back(u);
          }
          rows.push_back({(u32)j,V[x]*mv[cls[x]],head[slot[u]]});
          head[slot[u]]=rows.size()-1;
        }
        // distinct query stems and their importance order
        vector<int> uj;
        for(int j=0;j<m;j++) if(!qsl[t[j]]){
          uj.push_back(j);
          qsl[t[j]]=uj.size();
        }
        int U=uj.size();
        double sidf=0;
        for(int k=0;k<U;k++)sidf+=idf[t[uj[k]]];
        imp.resize(U);
        for(int k=0;k<U;k++)imp[k]=k;
        stable_sort(imp.begin(),imp.end(),[&](int x,int y){
          return idf[t[uj[x]]]>idf[t[uj[y]]];
        });
        for(u64 r=cq[q];r<cq[q+1];r++){
          u32 d=cd[r];
          float*f=out+r*NF;
          memset(f,0,NF*4);
          const u32*tk=c->tok+c->off[d];
          int nt=c->off[d+1]-c->off[d];
          if(!nt)continue;
          if(nt>4000)nt=4000;
          a.assign(me,0);
          aid.assign(me,0);
          int lb=lenbin(nt);
          int WT=nt;
          ct.assign((size_t)WT*m,0);
          hs.clear();
          oc.clear();
          nr_.doc(tk,nt);
          doc_occ(*c,d,z,[&](u32 u){
            return u<NU&&slot[u]!=0;
        },[&](u32 u,const int*b,int nb,float len){
            float p=1.f/len;
            for(int k=0;k<nb;k++)p*=al[b[k]];
            int fl=0;
            for(int s=head[slot[u]];s>=0;s=rows[s].nx){
              float x=p*rows[s].v;
              u32 j=rows[s].c;
              fl|=nr_.strong(z.cur,j,u,x);
              hs.push_back({j,(u32)oc.size(),x,u==t[j]});
            }
            oc.push_back({z.cur,fl});
          });
          nr_.close();
          {
            size_t h=0;
            for(size_t o=0;o<oc.size();o++){
              int e[4];
              nr_.bins(oc[o].pos,oc[o].fl,e);
              float g=ax[e[0]]*ax[e[1]]*ax[e[2]]*ax[e[3]];
              for(;h<hs.size()&&hs[h].o==o;h++){
                float x=hs[h].x*g;
                int j=hs[h].j;
                a[j]+=x;
                if(oc[o].pos<WT)ct[(size_t)oc[o].pos*m+j]+=x;
                if(hs[h].self)aid[j]+=x;
              }
            }
          }
          double s_id=0,s_uni=0;
          for(int j=0;j<me;j++){
            s_uni+=w[j]*log1p(a[j]);
            s_id+=w[j]*log1p(aid[j]);
          }
          f[0]=dg[lb]+s_uni;
          f[1]=s_id;
          f[2]=s_uni-s_id;
          // exact matches
          tf.assign(U,0);
          tfs.assign(U,0);
          fp.assign(U,-1);
          mt.clear();
          int digits=0,caps=0,punct=0,sent=1,rare=0;
          float cur=0,best=0;
          vector<char> insent(U,0);
          int covs=0,bcovs=0;
          float up=0,up2=0;
          tu.assign(nt,0);
          for(int i=0;i<nt;i++){
            u32 v=tk[i]&VMASK;
            int sep=tk[i]>>26&7, cs=tk[i]>>24&3;
            if(i&&sep==SENT){
              sent++;
              if(cur>best){
                best=cur;
                bcovs=covs;
              }
              cur=0;
              covs=0;
              fill(insent.begin(),insent.end(),0);
            }
            if(sep!=SP)punct++;
            if(cs==3)digits++;
            else if(cs)caps++;
            if(v>=c->V){
              rare++;
              continue;
            }
            u32 s=c->stem[v];
            if(uprior){
              float u0=up;
              auto add=[&](u32 x){
                up+=uprior[x];
                if(uprior2)up2+=uprior2[x];
              };
              add(s);
              if(c->isnum[v]){
                int sym=tk[i]>>29;
                add(c->S+(sym==CUR?0:sym==PCT?1:sym==DEG?2:c->isnum[v]==2?3:4));
              }
              if(i+1<nt&&(tk[i+1]&VMASK)<c->V&&(tk[i+1]>>26&7)!=SENT){
                u32 g=bfind(*c,v,tk[i+1]&VMASK);
                if(g!=0xFFFFFFFFu)add(c->base_b+g);
              }
              tu[i]=up-u0;
            }
            int k=qsl[s];
            if(k){
              k--;
              tf[k]++;
              if(fp[k]<0)fp[k]=i;
              mt.push_back({i,k});
              if(!insent[k]){
                insent[k]=1;
                cur+=idf[s];
                covs++;
              }
            }
          }
          if(cur>best){
            best=cur;
            bcovs=covs;
          }
          for(int k=0;k<U;k++) if(tf[k]){
            u32 sv=sf[uj[k]];
            for(auto&x:mt) if(x.second==k&&(tk[x.first]&VMASK)==sv)tfs[k]++;
          }
          double bm=0,bms=0,lm=0,cov=0,covsf=0;
          int nm=0;
          double miss=0;
          for(int k=0;k<U;k++){
            double id=idf[t[uj[k]]];
            double K=0.8*(1-0.6+0.6*nt/avgdl);
            bm+=id*1.8*tf[k]/(tf[k]+K);
            bms+=surfidf[sf[uj[k]]<c->V?sf[uj[k]]:0]*1.8*tfs[k]/(tfs[k]+K);
            if(tf[k]){
              cov+=id;
              nm++;
              lm+=id*log1p((double)tf[k]*50/ (nt+10));
            } else miss=max(miss,id);
            if(tfs[k])covsf+=id;
          }
          f[5]=bm;
          f[6]=bms;
          f[7]=lm;
          f[8]=cov/max(sidf,1e-6);
          f[9]=covsf/max(sidf,1e-6);
          f[10]=U-nm;
          f[11]=miss;
          for(int k=0;k<5;k++) if(k<U){
            int g=imp[k];
            int j=uj[g];
            f[12+k]=log1p(a[j]);
            f[17+k]= tf[g]? (tfs[g]?2:1):0;
            if(k<3) f[22+k]= fp[g]<0? 7: log2(1+fp[g]);
          }
          f[25]=best/max(sidf,1e-6);
          f[26]=bcovs;
          f[27]=sent;
          // adjacency / windows
          double ad=0,adn=0,w3=0,w8=0;
          int lngst=0;
          double lidf=0;
          for(int j=0;j+1<m;j++){
            int k1=qsl[t[j]]-1,k2=qsl[t[j+1]]-1;
            double pw=idf[t[j]]+idf[t[j+1]];
            adn+=pw;
            if(k1==k2||!tf[k1]||!tf[k2])continue;
            bool A=false,B=false,C=false;
            for(auto&x:mt) if(x.second==k1){
              for(auto&y:mt) if(y.second==k2){
                int dd=y.first-x.first;
                if(dd==1)A=true;
                if(dd>0&&dd<=3)B=true;
                if(abs(dd)<=8)C=true;
              }
              if(A)break;
            }
            if(A)ad+=pw;
            if(B)w3+=pw;
            if(C)w8+=pw;
          }
          if(adn>0){
            f[28]=ad/adn;
            f[29]=w3/adn;
            f[30]=w8/adn;
        } else {
            f[28]=f[29]=f[30]=nm?1:0;
          }
          f[31]=ad;
          // longest query n-gram found contiguously
          for(size_t x=0;x<mt.size();x++){
            for(int j=0;j<m;j++) if(qsl[t[j]]-1==mt[x].second){
              int l=1;
              double li=idf[t[j]];
              int i=mt[x].first;
              while(j+l<m&&i+l<nt&&(tk[i+l]&VMASK)<c->V&&c->stem[tk[i+l]&VMASK]==t[j+l]){
                li+=idf[t[j+l]];
                l++;
              }
              if(l>lngst)lngst=l;
              lidf=max(lidf,li);
            }
          }
          f[32]=lngst;
          f[33]=lngst/(float)max(1,m);
          f[34]=lidf/max(sidf,1e-6);
          // minimal span covering all matched distinct terms
          if(nm>=2){
            vector<int> cn(U,0);
            int have=0,lo=0,bs=nt;
            for(size_t hi=0;hi<mt.size();hi++){
              if(!cn[mt[hi].second]++)have++;
              while(have==nm){
                bs=min(bs,mt[hi].first-mt[lo].first+1);
                if(!--cn[mt[lo].second])have--;
                lo++;
              }
            }
            f[35]=log2((double)bs/nm);
          } else f[35]= nm?0:6;
          f[36]=log2(nt);
          f[37]=digits/(float)nt;
          f[38]=caps/(float)nt;
          f[39]=punct/(float)nt;
          f[41]=up/nt;
          f[3]=up2/nt;
          f[42]=(tk[0]>>24&3)?1:0;
          {
            // local evidence: sliding windows and soft proximity between translated matches
            for(int ws=0;ws<2;ws++){
              int W=ws?32:16;
              vector<float>&acc=es;
              acc.assign(m,0);
              double bst=0;
              float sc=nt/(float)min(nt,W);
              if(sc>4)sc=4;
              for(int i=0;i<WT;i++){
                for(int j=0;j<m;j++)acc[j]+=ct[(size_t)i*m+j];
                if(i>=W)for(int j=0;j<m;j++)acc[j]-=ct[(size_t)(i-W)*m+j];
                if(i>=min(W,WT)-1&&((i&3)==3||i==WT-1)){
                  double v=0;
                  for(int j=0;j<m;j++)v+=w[j]*log1p(max(0.f,acc[j])*sc);
                  bst=max(bst,v);
                }
                if(i==min(24,WT)-1&&!ws){
                  double v=0;
                  vector<float> a2(m,0);
                  for(int x=0;x<=i;x++)for(int j=0;j<m;j++)a2[j]+=ct[(size_t)x*m+j];
                  for(int j=0;j<m;j++)v+=w[j]*log1p(a2[j]);
                  f[56]=v;
                }
              }
              f[52+ws]=bst;
            }
            yy.resize((size_t)WT*m);
            float g=nt/50.f;
            for(size_t x=0;x<yy.size();x++){
              float v=ct[x]*g;
              yy[x]=v/(1+v);
            }
            double sa=0,sw=0,na=0,nw=0;
            for(int j=0;j<min(m,40);j++) for(int k=j+1;k<m&&k<j+6;k++){
              if(t[j]==t[k])continue;
              double pw=(w[j]*idf[t[j]]+w[k]*idf[t[k]]);
              float b1=0,b2=0;
              for(int i=0;i<WT;i++){
                float y=yy[(size_t)i*m+j];
                if(y<0.05f)continue;
                for(int d2=-8;d2<=8;d2++){
                  int x=i+d2;
                  if(!d2||x<0||x>=WT)continue;
                  float v=y*yy[(size_t)x*m+k];
                  if(v>b2)b2=v;
                  if(k==j+1&&d2>0&&d2<=3&&v>b1)b1=v;
                }
              }
              nw+=pw;
              sw+=pw*b2;
              if(k==j+1){
                na+=pw;
                sa+=pw*b1;
              }
            }
            f[54]=na>0?sa/na:0;
            f[55]=nw>0?sw/nw:0;
          }
          {
            // sentence level: where the evidence peaks and where the answer form peaks
            int ns=nr_.sid[WT-1]+1;
            sa.assign((size_t)ns*(m+2),0);
            for(int i=0;i<WT;i++){
              float*r=&sa[(size_t)nr_.sid[i]*(m+2)];
              for(int j=0;j<m;j++)r[j]+=ct[(size_t)i*m+j];
              r[m]+=tu[i];
              r[m+1]+=1;
            }
            double be=-1,bf=-1e9;
            int ie=0,ig=0;
            for(int k=0;k<ns;k++){
              float*r=&sa[(size_t)k*(m+2)];
              if(r[m+1]<3&&ns>1)continue;
              float sc=min(4.f,nt/max(8.f,r[m+1]));
              double v=0;
              for(int j=0;j<m;j++)v+=w[j]*log1p(r[j]*sc);
              double fm=r[m]/max(5.f,r[m+1]);
              if(v>be){
                be=v;
                ie=k;
              }
              if(fm>bf){
                bf=fm;
                ig=k;
              }
            }
            float*r=&sa[(size_t)ie*(m+2)],*g=&sa[(size_t)ig*(m+2)];
            double vg=0;
            float sc=min(4.f,nt/max(8.f,g[m+1]));
            for(int j=0;j<m;j++)vg+=w[j]*log1p(g[j]*sc);
            f[58]=max(be,0.0);
            f[59]=r[m]/max(5.f,r[m+1]);
            f[60]=bf>-1e8?bf:0;
            f[61]=vg;
            f[62]=min(ie,6);
            f[63]=r[m+1];
          }
        }
        for(u32 u:used)slot[u]=0;
        for(int j=0;j<m;j++)qsl[t[j]]=0;
      }
    }
  }
  // Evidence sums grow with the length of the question, so they enter the ranker as gaps to the best value among the `top` candidates with the most evidence (column 0). sg: +1 more is better, -1 less is better.
  // skip: per question, 1 = candidates that repeat the query word for word (see verbatim) never serve as the reference
  void gap_feats(float*X,int NF,const int*col,const int*sg,int nc,const u64*cq,long n,int top,const u8*skip,int rc,int T){
#pragma omp parallel num_threads(T)
    {
      vector<int> o;
      vector<float> b(nc);
#pragma omp for schedule(static)
      for(long q=0;q<n;q++){
        long a=cq[q],nd=cq[q+1]-a;
        if(!nd)continue;
        float*x=X+a*NF;
        o.clear();
        for(long i=0;i<nd;i++)if(!skip[q]||!verbatim(x+i*NF+rc))o.push_back(i);
        if(o.empty())for(long i=0;i<nd;i++)o.push_back(i);
        int m=min<long>(top,o.size());
        partial_sort(o.begin(),o.begin()+m,o.end(),[&](int u,int v){
          float p=x[(size_t)u*NF],r=x[(size_t)v*NF];
          return p!=r?p>r:u<v;
        });
        for(int k=0;k<nc;k++){
          float z=x[(size_t)o[0]*NF+col[k]];
          for(int i=1;i<m;i++){
            float v=x[(size_t)o[i]*NF+col[k]];
            z=sg[k]>0?max(z,v):min(z,v);
          }
          b[k]=z;
        }
        for(long i=0;i<nd;i++)for(int k=0;k<nc;k++)x[(size_t)i*NF+col[k]]-=b[k];
      }
    }
  }
}
