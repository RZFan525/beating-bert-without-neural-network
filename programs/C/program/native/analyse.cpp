// Parallel corpus analysis: JSONL -> forward token ids aligned to a given vocabulary (new words appended by frequency), flags, unit offsets, unit->document map,
// external ids, content fingerprints and surface-format masks. Documents longer than WHOLE tokens are cut into overlapping windows of MAXU tokens that repeat the title.
#include "text.h"
#include "format.h"
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <fcntl.h>
#include <memory>
#include <omp.h>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>
using namespace std;
namespace an{
static const int TITLE=16;
typedef uint32_t u32; typedef uint64_t u64; typedef int64_t i64;
static inline u64 hs(const char*p,size_t n){u64 h=0xcbf29ce484222325ULL^n;while(n>=8){u64 k;memcpy(&k,p,8);h=(h^k)*0x9FB21C651E98DF25ULL;h^=h>>32;p+=8;n-=8;}u64 k=0;memcpy(&k,p,n);h=(h^k)*0x9FB21C651E98DF25ULL;h^=h>>29;h*=0x9FB21C651E98DF25ULL;return h^(h>>32);}
struct SMap {   // string -> dense id
    vector<u32> slot; vector<u64> hv; vector<u32> st; string arena; u32 mask=0;
    SMap(u32 cap=1<<12){slot.assign(cap,0);mask=cap-1;st.push_back(0);}
    u32 size()const{return hv.size();}
    string_view key(u32 i)const{return string_view(arena).substr(st[i],st[i+1]-st[i]);}
    void grow(){u32 c=(mask+1)*2;slot.assign(c,0);mask=c-1;for(u32 i=0;i<hv.size();++i){u32 j=hv[i]&mask;while(slot[j])j=(j+1)&mask;slot[j]=i+1;}}
    i64 find(string_view s)const{u64 h=hs(s.data(),s.size());u32 j=h&mask;while(slot[j]){u32 i=slot[j]-1;if(hv[i]==h&&key(i)==s)return i;j=(j+1)&mask;}return -1;}
    u32 add(string_view s){u64 h=hs(s.data(),s.size());u32 j=h&mask;while(slot[j]){u32 i=slot[j]-1;if(hv[i]==h&&key(i)==s)return i;j=(j+1)&mask;}
        slot[j]=hv.size()+1;hv.push_back(h);arena.append(s);st.push_back(arena.size());u32 r=hv.size()-1;if(hv.size()*2>mask)grow();return r;}
};
static bool jstr(const char*&p,const char*e,string&o){ // p at opening quote
    if(*p!='"')return false;
    ++p;o.clear();
    auto hex=[&](const char*q){u32 v=0;for(int i=0;i<4;++i){char c=q[i];v=v*16+(c<='9'?c-'0':(c|32)-'a'+10);}return v;};
    while(p<e){const char*b=p;while(p<e&&*p!='"'&&*p!='\\')++p;o.append(b,p-b);if(p>=e)return false;if(*p=='"'){++p;return true;}
        ++p;char c=*p++;switch(c){case 'n':o+='\n';break;case 't':o+='\t';break;case 'r':o+='\r';break;case 'b':case 'f':o+=' ';break;
            case 'u':{u32 v=hex(p);p+=4;if(v>=0xD800&&v<0xDC00&&p+6<=e&&p[0]=='\\'&&p[1]=='u'){u32 w=hex(p+2);p+=6;v=0x10000+((v-0xD800)<<10)+(w-0xDC00);}
                if(v<0x80)o+=char(v?v:32);else if(v<0x800){o+=char(0xC0|v>>6);o+=char(0x80|(v&63));}else if(v<0x10000){o+=char(0xE0|v>>12);o+=char(0x80|((v>>6)&63));o+=char(0x80|(v&63));}
                else{o+=char(0xF0|v>>18);o+=char(0x80|((v>>12)&63));o+=char(0x80|((v>>6)&63));o+=char(0x80|(v&63));}break;}
            default:o+=c;}}
    return false;
}
static bool jline(const char*p,const char*e,string&id,string&ti,string&tx){
    id.clear();ti.clear();tx.clear();string k,tmp;bool gi=false,gt=false;while(p<e&&*p!='{')++p;++p;
    while(p<e){while(p<e&&(*p==' '||*p==','))++p;if(p>=e||*p=='}')break;if(!jstr(p,e,k))return false;while(p<e&&(*p==' '||*p==':'))++p;
        if(*p=='"'){string&d=k=="id"?id:k=="title"?ti:k=="text"?tx:tmp;if(!jstr(p,e,d))return false;if(k=="id")gi=true;if(k=="text")gt=true;}
        else{int dep=0;while(p<e&&!(dep==0&&(*p==','||*p=='}'))){if(*p=='{'||*p=='[')++dep;else if(*p=='}'||*p==']')--dep;else if(*p=='"'){if(!jstr(p,e,tmp))return false;continue;}++p;}}}
    return gi&&gt;
}
struct Part{SMap v;vector<u32> cf,df,last,tok;vector<uint8_t> fl;vector<u32> len,du;string ids;vector<u32> idl;vector<u64> hash,mask;vector<uint8_t> sty;};
static u64 fp(const string&a){return hs(a.data(),a.size());}
static void put(const string&path,const void*p,size_t n){FILE*f=fopen(path.c_str(),"wb");if(!f||(n&&fwrite(p,1,n,f)!=n)){perror(path.c_str());exit(3);}fclose(f);}
// preset: newline separated words that keep their position as id (may be empty)
extern "C" i64 analyse(const char*src,const char*outdir,const char*preset,i64 preset_n,int WHOLE,int MAXU,int STEP,int T){
    string out(outdir);int fd=open(src,O_RDONLY);struct stat sb;fstat(fd,&sb);size_t N=sb.st_size;const char*m=(const char*)mmap(0,N,PROT_READ,MAP_PRIVATE,fd,0);madvise((void*)m,N,MADV_WILLNEED);
    int C=N<(1u<<22)?1:T*4;vector<size_t> b(C+1,0);b[C]=N;for(int i=1;i<C;++i){size_t p=N/C*i;while(p<N&&m[p]!='\n')++p;b[i]=min(N,p+1);}
    vector<Part> P(C);atomic<int> bad{0};
    #pragma omp parallel for num_threads(T) schedule(dynamic,1)
    for(int c=0;c<C;++c){Part&q=P[c];string id,ti,tx,nm;size_t p=b[c];u32 d=0;
        while(p<b[c+1]){const char*nl=(const char*)memchr(m+p,'\n',b[c+1]-p);size_t e=nl?nl-m:b[c+1];if(e>p+1){
                if(!jline(m+p,m+e,id,ti,tx)){++bad;}
                else{q.ids+=id;q.idl.push_back(id.size());string body=ti.empty()?tx:ti+". "+tx;q.hash.push_back(fp(body));q.mask.push_back(fmt::passage(body.data(),body.size()));q.sty.push_back(fmt::style(body.data(),body.size()));normalise(body.data(),body.size(),nm);size_t s0=q.tok.size();
                    tokenise(nm,[&](const string&w,uint8_t f){u32 t=q.v.add(w);if(t>=q.cf.size()){q.cf.push_back(0);q.df.push_back(0);q.last.push_back(0);}q.tok.push_back(t);q.fl.push_back(f);});
                    size_t n=q.tok.size()-s0;
                    if(n>(size_t)WHOLE){size_t tl=0;if(!ti.empty()){string nt;normalise(ti.data(),ti.size(),nt);tokenise(nt,[&](const string&,uint8_t){++tl;});tl=min<size_t>(tl,TITLE);}
                        vector<u32> a(q.tok.begin()+s0,q.tok.end());vector<uint8_t> b_(q.fl.begin()+s0,q.fl.end());q.tok.resize(s0);q.fl.resize(s0);u32 k=0;
                        for(size_t st=0;;st+=STEP){size_t en=min(n,st+MAXU);if(st&&tl){q.tok.insert(q.tok.end(),a.begin(),a.begin()+tl);q.fl.insert(q.fl.end(),b_.begin(),b_.begin()+tl);}size_t z=q.tok.size();q.tok.insert(q.tok.end(),a.begin()+st,a.begin()+en);q.fl.insert(q.fl.end(),b_.begin()+st,b_.begin()+en);if(st)q.fl[z]|=1;q.len.push_back(en-st+(st?tl:0));++k;if(en==n)break;}
                        q.du.push_back(k);}
                    else{q.len.push_back(n);q.du.push_back(1);}
                    {size_t z=s0;for(size_t u=q.len.size()-q.du.back();u<q.len.size();++u){++d;for(size_t j=z;j<z+q.len[u];++j){u32 t=q.tok[j];++q.cf[t];if(q.last[t]!=d){q.last[t]=d;++q.df[t];}}z+=q.len[u];}}}}
            p=e+1;}
    }
    if(bad){fprintf(stderr,"bad json lines %d\n",(int)bad);return -1;}
    const int S=64;vector<SMap> G(S);vector<vector<u64>> gcf(S),gdf(S);vector<vector<u32>> loc(C);for(int c=0;c<C;++c)loc[c].resize(P[c].v.size());
    #pragma omp parallel for num_threads(T) schedule(dynamic,1)
    for(int s=0;s<S;++s)for(int c=0;c<C;++c){SMap&v=P[c].v;for(u32 i=0;i<v.size();++i)if((v.hv[i]>>58)==(u64)s){u32 g=G[s].add(v.key(i));if(g>=gcf[s].size()){gcf[s].push_back(0);gdf[s].push_back(0);}gcf[s][g]+=P[c].cf[i];gdf[s][g]+=P[c].df[i];loc[c][i]=g;}}
    SMap pv(1<<12);{const char*p=preset,*e=preset+preset_n;while(p<e){const char*q=(const char*)memchr(p,'\n',e-p);if(!q)q=e;pv.add(string_view(p,q-p));p=q+1;}}u32 V0=pv.size();
    struct E{u64 cf;u32 s,i;};vector<E> all;vector<vector<u32>> gm(S);vector<u32> cf(V0,0),df(V0,0);for(int s=0;s<S;++s){gm[s].resize(G[s].size());for(u32 i=0;i<G[s].size();++i){i64 k=V0?pv.find(G[s].key(i)):-1;if(k>=0){gm[s][i]=k;cf[k]=min<u64>(gcf[s][i],0xffffffffu);df[k]=gdf[s][i];}else all.push_back({gcf[s][i],(u32)s,i});}}
    sort(all.begin(),all.end(),[&](const E&a,const E&b){return a.cf!=b.cf?a.cf>b.cf:G[a.s].key(a.i)<G[b.s].key(b.i);});
    string voc(preset,preset_n);if(preset_n&&voc.back()!='\n')voc+='\n';for(u32 r=0;r<all.size();++r){gm[all[r].s][all[r].i]=V0+r;voc.append(G[all[r].s].key(all[r].i));voc+='\n';cf.push_back(min<u64>(all[r].cf,0xffffffffu));df.push_back(gdf[all[r].s][all[r].i]);}
    vector<i64> ts(C+1,0),ds(C+1,0);for(int c=0;c<C;++c){ts[c+1]=ts[c]+P[c].tok.size();ds[c+1]=ds[c]+P[c].len.size();}
    i64 nt=ts[C],nd=ds[C];int f1=open((out+"/tok.bin").c_str(),O_CREAT|O_TRUNC|O_WRONLY,0644),f2=open((out+"/flg.bin").c_str(),O_CREAT|O_TRUNC|O_WRONLY,0644);vector<i64> off(nd+1,0);
    auto pw=[](int fd,const char*p,size_t n,off_t o){while(n){ssize_t k=pwrite(fd,p,min<size_t>(n,1u<<30),o);if(k<=0){perror("pwrite");exit(3);}p+=k;n-=k;o+=k;}};
    #pragma omp parallel for num_threads(T) schedule(dynamic,1)
    for(int c=0;c<C;++c){Part&q=P[c];vector<u32> mp(q.v.size());for(u32 i=0;i<mp.size();++i)mp[i]=gm[q.v.hv[i]>>58][loc[c][i]];for(auto&t:q.tok)t=mp[t];
        pw(f1,(char*)q.tok.data(),q.tok.size()*4,ts[c]*4);pw(f2,(char*)q.fl.data(),q.fl.size(),ts[c]);i64 o=ts[c];for(size_t j=0;j<q.len.size();++j){off[ds[c]+j]=o;o+=q.len[j];}vector<u32>().swap(q.tok);vector<uint8_t>().swap(q.fl);}
    off[nd]=nt;close(f1);close(f2);string ids;vector<i64> io(1,0);for(auto&q:P){ids+=q.ids;for(u32 l:q.idl)io.push_back(io.back()+l);}
    put(out+"/off.bin",off.data(),off.size()*8);put(out+"/voc.txt",voc.data(),voc.size());put(out+"/cf.bin",cf.data(),cf.size()*4);put(out+"/df.bin",df.data(),df.size()*4);put(out+"/ids.bin",ids.data(),ids.size());put(out+"/idoff.bin",io.data(),io.size()*8);
    {vector<u32> ud;vector<u64> h,k;vector<uint8_t> y;u32 z=0;for(auto&q:P){for(u32 n:q.du){for(u32 i=0;i<n;++i)ud.push_back(z);++z;}h.insert(h.end(),q.hash.begin(),q.hash.end());k.insert(k.end(),q.mask.begin(),q.mask.end());y.insert(y.end(),q.sty.begin(),q.sty.end());}put(out+"/unit.bin",ud.data(),ud.size()*4);put(out+"/hash.bin",h.data(),h.size()*8);put(out+"/fmt.bin",k.data(),k.size()*8);put(out+"/sty.bin",y.data(),y.size());}
    munmap((void*)m,N);close(fd);fprintf(stderr,"units %ld tokens %ld known words %u new words %zu\n",(long)nd,(long)nt,V0,all.size());return nd;
}
// Tokenise n texts (concatenated) -> strings joined by '\n', flags, counts per text
extern "C" i64 toks(const char*buf,const i64*off,i64 n,char*out,i64 cap,uint8_t*fl,u32*cnt){
    i64 o=0,k=0;string nm;for(i64 i=0;i<n;++i){normalise(buf+off[i],off[i+1]-off[i],nm);u32 c=0;tokenise(nm,[&](const string&w,uint8_t f){if(o+(i64)w.size()+1>cap)return;memcpy(out+o,w.data(),w.size());o+=w.size();out[o++]='\n';fl[k++]=f;++c;});cnt[i]=c;}return o;}
extern "C" i64 stems(const char*voc,i64 n,int level,char*out,i64 cap){ // newline separated words -> newline separated stems
    i64 o=0;const char*p=voc,*e=voc+n;while(p<e){const char*q=(const char*)memchr(p,'\n',e-p);if(!q)q=e;string s=Stem::run(string(p,q-p),level);if(o+(i64)s.size()+1>cap)return -1;memcpy(out+o,s.data(),s.size());o+=s.size();out[o++]='\n';p=q+1;}return o;}
extern "C" void fmt_qs(const char*t,const i64*o,i64 n,u32*out){for(i64 i=0;i<n;++i)out[i]=fmt::question(t+o[i],o[i+1]-o[i]);}
}
