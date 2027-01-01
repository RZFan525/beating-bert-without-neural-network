// ASCII bag-of-words reference for English. Build and load on the same host.
// API for one single-threaded caller. Never load an untrusted binary index.
#include <algorithm>
#include <cstdint>
#include <string>
#include <fstream>
#include <vector>
#include <cmath>
#include <unordered_map>
using namespace std;
namespace {
struct Posting { uint32_t id, tf; };
unordered_map<string,vector<Posting>> terms;
vector<string> ids;
vector<uint32_t> lengths;
vector<double> scores, normlen;
vector<uint32_t> touched;
template<class F> void tokenize(const char* s, F cb) {
    string w;
    for(;;++s) {
        unsigned char u=*s;
        if(u>='A' && u<='Z') u+=32;
        if((u>='a' && u<='z') || (u>='0' && u<='9')) {
            if(w.size()<96) w+=char(u);
        } else if(!w.empty()) { cb(w); w.clear(); }
        if(!u)break;
    }
}
void num(ostream &f,uint32_t n) { f.write((char*)&n,4); }
uint32_t getnum(istream &f) { uint32_t n; f.read((char*)&n,4); return n; }
void strw(ostream &f,const string &s) { num(f,s.size());f.write(s.data(),s.size()); }
string strr(istream &f){ string s(getnum(f),'\0');f.read(s.data(),s.size());return s; }
}
extern "C" int add(const char* name,const char* text) try {
    uint32_t i=ids.size(),dl=0;
    ids.emplace_back(name);
    tokenize(text,[&](const string &w) {
        auto &v=terms[w];
        if(v.empty() || v.back().id!=i)v.push_back({i,1});
        else ++v.back().tf;
        ++dl;
    });
    lengths.push_back(dl);
    return 0;
} catch(...){return -1;}
extern "C" int dump_index(const char* path) try {
    ofstream f(path,ios::binary);
    f.exceptions(ios::badbit|ios::failbit);
    num(f,0x424d3235);num(f,ids.size());
    for(size_t j=0;j<ids.size();++j){strw(f,ids[j]);num(f,lengths[j]);}
    num(f,terms.size());
    for(const auto &kv:terms){
        strw(f,kv.first); num(f,kv.second.size());
        f.write((const char*)kv.second.data(),sizeof(Posting)*kv.second.size());
    }
    f.close();return 0;
} catch(...){return -1;}
extern "C" int restore(const char* path) try {
    ifstream f(path,ios::binary);
    f.exceptions(ios::badbit|ios::failbit);
    if(getnum(f)!=0x424d3235)return -1;
    auto n=getnum(f); if(!n)return -1;
    ids.resize(n);normlen.resize(n);scores.assign(n,0);
    double sum=0.;
    for(size_t j=0;j<n;++j){ids[j]=strr(f);normlen[j]=getnum(f);sum+=normlen[j];}
    for(auto &x:normlen)x*=n/max(1.,sum);
    auto m=getnum(f);terms.clear();terms.reserve(m);
    for(size_t j=0;j<m;++j) {
        auto &v=terms[strr(f)];v.resize(getnum(f));
        f.read((char*)v.data(),sizeof(Posting)*v.size());
    }
    return 0;
} catch(...){return -1;}
extern "C" int lookup(const char* text,size_t k,double k1,double b,const char** dst) try {
    touched.clear();
    tokenize(text,[&](const string &w){
        auto it=terms.find(w);
        if(it==terms.end())return;
        const auto &v=it->second;
        double factor=(1.+k1)*log((ids.size()+1.)/(v.size()+.5));
        for(auto t:v){
            auto j=t.id;
            if(scores[j]==0)touched.push_back(j);
            scores[j]+=factor*t.tf/(t.tf+k1*(1.-b+b*normlen[j]));
        }
    });
    k=min(k,touched.size());
    partial_sort(touched.begin(),touched.begin()+k,touched.end(),[](uint32_t a,uint32_t b){
        if(scores[a]!=scores[b])return scores[a]>scores[b];
        return a<b;
    });
    for(size_t j=0;j<k;++j)dst[j]=ids[touched[j]].c_str();
    for(auto i:touched)scores[i]=0;
    return (int) k;
} catch(...){return -1;}
