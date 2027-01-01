// Text layer shared by every stage: JSON-lines reader, normaliser, tokenizer with layout flags, English stemmer.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <string>
#include <string_view>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>
#include "fold.h"
typedef uint8_t u8;
typedef uint16_t u16;
typedef uint32_t u32;
typedef uint64_t u64;
typedef int32_t i32;
typedef int64_t i64;
using std::string;
using std::string_view;
using std::vector;

[[noreturn]] static void die(const string& m){ fprintf(stderr,"fatal: %s\n",m.c_str()); exit(3); }

struct Map {
  const char* p=nullptr;
  size_t n=0;
  void open(const string& f){
    int fd=::open(f.c_str(),O_RDONLY);
    if(fd<0) die("cannot open "+f);
    struct stat s;
    fstat(fd,&s);
    n=s.st_size;
    if(n){
      p=(const char*)mmap(nullptr,n,PROT_READ,MAP_PRIVATE,fd,0);
      if(p==MAP_FAILED) die("mmap "+f);
    }
    ::close(fd);
  }
};
template<class T> static void dump(const string& f,const T* d,size_t n){
  FILE* o=fopen(f.c_str(),"wb");
  if(!o) die("write "+f);
  size_t w=0;
  while(w<n){
    size_t r=fwrite(d+w,sizeof(T),std::min<size_t>(n-w,1<<26),o);
    if(!r) die("short write "+f);
    w+=r;
  }
  if(fclose(o)) die("close "+f);
}

// ---- unicode
static const char* fold_table[0x20A0];
static bool fold_ready=false;
static void init_text(){
  if(fold_ready) return;
  for(int i=0;i<NFOLD;i++) if(FOLD[i].cp<0x20A0) fold_table[FOLD[i].cp]=FOLD[i].s;
  fold_ready=true;
}
static inline const char* fold(u32 c){
  if(c<0x20A0) return fold_table[c];
  if(c>=0xFB00&&c<=0xFF5A) for(int i=0;i<NFOLD;i++) if(FOLD[i].cp==c) return FOLD[i].s;
  return nullptr;
}
static inline bool is_sep(u32 c){
  return c<0xAA||(c>=0xAB&&c<=0xB4)||(c>=0xB6&&c<=0xB8)||(c>=0xBB&&c<=0xBF)||c==0xD7||c==0xF7 ||(c>=0x2B0&&c<=0x36F)||(c>=0x2000&&c<=0x2BFF)
      ||(c>=0x3000&&c<=0x303F)||(c>=0xE000&&c<=0xF8FF)||(c>=0xFE00&&c<=0xFE0F)||c>=0x1F000||c==0xFEFF||c==0xFFFD;
}
static inline u32 decode(const u8*& s,const u8* e){
  u32 c=*s++;
  if(c<0x80) return c;
  int k=c>=0xF0?3:c>=0xE0?2:c>=0xC0?1:-1;
  if(k<0) return 0xFFFD;
  c&=0x3F>>k;
  while(k--){ if(s>=e||(*s&0xC0)!=0x80) return 0xFFFD; c=c<<6|(*s++&0x3F);}
  return c;
}
static inline void put(string& o,u32 c){
  if(c<0x80) o+=char(c);
  else if(c<0x800){ o+=char(0xC0|c>>6); o+=char(0x80|(c&63)); } else if(c<0x10000){
    o+=char(0xE0|c>>12);
    o+=char(0x80|((c>>6)&63));
    o+=char(0x80|(c&63));
  } else {
    o+=char(0xF0|c>>18);
    o+=char(0x80|((c>>12)&63));
    o+=char(0x80|((c>>6)&63));
    o+=char(0x80|(c&63));
  }
}

// ---- tokenizer
// Flags describe layout that a bag of words throws away.
enum : u8 { F_CAP=1, F_UPPER=2, F_SENT=4, F_PAREN=8, F_PUNCT=16, F_NUM=32, F_QMARK=64, F_TITLE=128 };
struct Tokenizer {
  vector<u32> cp;
  string w;
  static bool dig(u32 c){ return c>='0'&&c<='9'; }
  static bool low(u32 c){ return c>='a'&&c<='z'; }
  static bool upp(u32 c){ return c>='A'&&c<='Z'; }
  static bool apo(u32 c){
    return c=='\''||c==0x2019||c==0x2018||c==0x02BC||c==0x60||c==0xB4;
  }
  static bool word(u32 c){ return c<0x80?(low(c)||upp(c)||dig(c)):(fold(c)||!is_sep(c)); }
  static bool letter(u32 c){ return word(c)&&!dig(c); }
  template<class F> void run(string_view t,u8 base,F emit){
    cp.clear();
    const u8* s=(const u8*)t.data();
    const u8* e=s+t.size();
    while(s<e){
      u32 c=decode(s,e);
      if(c==0xAD||(c>=0x200B&&c<=0x200F)||(c>=0x202A&&c<=0x202E)||c==0xFEFF) continue;
      cp.push_back(c);
    }
    size_t n=cp.size();
    auto at=[&](size_t i)->u32{ return i<n?cp[i]:' '; };
    u8 pend=F_SENT;
    size_t i=0;
    while(i<n){
      u32 c=cp[i];
      if(!word(c)){
        if(c=='$'||c==0xA3||c==0x20AC||c==0xA5){
          w="$";
          emit(w,u8(base|pend));
          pend=0;
        } else if(c=='%'){
          w="%";
          emit(w,u8(base|pend));
          pend=0;
        } else if((c==0xB0||c==0x2103||c==0x2109)&&i&&(dig(cp[i-1])||cp[i-1]==' ')){
          w="\xC2\xB0";
          emit(w,u8(base|pend));
          pend=0;
        } else if(c=='('||c=='[') pend|=F_PAREN;
        else if(c=='?') pend|=F_SENT|F_QMARK;
        else if(c=='!'||c=='.'||c==0x2026||c=='\n'||c==0x2022||c==0x3002){
          u32 d=at(i+1);
          if(c!='.'||d==' '||d=='\n'||upp(d)||d=='"'||d==0x201D||d==')') pend|=F_SENT;
          else pend|=F_PUNCT;
        } else if(c!=' '&&c!='\t'&&c!=0xA0) pend|=F_PUNCT;
        i++;
        continue;
      }
      // a word starts here
      u8 fl=base|pend;
      pend=0;
      w.clear();
      if(upp(c)) fl|=F_CAP;
      bool alldig=true,dotted=false;
      size_t seg=0,upper=0,letters=0;
      bool stop=false;
      while(i<n&&!stop){
        c=cp[i];
        if(word(c)){
          if(dig(c)){
            w+=char(c);
            seg++;
            i++;
            continue;
          }
          if(alldig&&!w.empty()){  // 5mg -> 5 mg, but keep ordinals 1st 2nd 3rd 10th together
            u32 a=at(i)|32,b=at(i+1)|32;
            bool ord=!word(at(i+2))&&((a=='s'&&b=='t')||(a=='n'&&b=='d')||(a=='r'&&b=='d')||(a=='t'&&b=='h'));
            if(!ord) break;
          }
          alldig=false;
          letters++;
          if(upp(c)){ upper++; w+=char(c+32); } else if(c<0x80) w+=char(c);
          else if(const char* f=fold(c)) w+=f;
          else put(w,c);
          seg++;
          i++;
          continue;
        }
        u32 d=at(i+1);
        if(apo(c)&&letter(d)&&!alldig){
          if((d|32)=='s'&&!word(at(i+2))){ i+=2; stop=true; } else { i++; seg=0; }
          continue;
        }
        if(c=='.'){
          if(alldig&&dig(d)&&w.find('.')==string::npos){
            w+='.';
            i++;
            continue;
          }
          if(seg==1&&letters==w.size()&&(dotted||w.size()==1)&&letter(d)&&!word(at(i+2))){
            dotted=true;
            seg=0;
            i++;
            continue;
          }
        }
        if(c==','&&alldig&&w.find('.')==string::npos&&dig(d)&&dig(at(i+2))&&dig(at(i+3))&&!dig(at(i+4))){ i++; continue; }
        if(c=='&'&&word(d)&&!alldig){
          w+='&';
          i++;
          seg=0;
          continue;
        }
        if(w.size()==1&&letters==1){
          if(c=='+'&&d=='+'){ w+="++"; i+=2; } else if(c=='#') { w+='#'; i++; }
        }
        break;
      }
      if(w.size()>48) w.resize(48);
      if(alldig) fl|=F_NUM;
      if(letters>=2&&upper==letters) fl|=F_UPPER;
      if(!w.empty()) emit(w,fl);
    }
  }
};

// ---- JSON lines
static inline void skip_ws(const char*& p,const char* e){ while(p<e&&(*p==' '||*p=='\t'||*p=='\r')) p++; }
static inline u32 hex4(const char* p){
  u32 v=0;
  for(int i=0;i<4;i++){ char c=p[i]; v=v*16+(c<='9'?c-'0':(c|32)-'a'+10);}
  return v;
}
static void json_string(const char*& p,const char* e,string* o){
  if(p>=e||*p!='"') die("bad JSON");
  p++;
  while(p<e&&*p!='"'){
    if(*p!='\\'){
      const char* q=p;
      while(q<e&&*q!='"'&&*q!='\\') q++;
      if(o) o->append(p,q-p);
      p=q;
      continue;
    }
    if(++p>=e) break;
    char c=*p++;
    u32 u=0;
    switch(c){
      case 'n':u='\n';
      break;
      case 't':u='\t';
      break;
      case 'r':u='\r';
      break;
      case 'b':u='\b';
      break;
      case 'f':u='\f';
      break;
      case 'u': if(p+4>e) die("bad escape");
      u=hex4(p);
      p+=4;
      if(u>=0xD800&&u<0xDC00&&p+6<=e&&p[0]=='\\'&&p[1]=='u'){
        u32 l=hex4(p+2);
        if(l>=0xDC00&&l<0xE000){ u=0x10000+((u-0xD800)<<10)+(l-0xDC00); p+=6; }
      }
      if(u>=0xD800&&u<0xE000) u=0xFFFD;
      break;
      default: u=(u8)c;
    }
    if(o) put(*o,u);
  }
  if(p>=e) die("unterminated JSON string");
  p++;
}
static void skip_value(const char*& p,const char* e){
  if(p<e&&*p=='"'){ json_string(p,e,nullptr); return; }
  int d=0;
  while(p<e){
    if(*p=='"'){ json_string(p,e,nullptr); continue; }
    if(*p=='{'||*p=='[') d++;
    else if(*p=='}'||*p==']'){ if(!d) return; d--; } else if(*p==','&&!d) return;
    p++;
  }
}
static void json_record(const char* p,const char* e,string& id,string& title,string& text){
  id.clear();
  title.clear();
  text.clear();
  string key;
  skip_ws(p,e);
  if(p>=e||*p++!='{') die("bad record");
  while(true){
    skip_ws(p,e);
    if(p>=e||*p=='}') break;
    if(*p==','){ p++; continue; }
    key.clear();
    json_string(p,e,&key);
    skip_ws(p,e);
    if(p>=e||*p++!=':') die("bad record");
    skip_ws(p,e);
    string* o=key=="id"?&id:key=="title"?&title:key=="text"?&text:nullptr;
    if(o&&p<e&&*p=='"') json_string(p,e,o);
    else skip_value(p,e);
  }
  if(id.empty()) die("record without id");
}

static inline u64 mix64(u64 x){
  x^=x>>30;
  x*=0xbf58476d1ce4e5b9ull;
  x^=x>>27;
  x*=0x94d049bb133111ebull;
  return x^(x>>31);
}
static inline u64 hash_str(string_view s){
  u64 h=1469598103934665603ull;
  for(char c:s){ h^=(u8)c; h*=1099511628211ull; }
  return mix64(h);
}

// ---- English suffix stripping (Porter's second algorithm, written from its rule list)
struct Stemmer {
  string s;
  size_t r1,r2;
  vector<char> cons_y;
  bool v(size_t i) const {
    char c=s[i];
    if(c=='y') return !cons_y[i];
    return c=='a'||c=='e'||c=='i'||c=='o'||c=='u';
  }
  bool ends(const char* x) const {
    size_t n=strlen(x);
    return s.size()>=n&&!memcmp(s.data()+s.size()-n,x,n);
  }
  bool has_vowel(size_t n) const {
    for(size_t i=0;i<n;i++) if(v(i)) return true;
    return false;
  }
  bool short_syl(size_t n) const {
    if(n==2) return v(0)&&!v(1);
    if(n>=3) return !v(n-3)&&v(n-2)&&!v(n-1)&&s[n-1]!='w'&&s[n-1]!='x'&&!(s[n-1]=='y'&&cons_y[n-1]);
    return false;
  }
  void cut(size_t k){ s.resize(s.size()-k); cons_y.resize(s.size()); }
  void rep(size_t k,const char* x){
    cut(k);
    s+=x;
    cons_y.resize(s.size(),0);
  }
  string operator()(const string& w){
    if(w.size()<=2) return w;
    for(char c:w) if(c<'a'||c>'z') return w;
    static const char* exc[][2]={{"skis","ski"},{"skies","sky"},{"dying","die"},{"lying","lie"},{"tying","tie"},{"idly","idl"},{"gently","gentl"},
        {"ugly","ugli"},{"early","earli"},{"only","onli"},{"singly","singl"},{"sky","sky"},{"news","news"},{"howe","howe"},{"atlas","atlas"},
        {"cosmos","cosmos"},{"bias","bias"},{"andes","andes"},{"texas","texas"},{"has","has"},{"was","was"},{"does","does"},{"this","this"}};
    for(auto& x:exc) if(w==x[0]) return x[1];
    s=w;
    cons_y.assign(s.size(),0);
    for(size_t i=0;i<s.size();i++) if(s[i]=='y'&&(i==0||v(i-1))) cons_y[i]=1;
    size_t n=s.size();
    r1=n;
    if(!s.compare(0,5,"gener")||!s.compare(0,5,"arsen")) r1=5;
    else if(!s.compare(0,6,"commun")) r1=6;
    else for(size_t i=1;i<n;i++) if(!v(i)&&v(i-1)){ r1=i+1; break; }
    r2=n;
    for(size_t i=r1+1;i<n;i++) if(!v(i)&&v(i-1)){ r2=i+1; break; }
    if(ends("sses")) cut(2);
    else if(ends("ied")||ends("ies")) { if(s.size()>4) cut(2); else cut(1); } else if(ends("us")||ends("ss")) {} else if(ends("s")&&s.size()>2
        &&has_vowel(s.size()-2)) cut(1);
    static const char* keep[]={"inning","outing","canning","herring","earring","proceed","exceed","succeed"};
    for(auto x:keep) if(s==x) return s;
    {
      size_t k=0;
      if(ends("eedly")||ends("eed")){ k=ends("eedly")?5:3; if(s.size()-k>=r1) rep(k,"ee"); } else {
        k=ends("ingly")?5:ends("edly")?4:ends("ing")?3:ends("ed")?2:0;
        if(k&&has_vowel(s.size()-k)){
          cut(k);
          size_t m=s.size();
          if(ends("at")||ends("bl")||ends("iz")) rep(0,"e");
          else if(m>=2&&s[m-1]==s[m-2]&&strchr("bdfgmnprt",s[m-1])) cut(1);
          else if(r1>=m&&short_syl(m)) rep(0,"e");
        }
      }
    }
    if(s.size()>2&&s.back()=='y'&&!v(s.size()-2)){ s.back()='i'; }
    {
      static const char* t2[][2]={{"ization","ize"},{"ational","ate"},{"fulness","ful"},{"ousness","ous"},{"iveness","ive"},{"tional","tion"},
          {"biliti","ble"},{"lessli","less"},{"entli","ent"},{"ation","ate"},{"alism","al"},{"aliti","al"},{"ousli","ous"},{"iviti","ive"},{"fulli",
          "ful"},{"enci","ence"},{"anci","ance"},{"abli","able"},{"izer","ize"},{"ator","ate"},{"alli","al"},{"bli","ble"}};
      bool done=false;
      for(auto& x:t2) if(ends(x[0])){
        size_t k=strlen(x[0]);
        if(s.size()-k>=r1) rep(k,x[1]);
        done=true;
        break;
      }
      if(!done){
        if(ends("ogi")){ if(s.size()-3>=r1&&s.size()>3&&s[s.size()-4]=='l') cut(1); } else if(ends("li")){
          if(s.size()-2>=r1&&s.size()>2&&strchr("cdeghkmnrt",s[s.size()-3])) cut(2);
        }
      }
    }
    {
      static const char* t3[][2]={{"ational","ate"},{"tional","tion"},{"alize","al"},{"icate","ic"},{"iciti","ic"},{"ical","ic"},{"ness",""},{"ful",
          ""}};
      bool done=false;
      for(auto& x:t3) if(ends(x[0])){
        size_t k=strlen(x[0]);
        if(s.size()-k>=r1) rep(k,x[1]);
        done=true;
        break;
      }
      if(!done&&ends("ative")&&s.size()-5>=r2) cut(5);
    }
    {
      static const char* t4[]={"ement","ance","ence","able","ible","ment","ant","ent","ism","ate","iti","ous","ive","ize","al","er","ic"};
      bool done=false;
      for(auto x:t4) if(ends(x)){
        size_t k=strlen(x);
        if(s.size()-k>=r2) cut(k);
        done=true;
        break;
      }
      if(!done&&ends("ion")&&s.size()-3>=r2&&s.size()>3&&(s[s.size()-4]=='s'||s[s.size()-4]=='t')) cut(3);
    }
    if(ends("e")){ size_t m=s.size()-1; if(m>=r2||(m>=r1&&!short_syl(m))) cut(1); } else if(ends("l")&&s.size()-1>=r2&&s.size()>1
        &&s[s.size()-2]=='l') cut(1);
    return s;
  }
};
