// Text normalisation: UTF-8 -> folded word tokens with surface flags. No external lexicons.
#pragma once
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>
#include <algorithm>
namespace nr {
  using std::string;
  using std::vector;
  typedef uint32_t u32;
  typedef uint64_t u64;
  typedef uint16_t u16;
  typedef uint8_t u8;
  // token = vid | case<<24 | sep<<26 | sym<<29
  enum Sep {
    SP=0, COMMA=1, SENT=2, COLON=3, OPENB=4, CLOSEB=5, QUOTE=6, JOIN=7
  };
  enum Sym {
    NOSYM=0, CUR=1, PCT=2, DEG=3
  };
  static const u32 VMASK=0xFFFFFF, OOV=0xFFFFFF;
  // fold table: for code points < FOLDN: 4 bytes (up to 3 ascii chars, 0-terminated) ; first byte 0 = not a folded letter
  // cls table: 0 other, 1 letter kept as itself(utf8), 2 cjk-like single-char token, 3 combining mark/format char: skip
  static const u32 FOLDN=0x3000;
  struct Fold {
    const char* map;
    const u8* cls;
  };
  static inline u32 dec(const u8*& p,const u8* e){
    u32 c=*p++;
    if(c<0x80) return c;
    int n = c>=0xF0?3: c>=0xE0?2: c>=0xC0?1:0;
    if(!n) return 0xFFFD;
    c &= (n==3?0x07:n==2?0x0F:0x1F);
    while(n-- && p<e && (*p&0xC0)==0x80) c=(c<<6)|(*p++&0x3F);
    return c;
  }
  static inline void enc(u32 c,string&s){
    if(c<0x80) s+=char(c);
    else if(c<0x800){
      s+=char(0xC0|c>>6);
      s+=char(0x80|(c&63));
    }
    else if(c<0x10000){
      s+=char(0xE0|c>>12);
      s+=char(0x80|((c>>6)&63));
      s+=char(0x80|(c&63));
    }
    else {
      s+=char(0xF0|c>>18);
      s+=char(0x80|((c>>12)&63));
      s+=char(0x80|((c>>6)&63));
      s+=char(0x80|(c&63));
    }
  }
  static inline bool isup(u32 c){
    return c>='A'&&c<='Z';
  }
  static inline bool islo(u32 c){
    return c>='a'&&c<='z';
  }
  static inline bool isdg(u32 c){
    return c>='0'&&c<='9';
  }
  static const size_t MAXW=48;
  // kind of code point: 0 separator, 1 ascii letter, 2 digit, 3 folded latin, 4 other letter, 5 cjk, 6 skip
  static inline int kind(u32 c,const Fold&f){
    if(c<0x80){
      if(isup(c)||islo(c))return 1;
      if(isdg(c))return 2;
      return 0;
    }
    if(c<FOLDN){
      if(f.map[4*c])return 3;
      u8 k=f.cls[c];
      return k==1?4: k==3?6: 0;
    }
    if((c>=0x3040&&c<=0x30FF)||(c>=0x3400&&c<=0x9FFF)||(c>=0xAC00&&c<=0xD7AF)||(c>=0x20000&&c<=0x2FFFF)) return 5;
    if(c>=0xFE00&&c<=0xFE0F) return 6;
    if(c==0xFB01||c==0xFB02||c==0xFB00) return 3;  // ligatures handled below
    if(c>=0xFF21&&c<=0xFF5A) return 4;
    return 0;
  }
  // emit(word, flags)
  template<class F> void tokenize(const char* s,size_t n,const Fold& f,F emit){
    const u8*p=(const u8*)s,*e=p+n;
    string w;
    w.reserve(64);
    u32 prev=' ';
    int sep=SENT;
    int sym=0;
    bool first=true;
    auto rank=[](int x){
      static const int r[8]={
        0,3,7,4,6,5,2,1
      };
      return r[x];
    };
    auto up=[&](int x){
      if(rank(x)>rank(sep)) sep=x;
    };
    while(p<e){
      const u8* q=p;
      u32 c=dec(p,e);
      int k=kind(c,f);
      if(k==6){
        continue;
      }
      if(k==0){
        // separator characters
        switch(c){
          case '.': case '!': case '?': case 0x2026: {
            const u8* r=p;
            u32 d= r<e?dec(r,e):' ';
            if(d==' '||d=='\n'||d=='\t'||d=='\r'||d=='"'||d==0x201D||d==')'||d=='.'||d==0xA0) up(SENT);
            else if(isup(d)&&islo(prev)) up(SENT);
            else up(JOIN);
            break;
          }
          case '\n': case 0x2022: case 0xB7: case '|': case '*': up(SENT);
          break;
          case ',': case ';': up(COMMA);
          break;
          case ':': case 0x2013: case 0x2014: case '=': case 0xBB: case '>': up(COLON);
          break;
          case '(': case '[': case '{': up(OPENB);
          break;
          case ')': case ']': case '}': up(CLOSEB);
          break;
          case '"': case 0x201C: case 0x201D: case 0x2018: case 0x2019: case '\'': up(QUOTE);
          break;
          case '-': {
            const u8* r=p;
            u32 d= r<e?dec(r,e):' ';
            if(prev==' '&&d==' ') up(COLON);
            else up(JOIN);
            break;
          }
          case '/': case '&': case '_': case '@': case '+': case '#': case 0x2010: case 0x2011: up(JOIN);
          break;
          case '$': case 0xA3: case 0x20AC: case 0xA5: sym=CUR;
          break;
          default: break;
        }
        prev=c;
        continue;
      }
      if(k==5){
        w.clear();
        enc(c,w);
        emit(w,(u32)(sep<<2));
        sep=JOIN;
        sym=0;
        prev=c;
        continue;
      }
      // start of a word
      w.clear();
      int nup=0,nlet=0,ndig=0;
      bool cap=false;
      bool start=true;
      bool alldig=true;
      p=q;
      {
        // dotted acronym: (letter '.')+ [letter]
        const u8* r=q;
        string a;
        int up_=0;
        while(r+1<e&&(isup(*r)||islo(*r))&&r[1]=='.'){
          if(isup(*r))up_++;
          a+=char(*r|32);
          r+=2;
        }
        if(!a.empty()&&r<e&&(isup(*r)||islo(*r))){
          u32 g=' ';
          const u8*r2=r+1;
          if(r2<e)g=dec(r2,e);
          if(kind(g,f)==0||kind(g,f)==5){
            if(isup(*r))up_++;
            a+=char(*r|32);
            r++;
          }
        }
        if(a.size()>=2&&a.size()<=8&&(r>=e||!(isup(*r)||islo(*r)||isdg(*r)))){
          emit(a,(u32)((up_?2:0)|(sep<<2)));
          sep=SP;
          sym=0;
          prev='.';
          p=r;
          continue;
        }
      }
      while(p<e){
        const u8* q2=p;
        c=dec(p,e);
        k=kind(c,f);
        if(k==1){
          if(ndig && alldig && w.size()){
            // digits followed by letters: split unless ordinal or single letter
            const u8* r=q2;
            int m=0;
            char b[4]={
              0
            };
            while(r<e && m<4){
              const u8*r2=r;
              u32 d=dec(r,e);
              if(d<0x80&&(isup(d)||islo(d))){
                if(m<3)b[m]=d|32;
                m++;
            } else {
                r=r2;
                break;
              }
            }
            bool ord = m==2 && ((b[0]=='s'&&b[1]=='t')||(b[0]=='n'&&b[1]=='d')||(b[0]=='r'&&b[1]=='d')||(b[0]=='t'&&b[1]=='h'));
            if(m>=2 && !ord){
              p=q2;
              break;
            }
          }
          if(isup(c)){
            nup++;
            if(start)cap=true;
            c|=32;
          }
          nlet++;
          alldig=false;
          if(w.size()<MAXW) w+=char(c);
      } else if(k==2){
          ndig++;
          if(w.size()<MAXW) w+=char(c);
        }
        else if(k==3){
          alldig=false;
          nlet++;
          if(c==0xFB01) w+="fi";
          else if(c==0xFB02) w+="fl";
          else if(c==0xFB00) w+="ff";
          else for(const char*m=f.map+4*c;*m;++m) if(w.size()<MAXW) w+=*m;
        }
        else if(k==4){
          alldig=false;
          nlet++;
          if(w.size()<MAXW) enc(c>=0x391&&c<=0x3A9?c+32:c>=0x410&&c<=0x42F?c+32:c,w);
        }
        else if(k==6){
          continue;
        }
        else {
          // possible internal punctuation
          const u8* r=p;
          u32 d= r<e?dec(r,e):' ';
          int kd= r<=e&&p<e?kind(d,f):0;
          if((c=='\''||c==0x2019||c==0x2BC||c=='`')&&!alldig&&(kd==1||kd==3)){
            // possessive 's
            if((d=='s'||d=='S')){
              const u8* r3=r;
              u32 g= r3<e?dec(r3,e):' ';
              int kg= r<e?kind(g,f):0;
              if(kg==0||kg==5){
                p=r;
                prev='s';
                break;
              }
            }
            continue;  // drop apostrophe, join
          }
          if(c=='.'&&alldig&&kd==2&&w.size()){
            // decimal
            w+='.';
            continue;
          }
          if(c==','&&alldig&&kd==2&&w.size()){
            // thousands separator: exactly three digits follow
            const u8* r3=p;
            int m=0;
            while(r3<e&&m<4&&isdg(*r3)){
              ++r3;
              ++m;
            }
            if(m==3){
              continue;
            }
          }
          p=q2;
          break;
        }
        prev=c;
        start=false;
      }
      while(!w.empty()&&w.back()=='.') w.pop_back();
      if(!w.empty()){
        int cs = ndig&&!nlet?3 : nup>=2&&nup==nlet?2 : cap?1:0;
        // look ahead for % or degree
        const u8* r=p;
        u32 d= r<e?dec(r,e):' ';
        if(d==' '&&r<e) d=dec(r,e);
        int sm=sym;
        if(alldig){
          if(d=='%')sm=PCT;
          else if(d==0xB0||d==0xBA)sm=DEG;
        }
        emit(w,(u32)(cs|(sep<<2)|(sm<<5)));
        first=false;
        sep=SP;
        sym=0;
        // digits immediately followed by letters -> next token is JOIN
        if(p<e){
          const u8*r2=p;
          u32 g=dec(r2,e);
          int kg=kind(g,f);
          if(kg&&kg!=6&&kg!=5) sep=JOIN;
        }
      }
    }
    (void)first;
  }
  // ---------------- Porter (1980) suffix stripping, written from the published rule list -----------------
  struct Porter {
    string b;
    int k,j;
    bool cons(int i){
      switch(b[i]){
        case 'a':case 'e':case 'i':case 'o':case 'u':return false;
        case 'y':return i==0?true:!cons(i-1);
        default:return true;
      }
    }
    int m(){
      int n=0,i=0;
      for(;;){
        if(i>j)return n;
        if(!cons(i))break;
        i++;
      }
      i++;
      for(;;){
        for(;;){
          if(i>j)return n;
          if(cons(i))break;
          i++;
        }
        i++;
        n++;
        for(;;){
          if(i>j)return n;
          if(!cons(i))break;
          i++;
        }
        i++;
      }
    }
    bool vowelinstem(){
      for(int i=0;i<=j;i++) if(!cons(i))return true;
      return false;
    }
    bool doublec(int i){
      if(i<1)return false;
      if(b[i]!=b[i-1])return false;
      return cons(i);
    }
    bool cvc(int i){
      if(i<2||!cons(i)||cons(i-1)||!cons(i-2))return false;
      char c=b[i];
      return !(c=='w'||c=='x'||c=='y');
    }
    bool ends(const char*s){
      int l=strlen(s);
      if(l>k+1)return false;
      if(b.compare(k-l+1,l,s))return false;
      j=k-l;
      return true;
    }
    void setto(const char*s){
      b.resize(j+1);
      b+=s;
      k=b.size()-1;
    }
    void r(const char*s){
      if(m()>0)setto(s);
    }
    void step1ab(){
      if(b[k]=='s'){
        if(ends("sses"))k-=2;
        else if(ends("ies"))setto("i");
        else if(b[k-1]!='s')k--;
      }
      b.resize(k+1);
      if(ends("eed")){
        if(m()>0)k--;
      }
      else if((ends("ed")||ends("ing"))&&vowelinstem()){
        k=j;
        b.resize(k+1);
        if(ends("at"))setto("ate");
        else if(ends("bl"))setto("ble");
        else if(ends("iz"))setto("ize");
        else if(doublec(k)){
          k--;
          char c=b[k];
          if(c=='l'||c=='s'||c=='z')k++;
        }
        else {
          j=k;
          if(m()==1&&cvc(k))setto("e");
        }
      }
      b.resize(k+1);
    }
    void step1c(){
      if(ends("y")&&vowelinstem()) b[k]='i';
    }
    void step2(){
      if(k<1) return;
      switch(b[k-1]){
        case 'a': if(ends("ational")){
          r("ate");
          break;
        }
        if(ends("tional")){
          r("tion");
          break;
        }
        break;
        case 'c': if(ends("enci")){
          r("ence");
          break;
        }
        if(ends("anci")){
          r("ance");
          break;
        }
        break;
        case 'e': if(ends("izer")){
          r("ize");
          break;
        }
        break;
        case 'l': if(ends("bli")){
          r("ble");
          break;
        }
        if(ends("alli")){
          r("al");
          break;
        }
        if(ends("entli")){
          r("ent");
          break;
        }
        if(ends("eli")){
          r("e");
          break;
        }
        if(ends("ousli")){
          r("ous");
          break;
        }
        break;
        case 'o': if(ends("ization")){
          r("ize");
          break;
        }
        if(ends("ation")){
          r("ate");
          break;
        }
        if(ends("ator")){
          r("ate");
          break;
        }
        break;
        case 's': if(ends("alism")){
          r("al");
          break;
        }
        if(ends("iveness")){
          r("ive");
          break;
        }
        if(ends("fulness")){
          r("ful");
          break;
        }
        if(ends("ousness")){
          r("ous");
          break;
        }
        break;
        case 't': if(ends("aliti")){
          r("al");
          break;
        }
        if(ends("iviti")){
          r("ive");
          break;
        }
        if(ends("biliti")){
          r("ble");
          break;
        }
        break;
        case 'g': if(ends("logi")){
          r("log");
          break;
        }
        break;
      }
    }
    void step3(){
      switch(b[k]){
        case 'e': if(ends("icate")){
          r("ic");
          break;
        }
        if(ends("ative")){
          r("");
          break;
        }
        if(ends("alize")){
          r("al");
          break;
        }
        break;
        case 'i': if(ends("iciti")){
          r("ic");
          break;
        }
        break;
        case 'l': if(ends("ical")){
          r("ic");
          break;
        }
        if(ends("ful")){
          r("");
          break;
        }
        break;
        case 's': if(ends("ness")){
          r("");
          break;
        }
        break;
      }
    }
    void step4(){
      if(k<1) return;
      bool ok=false;
      switch(b[k-1]){
        case 'a': ok=ends("al");
        break;
        case 'c': ok=ends("ance")||ends("ence");
        break;
        case 'e': ok=ends("er");
        break;
        case 'i': ok=ends("ic");
        break;
        case 'l': ok=ends("able")||ends("ible");
        break;
        case 'n': ok=ends("ant")||ends("ement")||ends("ment")||ends("ent");
        break;
        case 'o': if(ends("ion")&&j>=0&&(b[j]=='s'||b[j]=='t')){
          ok=true;
          break;
        }
        ok=ends("ou");
        break;
        case 's': ok=ends("ism");
        break;
        case 't': ok=ends("ate")||ends("iti");
        break;
        case 'u': ok=ends("ous");
        break;
        case 'v': ok=ends("ive");
        break;
        case 'z': ok=ends("ize");
        break;
      }
      if(ok&&m()>1){
        k=j;
        b.resize(k+1);
      }
    }
    void step5(){
      j=k;
      if(b[k]=='e'){
        int a=m();
        if(a>1||(a==1&&!cvc(k-1)))k--;
      }
      b.resize(k+1);
      j=k;
      if(b[k]=='l'&&doublec(k)&&m()>1)k--;
      b.resize(k+1);
    }
    string operator()(const string&w){
      if(w.size()<3)return w;
      for(char c:w) if(!(c>='a'&&c<='z'))return w;
      b=w;
      k=b.size()-1;
      j=0;
      step1ab();
      if(k>0){
        step1c();
        step2();
        b.resize(k+1);
        step3();
        b.resize(k+1);
        step4();
        step5();
      }
      b.resize(k+1);
      return b;
    }
  };
  // ---------------- string -> id map --------------------
  struct StrMap {
    vector<char> pool;
    vector<u64> off{
      0
    };
    vector<u32> tab;
    u32 mask=0;
    static u64 hash(const char*s,size_t n){
      u64 h=1469598103934665603ull;
      for(size_t i=0;i<n;i++){
        h^=(u8)s[i];
        h*=1099511628211ull;
      }
      h^=h>>32;
      h*=0x9E3779B97F4A7C15ull;
      return h^(h>>29);
    }
    u32 size()const{
      return off.size()-1;
    }
    const char* str(u32 i)const{
      return pool.data()+off[i];
    }
    size_t len(u32 i)const{
      return off[i+1]-off[i];
    }
    void rehash(size_t cap){
      size_t c=16;
      while(c<cap)c<<=1;
      tab.assign(c,0xFFFFFFFFu);
      mask=c-1;
      for(u32 i=0;i<size();i++){
        u32 h=hash(str(i),len(i))&mask;
        while(tab[h]!=0xFFFFFFFFu)h=(h+1)&mask;
        tab[h]=i;
      }
    }
    u32 find(const char*s,size_t n)const{
      if(tab.empty())return 0xFFFFFFFFu;
      u32 h=hash(s,n)&mask;
      while(tab[h]!=0xFFFFFFFFu){
        u32 i=tab[h];
        if(len(i)==n&&!memcmp(str(i),s,n))return i;
        h=(h+1)&mask;
      }
      return 0xFFFFFFFFu;
    }
    u32 add(const char*s,size_t n){
      if(tab.empty()||size()*2>=tab.size())rehash(std::max<size_t>(1024,tab.size()*2));
      u32 h=hash(s,n)&mask;
      while(tab[h]!=0xFFFFFFFFu){
        u32 i=tab[h];
        if(len(i)==n&&!memcmp(str(i),s,n))return i;
        h=(h+1)&mask;
      }
      u32 id=size();
      tab[h]=id;
      pool.insert(pool.end(),s,s+n);
      off.push_back(pool.size());
      return id;
    }
  };
  // f: the two feature columns "longest run of consecutive query words found in the text" and "that run as a share of the query"
  static inline bool verbatim(const float*f){
    return (f[0]>=5&&f[1]>=0.8f)||f[0]>=20;
  }
}
