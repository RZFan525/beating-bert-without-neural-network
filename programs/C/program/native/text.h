// Text analysis shared by corpus and queries: folding, tokenisation, sentence starts, stemming.
// Pure hand-written rules, no learned or pretrained component.
#pragma once
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>
#include <string_view>

enum : uint8_t { F_SENT=1, F_CAP=2, F_ALLCAP=4, F_PAREN=8, F_COLON=16, F_COMMA=32, F_JOIN=64, F_SYM=128 };
struct Token { std::string s; uint8_t f; };

inline const char* fold_cp(uint32_t c) {           // Latin-1 / Extended-A / Greek -> ASCII, "" = drop, nullptr = not folded
    static const char* lat1[64]={"A","A","A","A","A","A","AE","C","E","E","E","E","I","I","I","I","D","N","O","O","O","O","O",nullptr,"O","U","U","U","U","Y","TH","ss",
        "a","a","a","a","a","a","ae","c","e","e","e","e","i","i","i","i","d","n","o","o","o","o","o",nullptr,"o","u","u","u","u","y","th","y"};
    static const char* extA="AaAaAaCcCcCcCcDdDdEeEeEeEeEeGgGgGgGgHhHhIiIiIiIiIiIiJjKkkLlLlLlLlLlNnNnNnnNnOoOoOoOoRrRrRrSsSsSsSsTtTtTtUuUuUuUuUuUuWwYyYZzZzZzs";
    static const char* greek[25]={"alpha","beta","gamma","delta","epsilon","zeta","eta","theta","iota","kappa","lambda","mu","nu","xi","omicron","pi","rho","sigma","sigma","tau","upsilon","phi","chi","psi","omega"};
    static thread_local char one[2]={0,0};
    if(c>=0xC0 && c<=0xFF) return lat1[c-0xC0];
    if(c>=0x100 && c<=0x17F) { size_t i=c-0x100; if(i<strlen(extA)) { one[0]=extA[i]; return one; } return nullptr; }
    if(c>=0x3B1 && c<=0x3C9) return greek[c-0x3B1];
    if(c>=0x391 && c<=0x3A9 && c!=0x3A2) return greek[c-0x391];
    if(c==0xB5) return "mu";
    if(c==0xB2) return "2"; if(c==0xB3) return "3"; if(c==0xB9) return "1";
    if(c==0xAD || (c>=0x200B && c<=0x200F) || c==0xFEFF || (c>=0x300 && c<=0x36F) || c==0xAE || c==0x2122) return "";
    return nullptr;
}
// Normalised character stream: ASCII plus markers. 1 = degree sign, 2 = other letter byte (kept), apostrophes unified.
inline void normalise(const char* p, size_t n, std::string& o) {
    o.clear(); o.reserve(n+8);
    const unsigned char* s=(const unsigned char*)p; size_t i=0;
    while(i<n) {
        unsigned char u=s[i];
        if(u<0x80) { o+=(u<32)?' ':char(u=='`'?'\'':u); ++i; continue; }
        uint32_t c=0; int l=1;
        if((u>>5)==6 && i+1<n) { c=(u&31)<<6|(s[i+1]&63); l=2; }
        else if((u>>4)==14 && i+2<n) { c=(u&15)<<12|(s[i+1]&63)<<6|(s[i+2]&63); l=3; }
        else if((u>>3)==30 && i+3<n) { c=(u&7)<<18|(s[i+1]&63)<<12|(s[i+2]&63)<<6|(s[i+3]&63); l=4; }
        else { ++i; o+=' '; continue; }
        const char* f=fold_cp(c);
        if(f) o+=f;
        else if(c==0x2018||c==0x2019||c==0x2BC||c==0xB4) o+='\'';
        else if(c==0x201C||c==0x201D) o+='"';
        else if(c>=0x2010&&c<=0x2015) o+='-';
        else if(c==0xB0||c==0xBA) o+='\x01';
        else if(c==0x20AC||c==0xA3) o+='$';
        else if((c>=0x370&&c<0x2000)||(c>=0x2C00&&c<0xD800)||(c>=0xF900&&c<0xFB00)||(c>=0x180&&c<0x300)||(c>=0x1E00&&c<0x2000)) o.append(p+i,l);
        else o+=' ';
        i+=l;
    }
}
inline bool isal(unsigned char c){return (c>='a'&&c<='z')||(c>='A'&&c<='Z')||c>=0x80;}
inline bool isdg(unsigned char c){return c>='0'&&c<='9';}
inline bool isup(unsigned char c){return c>='A'&&c<='Z';}
inline bool isan(unsigned char c){return isal(c)||isdg(c);}

template<class Emit> void tokenise(const std::string& o, Emit emit) {   // emit(string, flags)
    size_t n=o.size(), i=0; bool sent=true, paren=false, join=false; std::string w;
    auto at=[&](size_t k)->unsigned char{return k<n?(unsigned char)o[k]:0;};
    static const char* abbr[]={"dr","mr","mrs","ms","st","vs","etc","no","inc","jr","sr","approx","fig","prof","gen","col","capt","lt","mt","ft","dept","est","co","corp","ave","al",nullptr};
    while(i<n) {
        unsigned char c=o[i];
        if(isan(c)) {
            size_t b=i; w.clear(); bool cap=isup(c), all=true; int letters=0; bool dotted=false;
            while(i<n) {
                unsigned char u=o[i];
                if(isal(u)) { if(w.size()<48) w+=(u<0x80)?char(u|32):char(u); if(!isup(u)) all=false; ++letters; ++i; }
                else if(isdg(u)) { if(w.size()<48) w+=char(u); ++i; }
                else if(u=='\'' && i>b && isal(o[i-1]) && isal(at(i+1))) ++i;                                  // don't -> dont
                else if(u=='.' && isdg(o[i-1]) && isdg(at(i+1)) && !letters) { w+='.'; ++i; }                    // 6.85
                else if(u==',' && !letters && isdg(o[i-1]) && isdg(at(i+1))&&isdg(at(i+2))&&isdg(at(i+3))&&!isdg(at(i+4))) ++i; // 1,000
                else if(u=='.' && isal(o[i-1]) && (i-1==b||o[i-2]=='.') && isal(at(i+1)) && !isan(at(i+2))) { ++i; dotted=true; } // u.s.
                else break;
            }
            if(w.size()>=48) { size_t z=w.size(); while(z>0&&((unsigned char)w[z-1]&0xC0)==0x80) --z;            // never cut inside a UTF-8 character
                if(z>0&&(unsigned char)w[z-1]>=0xC0) { unsigned char h=w[z-1]; size_t need=h>=0xF0?4:h>=0xE0?3:2; if(w.size()-(z-1)<need) w.resize(z-1); } }
            bool endsdot=dotted && at(i)=='.'; if(endsdot) ++i;
            uint8_t f=(sent?F_SENT:0)|(cap?F_CAP:0)|((all&&letters>1)?F_ALLCAP:0)|(paren?F_PAREN:0)|(join?F_JOIN:0);
            size_t k=i; if(at(k)==')'||at(k)=='"') ++k;
            if(at(k)==':') f|=F_COLON; else if(at(k)==',') f|=F_COMMA;
            size_t d=0; while(d<w.size() && isdg(w[d])) ++d;                                                    // 10mg -> 10 mg, keep ordinals
            bool split=false;
            if(d>0 && d<w.size() && w.size()-d<=6) {
                split=true; for(size_t z=d;z<w.size();++z) if(!(w[z]>='a'&&w[z]<='z')) split=false;
                auto r=std::string_view(w).substr(d);
                if(r=="st"||r=="nd"||r=="rd"||r=="th"||r=="s") split=false;
            }
            if(split) { emit(w.substr(0,d),uint8_t(f&~(F_COLON|F_COMMA|F_ALLCAP))); emit(w.substr(d),uint8_t((f&(F_COLON|F_COMMA))|F_JOIN)); }
            else emit(w,f);
            sent=paren=false; join=false;
            // sentence end?
            unsigned char e=at(i);
            if(e=='.'||e=='!'||e=='?') {
                bool ab=false; if(e=='.') { if(w.size()==1&&!isdg(w[0])) ab=true; for(int z=0;abbr[z];++z) if(w==abbr[z]) ab=true; }
                size_t q=i+1; while(at(q)=='.'||at(q)=='"'||at(q)=='\''||at(q)==')') ++q;
                bool sp=false; while(at(q)==' ') { ++q; sp=true; }
                if(q>=n) {} else if(!ab && ((sp && (isup(at(q))||isdg(at(q))||!isan(at(q)))) || (!sp && isup(at(q)) && at(q+1)!='.'))) sent=true;
            } else if((e=='-'||e=='/') && isan(at(i+1))) join=true;
            continue;
        }
        if(c=='$'||c=='%'||c=='\x01') { emit(std::string(c=='$'?"$":c=='%'?"%":"\xC2\xB0"),uint8_t(F_SYM|(sent?F_SENT:0)|(paren?F_PAREN:0))); sent=paren=join=false; }
        else if(c=='('||c=='[') { paren=true; if((c=='(') && i>0 && isan(o[i-1])) join=true; }
        else if(c==' ') { if(!(i>0&&(o[i-1]=='('||o[i-1]=='['))) {} join=false; }
        else if(c=='!'||c=='?') sent=true;
        else if(c==')'||c==']') paren=false;
        ++i;
    }
}

// ---- Porter2 (Snowball English), written from the published rule list ----
struct Stem {
    static bool v(char c){return c=='a'||c=='e'||c=='i'||c=='o'||c=='u'||c=='y';}
    static bool ends(const std::string&w,const char*s){size_t l=strlen(s);return w.size()>=l&&!memcmp(w.data()+w.size()-l,s,l);}
    static bool shortsyl(const std::string&w,size_t e){ // does w[0..e) end in a short syllable
        if(e==2) return v(w[0])&&!v(w[1]);
        if(e>=3){char a=w[e-3],b=w[e-2],c=w[e-1];return !v(a)&&v(b)&&!v(c)&&c!='w'&&c!='x'&&c!='Y';}
        return false;
    }
    static std::string run(std::string w,int level=2) {   // level 1: inflection only, level 2: full
        if(level==0||w.size()<=2) return w;
        for(char c:w) if(!(c>='a'&&c<='z')) return w;
        static const char* ex[][2]={{"skis","ski"},{"skies","sky"},{"dying","die"},{"lying","lie"},{"tying","tie"},{"idly","idl"},{"gently","gentl"},{"ugly","ugli"},{"early","earli"},{"only","onli"},{"singly","singl"},
            {"sky","sky"},{"news","news"},{"howe","howe"},{"atlas","atlas"},{"cosmos","cosmos"},{"bias","bias"},{"andes","andes"},{"texas","texas"},{"kansas","kansas"},{"aids","aids"},{"diabetes","diabetes"}};
        for(auto&e:ex) if(w==e[0]) return e[1];
        if(w[0]=='y') w[0]='Y';
        for(size_t i=1;i<w.size();++i) if(w[i]=='y'&&v(w[i-1])) w[i]='Y';
        size_t n=w.size(), r1=n, r2=n;
        auto region=[&](size_t s){for(size_t i=s+1;i<w.size();++i) if(!v(w[i])&&v(w[i-1])) return i+1; return w.size();};
        if(!w.compare(0,5,"gener")||!w.compare(0,5,"arsen")) r1=5; else if(!w.compare(0,6,"commun")) r1=6; else r1=region(0);
        r2=r1<w.size()?region(r1):w.size();
        auto cut=[&](size_t k){w.resize(w.size()-k);};
        auto hasv=[&](size_t e){for(size_t i=0;i<e;++i) if(v(w[i])) return true; return false;};
        // 1a
        if(ends(w,"sses")) cut(2);
        else if(ends(w,"ied")||ends(w,"ies")) cut(w.size()>4?2:1);
        else if(ends(w,"us")||ends(w,"ss")) {}
        else if(ends(w,"s")) { if(w.size()>=3&&hasv(w.size()-2)) cut(1); }
        static const char* inv[]={"inning","outing","canning","herring","earring","proceed","exceed","succeed"};
        for(auto e:inv) if(w==e) return w;
        // 1b
        if(ends(w,"eedly")) { if(w.size()-5>=r1) cut(3); }
        else if(ends(w,"eed")) { if(w.size()-3>=r1) cut(1); }
        else {
            size_t k=ends(w,"ingly")?5:ends(w,"edly")?4:ends(w,"ing")?3:ends(w,"ed")?2:0;
            if(k&&hasv(w.size()-k)) {
                cut(k); size_t m=w.size();
                if(ends(w,"at")||ends(w,"bl")||ends(w,"iz")) w+='e';
                else if(m>=2&&w[m-1]==w[m-2]&&strchr("bdfgmnprt",w[m-1])) cut(1);
                else if(r1>=m&&shortsyl(w,m)) w+='e';
            }
        }
        // 1c
        if(w.size()>2&&(w.back()=='y'||w.back()=='Y')&&!v(w[w.size()-2])) w.back()='i';
        auto done=[&]{for(char&c:w) if(c=='Y') c='y'; return w;};
        if(level==1) return done();
        auto sub=[&](const char*s,const char*r,size_t reg){ if(!ends(w,s)) return 0; size_t l=strlen(s); if(w.size()-l>=reg){cut(l);w+=r;} return 1; };
        // 2
        do {
            static const char* t2[][2]={{"ational","ate"},{"tional","tion"},{"enci","ence"},{"anci","ance"},{"abli","able"},{"entli","ent"},{"ization","ize"},{"izer","ize"},{"ation","ate"},{"ator","ate"},{"alism","al"},{"aliti","al"},{"alli","al"},{"fulness","ful"},{"ousli","ous"},{"ousness","ous"},{"iveness","ive"},{"iviti","ive"},{"biliti","ble"},{"bli","ble"},{"fulli","ful"},{"lessli","less"}};
            bool hit=false; for(auto&e:t2) if(sub(e[0],e[1],r1)) {hit=true;break;}
            if(hit) break;
            if(ends(w,"ogi")) { if(w.size()-3>=r1&&w.size()>3&&w[w.size()-4]=='l') cut(1); }
            else if(ends(w,"li")) { if(w.size()-2>=r1&&w.size()>2&&strchr("cdeghkmnrt",w[w.size()-3])) cut(2); }
        } while(0);
        // 3
        do {
            static const char* t3[][2]={{"ational","ate"},{"tional","tion"},{"alize","al"},{"icate","ic"},{"iciti","ic"},{"ical","ic"},{"ful",""},{"ness",""}};
            bool hit=false; for(auto&e:t3) if(sub(e[0],e[1],r1)) {hit=true;break;}
            if(!hit&&ends(w,"ative")&&w.size()-5>=r2) cut(5);
        } while(0);
        // 4
        do {
            static const char* t4[]={"ement","ance","ence","able","ible","ment","ant","ent","ism","ate","iti","ous","ive","ize","al","er","ic"};
            bool hit=false; for(auto e:t4) if(sub(e,"",r2)) {hit=true;break;}
            if(!hit&&ends(w,"ion")&&w.size()-3>=r2&&w.size()>3&&(w[w.size()-4]=='s'||w[w.size()-4]=='t')) cut(3);
        } while(0);
        // 5
        if(w.back()=='e') { size_t m=w.size()-1; if(m>=r2||(m>=r1&&!shortsyl(w,m))) cut(1); }
        else if(w.back()=='l'&&w.size()-1>=r2&&w.size()>1&&w[w.size()-2]=='l') cut(1);
        return done();
    }
};
