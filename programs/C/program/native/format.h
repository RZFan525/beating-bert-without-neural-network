// surface-format descriptors computed from raw text (no ids, no order): passages -> 64-bit mask, questions -> 32-bit mask
#pragma once
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>
#include <algorithm>
namespace fmt{
typedef uint8_t u8;typedef uint64_t u64;typedef uint32_t u32;
static inline bool lo(u8 c){return c>='a'&&c<='z';}static inline bool up(u8 c){return c>='A'&&c<='Z';}static inline bool dg(u8 c){return c>='0'&&c<='9';}static inline bool al(u8 c){return lo(c)||up(c)||c>=128;}
static bool has(const char*s,size_t n,const char*p){return memmem(s,n,p,strlen(p))!=nullptr;}
static u64 passage(const char*s_,size_t n){const u8*s=(const u8*)s_;u64 m=0;auto on=[&](int b){m|=1ull<<b;};if(!n){on(32);return m;}
    int glitch=0,caps=0,words=0,nosp=0,curly=0,str=0,ell=0,dsp=0,num2=0,num1=0,ndot=0,upn=0,na=0,moj=0,par=0,digs=0,spp=0,qs=0,cit=0;
    for(size_t i=0;i<n;++i){u8 c=s[i];bool st=i==0||s[i-1]==' ';if(st&&c!=' ')++words;if(up(c)){++upn;if(st&&i+3<n&&up(s[i+1])&&up(s[i+2]))++caps;}
        if(c=='.'&&i&&i+2<n){if((lo(s[i-1])||s[i-1]==')'||dg(s[i-1]))&&lo(s[i+1])&&lo(s[i+2]))++glitch;}
        if((c=='.'||c=='?'||c=='!'||c==':'||c==';')&&i&&i+1<n&&up(s[i+1])&&lo(s[i-1]))++nosp;
        if(c=='.'&&i+2<n&&s[i+1]=='.'&&s[i+2]=='.')++ell;if(c=='\'')++str;
        if(c==0xE2&&i+2<n&&s[i+1]==0x80){if(s[i+2]>=0x98&&s[i+2]<=0x9D)++curly;else if(s[i+2]==0xA6)on(4);else if(s[i+2]==0xA2)on(18);else if(s[i+2]==0x93||s[i+2]==0x94)on(45);}else if(c>=0xC2&&!(c==0xE2))++na;if(c==0xC3&&i+1<n&&(s[i+1]==0xA2||s[i+1]==0x83))++moj;if(c==0xC2&&i+1<n&&s[i+1]==0xA0)on(20);
        if(c==' '&&i+1<n&&s[i+1]==' '){if(i&&dg(s[i-1]))++num2;else ++dsp;}
        if(dg(c)){++digs;if((i==0||(i>1&&s[i-1]==' '&&(s[i-2]=='.'||s[i-2]==' ')))){if(i+2<n&&s[i+1]==' '&&up(s[i+2]))++num1;if(i+2<n&&(s[i+1]=='.'||s[i+1]==')')&&s[i+2]==' ')++ndot;}}
        if(c=='(')++par;if(c=='?')++qs;if(c=='['&&i+2<n&&(dg(s[i+1])||s[i+1]=='e'))++cit;if((c=='.'||c==',')&&i&&s[i-1]==' '&&(i+1==n||s[i+1]==' '))++spp;}
    if(glitch)on(0);if(glitch>=2)on(1);
    {static thread_local std::vector<u64> h;h.clear();u64 w[5]={0,0,0,0,0};u64 x=14695981039346656037ull;int k=0;for(size_t i=0;i<=n;++i){u8 c=i<n?s[i]:' ';if(up(c))c+=32;if(lo(c)||dg(c)||c>=128)x=(x^c)*1099511628211ull;else if(x!=14695981039346656037ull){for(int z=0;z<4;++z)w[z]=w[z+1];w[4]=x;x=14695981039346656037ull;if(++k>=5){u64 y=0;for(int z=0;z<5;++z)y=(y^w[z])*0x9E3779B97F4A7C15ull,y^=y>>29;h.push_back(y);}}}
        std::sort(h.begin(),h.end());int r=0;for(size_t i=1;i<h.size();++i)r+=h[i]==h[i-1];if(r)on(2);if(r>=5)on(46);}
    if(ell)on(3);if(num2)on(5);if(ndot)on(6);if(num1)on(7);if(curly)on(8);if(str)on(9);if(cit)on(10);if(!strncmp(s_,"Best Answer",std::min<size_t>(n,11))&&n>11)on(11);if(has(s_,n,"Report Abuse")||has(s_,n,"Confidence votes")||has(s_,n,"found this useful"))on(12);
    size_t a=0;while(a<n&&!al(s[a])&&!dg(s[a]))++a;if(a<n&&lo(s[a]))on(13);if(s[0]==' ')on(14);if(dsp)on(15);size_t e=n;while(e&&s[e-1]==' ')--e;if(e<n)on(52);u8 l=e?s[e-1]:' ';if(l!='.'&&l!='!'&&l!='?'&&l!='"'&&l!=')')on(16);if(!upn)on(17);
    if(has(s_,n,"&nbsp")||has(s_,n,"&amp")||has(s_,n,"&#")||has(s_,n,"&quot"))on(19);if(moj)on(21);if(na)on(22);if(qs)on(23);{size_t q=0;while(q<n&&s[q]!='?'&&s[q]!='.')++q;if(q<n&&s[q]=='?'&&q<140)on(24);}{size_t q=0;while(q<n&&q<45&&s[q]!=':')++q;if(q<n&&s[q]==':')on(25);}
    if(has(s_,n,"|"))on(26);if(has(s_,n,"http")||has(s_,n,"www.")||has(s_,n,".com"))on(27);if(nosp)on(28);if(caps>=2)on(29);if(e>=3&&((s[e-1]=='.'&&s[e-2]=='.')||(s[e-1]==0xA6&&s[e-2]==0x80)))on(30);if(l==':')on(31);
    on(words<25?32:words<35?33:words<45?34:words<55?35:words<70?36:words<90?37:words<120?38:39);if(par)on(40);if(digs>=8)on(41);if(has(s_,n,"$"))on(42);if(spp)on(43);if(has(s_,n," - "))on(44);if(has(s_,n,"Quick Answer")||has(s_,n,"Full Answer"))on(47);if(has(s_,n,"A: ")||has(s_,n,"Q: "))on(48);if(has(s_,n,"Read more")||has(s_,n,"Read More")||has(s_,n,"Continue Reading"))on(49);if(glitch&&!m)on(50);if(has(s_,n,"\""))on(51);if(nosp>=2)on(53);if(!str&&!curly)on(54);on(55);return m;}
// traces of the extraction program that cut the passage out of its page: 0 none, 1 no space after a sentence, 2 first letter of a sentence lost ("property.ut for"); web addresses do not count. Length in steps of 80 bytes.
static bool address(const char*s_,size_t n,size_t i){const u8*s=(const u8*)s_;size_t a=i,b=i;while(a&&s[a-1]!=' ')--a;while(b<n&&s[b]!=' ')++b;std::string w(s_+a,b-a);for(auto&c:w)if(up(c))c+=32;for(auto x:{"www","http","@","/","e.g","i.e"})if(w.find(x)!=std::string::npos)return true;
    size_t j=i-a+1,e=j;while(e<w.size()&&(lo(w[e])||dg(w[e])))++e;std::string x=w.substr(j,e-j);
    static const char*END[]={"com","org","net","edu","gov","co","uk","info","biz","us","ca","de","au","io","tv","me","mil","int","eu","in","html","htm","php","asp","aspx","pdf","jpg","jpeg","png","gif","exe","zip","txt","doc","docx","xls","xlsx","js","jsp","css","xml","cfm","mp3","mp4","ly","gl","be"};for(auto y:END)if(x==y)return true;return false;}
static const int NS=36;
static u8 style(const char*s_,size_t n){const u8*s=(const u8*)s_;int k=0;for(size_t i=1;i+2<n&&k<2;++i){u8 c=s[i];if(c!='.'&&c!='?'&&c!='!'&&c!=':'&&c!=';')continue;u8 a=s[i-1],b=s[i+1];bool end=c=='.'||c=='?'||c=='!';
        if(c=='.'&&(lo(a)||a==')'||dg(a))&&lo(b)&&lo(s[i+2])){if(!address(s_,n,i))k=2;}
        else if(up(b)&&((lo(a)&&!address(s_,n,i))||(end&&(dg(a)||a==')'||a=='"'||a>=128))))k=std::max(k,1);}
    return k*12+std::min<size_t>(11,n/80);}
static const int NP=56,NQ=30;
static u32 question(const char*s_,size_t n){const u8*s=(const u8*)s_;u32 m=1;auto on=[&](int b){m|=1u<<b;};int w=0;bool in=false;size_t e=n;while(e&&s[e-1]==' ')--e;size_t a=0;while(a<e&&s[a]==' ')++a;if(a||e<n)on(6);for(size_t i=a;i<e;++i){u8 c=s[i];if(c==' '){in=false;if(i+1<e&&s[i+1]==' ')on(4);}else{if(!in)++w;in=true;}if(up(c))on(2);if(c==',')on(8);if(c=='\'')on(9);if(dg(c))on(10);if(c>=128)on(11);if(c=='-')on(12);if(c=='"')on(13);if(c=='/')on(14);if(c=='(')on(15);if(c=='&'||c=='+'||c=='#'||c=='$'||c=='%')on(16);if(c==':'||c==';')on(27);if(c=='.'&&i+1<e)on(28);}
    if(a<e){if(up(s[a]))on(3);if(!al(s[a])&&!dg(s[a]))on(5);if(s[e-1]=='?')on(1);if(s[e-1]=='.')on(7);}on(w<=2?17:w==3?18:w==4?19:w<=6?20:w<=8?21:w<=11?22:23);
    std::string f;for(size_t i=a;i<e&&s[i]!=' ';++i)f+=(char)(up(s[i])?s[i]+32:s[i]);static const char*W[]={"what","how","who","when","where","why","which"};for(auto x:W)if(f==x)on(24);if(f=="what")on(25);if(f=="is"||f=="does"||f=="can"||f=="do"||f=="are"||f=="did"||f=="was")on(26);if((m&~((1u<<17)|(1u<<18)|(1u<<19)|(1u<<20)|(1u<<21)|(1u<<22)|(1u<<23)|(1u<<24)|(1u<<25)|(1u<<26)))==1)on(29);return m;}
}
