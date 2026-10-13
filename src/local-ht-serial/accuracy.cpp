// Independent mathematical oracle: declarative score and ordered vote tuples.
// Assembly is checked against hand-derived answers, not a second graph walk.
#define main benchmark_main
#include "main.cpp"
#undef main
#include <tuple>

static unsigned score(unsigned n, unsigned h, int d) {
    if (!n) return 0;
    if (n == 1) return 1;
    double v = std::max(2.0, d/5.0), e = std::max(2.0, d*3.0/10.0);
    if (n < v) return 2;
    if (n < e) return h < v ? 3 : 4;
    if (h < v) return 5;
    return h > v && h < e ? 6 : 7;
}
static char oracle(const Votes& v, int d) {
    std::vector<std::tuple<unsigned,unsigned,unsigned,char>> ranks;
    for (int i=0; i<4; ++i)
        ranks.emplace_back(score(v.low[i],v.high[i],d),v.high[i],v.low[i],"ACGT"[i]);
    std::sort(ranks.rbegin(),ranks.rend());
    unsigned a=std::get<0>(ranks[0]), b=std::get<0>(ranks[1]);
    bool unique = (a>=1 && a<=3 && b==0) || (a>=4 && a<=5 && b<3)
                  || (a==6 && b<4) || (a==7 && b<7);
    if (unique) return std::get<3>(ranks[0]);
    if (a!=7 || b!=7) return 'X';
    auto n=std::get<2>(ranks[0]), m=std::get<2>(ranks[1]);
    if (std::get<0>(ranks[2])==7 || n==m) return 'F';
    return std::get<3>(ranks[n>m ? 0 : 1]);
}
int main() {
    size_t tests=0;
    for (int d : {0,1,6,10,20,100}) {
        for (unsigned a=0;a<9;++a) for(unsigned ah=0;ah<=a;++ah)
        for (unsigned b=0;b<9;++b) for(unsigned bh=0;bh<=b;++bh) {
            Votes v;
            v.low={a,b,0,0}; v.high={ah,bh,0,0};
            const char expected=oracle(v,d);
            set_extension(v,d);
            if(v.ext!=expected) { std::cerr<<"vote mismatch\n"; return 1; }
            ++tests;
        }
        for(unsigned a=0;a<5;++a) for(unsigned b=0;b<5;++b)
        for(unsigned c=0;c<5;++c) for(unsigned t=0;t<5;++t) {
            Votes v;
            v.low={a,b,c,t}; v.high=v.low;
            const char expected=oracle(v,d);
            set_extension(v,d);
            if(v.ext!=expected) return 1;
            ++tests;
        }
    }
    const std::string seed="ACGTCAGTACGATCGTACGTA";
    auto check=[&](const std::string& s,const std::vector<Read>& r,int k,const std::string& answer) {
        auto actual=extend(s,pack(r),10.9,k);
        if(actual!=answer) {
            std::cerr << "seed=" << s << " k=" << k << " expected=" << answer << " actual=" << actual << '\n';
            return false;
        }
        ++tests;
        return true;
    };
    bool passed = check(seed,{},21,"");
    passed &= check(seed,{{seed+"G","IIIIIIIIIIIIIIIIIIIIII"}},21,"G");
    passed &= check(seed,{{seed+"G",std::string(22,'!')}},21,"");
    passed &= check(seed,{{seed+"N",std::string(22,'I')}},21,"");
    passed &= check(seed,{{seed+"G",std::string(22,'I')},{seed+"T",std::string(22,'I')}},21,"");
    passed &= check(std::string(21,'A'),{{std::string(22,'A'),std::string(22,'I')}},21,"A");
    // Start at 29 with no matching 29-mer; downshift to 21 and extend once.
    passed &= check("TTTTTTTT"+seed,{{seed+"G",std::string(22,'I')}},29,"G");
    // Fork at 21, resolving at 29 using higher-order context.
    const std::string longseed="TTTTTTTT"+seed;
    std::vector<Read> fork;
    // Depth truncates to 10: strongest rating requires >=3 votes.
    for(int i=0;i<3;++i)
        fork.push_back({longseed+"G",std::string(30,'I')});
    for(int i=0;i<3;++i)
        fork.push_back({seed+"T",std::string(22,'I')});
    passed &= check(longseed,fork,21,"G");
    // A linear path with unique contexts has a hand-derived 613-base cap.
    std::string linear;
    uint32_t state=123456789;
    for(int i=0;i<700;++i) {
        state=1664525u*state+1013904223u;
        linear += "ACGT"[state>>30];
    }
    passed &= check(linear.substr(0,21),{{linear,std::string(700,'I')}},21,linear.substr(21,613));
    if(revcomp("ACGTNURYKMSWBDHV")!=std::string(12,'N')+"ACGT") return 1;
    if (!passed) return 1;
    std::cout<<"PASS "<<tests<<" independent vote/assembly cases\n";
}
