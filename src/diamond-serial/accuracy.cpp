// Independent validation: original tantan HMM and full-width affine-gap DP.
#include "app/basic/masking.h"
#include "app/dp/dp.h"
#include "app/util/simd.h"
#include <cstdlib>
#include <iostream>
#include <random>
#include <vector>

static int affine_score(const std::vector<char>& q, const std::vector<char>& s)
{
    // Full integer DP, no packed scores, saturation, batching, or search helpers.
    const int open = score_matrix.gap_open()+score_matrix.gap_extend();
    const int extend = score_matrix.gap_extend();
    std::vector<int> prev(s.size()+1), curr(s.size()+1), vertical(s.size()+1);
    int best=0;
    for (size_t i=1;i<=q.size();++i) {
        int horizontal=0;
        curr[0]=0;
        for(size_t j=1;j<=s.size();++j) {
            vertical[j]=std::max(prev[j]-open,vertical[j]-extend);
            horizontal=std::max(curr[j-1]-open,horizontal-extend);
            curr[j]=std::max(0,std::max(prev[j-1]+score_matrix(q[i-1],s[j-1]),
                                      std::max(vertical[j],horizontal)));
            best=std::max(best,curr[j]);
        }
        prev.swap(curr);
    }
    return best;
}

int main()
{
    score_matrix=Score_matrix("BLOSUM62",11,1,0,0);
    Masking masking(score_matrix);
    std::mt19937 rng(20261014);
    Sequence_set seqs;
    const size_t lengths[]={0,1,15,16,31,32,33,49,50,51,99,100,257,1024};
    for(size_t n:lengths) for(unsigned pattern=0;pattern<8;++pattern) {
        std::vector<char> q(n);
        for(size_t i=0;i<n;++i) {
            q[i]=pattern==0?0:pattern==1?char(i%3):pattern==2?char(i%20):char(rng()%25);
        }
        seqs.push_back(q);
    }
    seqs.finish_reserve();
    unsigned char* actual=masking.call_opt(seqs);
    size_t offset=0, masked=0;
    for(size_t i=0;i<seqs.get_length();++i) {
        const size_t n=seqs.length(i);
        std::vector<char> expected(seqs.ptr(i),seqs.ptr(i)+n);
        if(n) masking(expected.data(),n); // original tantan, separate HMM implementation
        for(size_t j=0;j<n;++j) {
            if(actual[offset+j]!=static_cast<unsigned char>(expected[j])) {
                free(actual); std::cerr<<"FAIL masking sequence="<<i<<" letter="<<j<<'\n'; return 1;
            }
            masked+=actual[offset+j]==value_traits.mask_char && expected[j]!=seqs.ptr(i)[j];
        }
        offset+=n;
    }
    free(actual);
    if(masked==0) { std::cerr<<"FAIL no masking exercised\n"; return 1; }
    std::cout<<"PASS independent tantan masking: "<<seqs.get_length()<<" sequences, "
             <<offset<<" letters, "<<masked<<" newly masked\n";

    // Exhaust the unsigned byte domain, including overflow and underflow.
    for(unsigned a=0;a<256;++a) for(unsigned b=0;b<256;++b) {
        Scalar_bytes x=bytes_set1_epi8(a),y=bytes_set1_epi8(b);
        const unsigned sum=std::min(255u,a+b),diff=a>b?a-b:0;
        if(bytes_adds_epu8(x,y).lane[0]!=sum || bytes_subs_epu8(x,y).lane[0]!=diff ||
           bytes_movemask_epi8(bytes_cmpeq_epi8(x,y))!=(a==b?65535u:0u)) {
            std::cerr<<"FAIL scalar byte operations\n"; return 1;
        }
    }
    std::cout<<"PASS exhaustive scalar byte arithmetic: 65536 operand pairs\n";
    size_t pairs=0;
    // Nonmultiples of sixteen exercise inactive and recycled score channels.
    for(unsigned trial=0;trial<30;++trial) {
        std::vector<char> q(1+rng()%30);
        for(char& c:q) c=char(rng()%20);
        std::vector<std::vector<char>> storage(37);
        std::vector<sequence> subjects;
        for(unsigned k=0;k<storage.size();++k) {
            storage[k].resize(1+rng()%40);
            for(char& c:storage[k]) c=char(rng()%20);
            if(k==0) storage[k]=q;
            if(k==1) { storage[k]=q; storage[k].insert(storage[k].begin()+q.size()/2,3,char(0)); }
            subjects.push_back(sequence(storage[k]));
        }
        std::vector<int> scores(storage.size());
        swipe(sequence(q),subjects.begin(),subjects.end(),scores.begin());
        for(unsigned k=0;k<storage.size();++k) {
            const int expected=affine_score(q,storage[k]);
            if(scores[k]!=expected) {
                std::cerr<<"FAIL affine DP trial="<<trial<<" target="<<k<<" actual="<<scores[k]
                         <<" expected="<<expected<<'\n'; return 1;
            }
            ++pairs;
        }
    }
    std::cout<<"PASS independent affine-gap alignment: "<<pairs<<" sequence pairs\n";
    return 0;
}
