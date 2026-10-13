// Scalar Feistel permutation below is adapted from NVIDIA Thrust 1.17.2,
// thrust/system/detail/generic/shuffle.inl, Copyright NVIDIA Corporation,
// licensed under the Apache License, Version 2.0.
// https://www.apache.org/licenses/LICENSE-2.0
#pragma once
#include <algorithm>
#include <cassert>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <numeric>
#include <random>
#include <tuple>
#include <vector>
#include <stdexcept>
#include <cstdio>
#include <ctime>
#include <climits>
#include <cstdint>
using std::max;
using std::min;

// Logical work indices only: launch() executes ordinary nested CPU loops.
struct Index { int x = 0; };
inline Index workBlock, workItem, workWidth, workGroups;
template<class F> void launch(int groups, int width, F f) {
    auto b=workBlock, t=workItem, w=workWidth, g=workGroups;
    workWidth.x=width; workGroups.x=groups;
    for(int i=0;i<groups;++i) for(int j=0;j<width;++j) {
        workBlock.x=i; workItem.x=j; f();
    }
    workBlock=b; workItem=t; workWidth=w; workGroups=g;
}
template<class T> int hostAlloc(T **p, size_t n) {
    *p=static_cast<T*>(std::malloc(n));
    if(n && !*p) throw std::bad_alloc();
    return 0;
}
template<class T> int hostPinnedAlloc(T **p,size_t n,int) { return hostAlloc(p,n); }
inline int hostFree(void *p) { std::free(p); return 0; }
inline int hostCopy(void *d,const void *s,size_t n,int) { std::memcpy(d,s,n);return 0; }
inline int hostSet(void *d,int v,size_t n) { std::memset(d,v,n);return 0; }
template<class T,class U> T sequentialAdd(T *p,U v) { T old=*p;*p+=v;return old; }
template<class T,class U> T sequentialSub(T *p,U v) { T old=*p;*p-=v;return old; }
template<class T,class U,class V> T sequentialCAS(T *p,U a,V b) { T old=*p;if(old==T(a))*p=T(b);return old; }
inline int hostSynchronize() { return 0; }
inline int hostLastError() { return 0; }
inline int hostReset() { return 0; }
inline int hostLimitGet(size_t *p,int) { *p=0;return 0; }
inline int hostLimitSet(int,size_t) {return 0;}
inline const char *hostError(int) {return "host allocation failure";}
inline void checkStatus(int status) {if(status) throw std::runtime_error(hostError(status));}

namespace serial {
constexpr int device=0,seq=0;
using std::tuple;using std::get;using std::make_tuple;using std::greater;
using default_random_engine=std::minstd_rand;
using std::uniform_int_distribution;
template<class T> struct maximum { T operator()(T a,T b) const {return std::max(a,b);} };
template<class... P> struct Zip {
    std::tuple<P...> p;
    using value_type=std::tuple<typename std::iterator_traits<P>::value_type...>;
    template<size_t... I> auto deref(std::index_sequence<I...>) const {return std::tie(*std::get<I>(p)...);}
    auto operator*() const {return deref(std::index_sequence_for<P...>{});}
    Zip operator+(ptrdiff_t n) const {return std::apply([&](auto... q){return Zip{{(q+n)...}};},p);}
    Zip& operator++() {*this=*this+1;return *this;}
    ptrdiff_t operator-(const Zip& q) const {return std::get<0>(p)-std::get<0>(q.p);}
    bool operator!=(const Zip& q) const {return std::get<0>(p)!=std::get<0>(q.p);}
};
template<class... P> Zip<P...> make_zip_iterator(std::tuple<P...> p) {return {p};}
template<class I> struct Val {using type=typename std::iterator_traits<I>::value_type;};
template<class... P> struct Val<Zip<P...>> {using type=typename Zip<P...>::value_type;};
template<class I,class C> void sort(int,I a,I b,C cmp) {
    std::vector<typename Val<I>::type> v;
    for(auto i=a;i!=b;++i)v.push_back(*i);
    std::sort(v.begin(),v.end(),cmp);
    for(auto &x:v){*a=x;++a;}
}
template<class I> void sort(int p,I a,I b) {sort(p,a,b,std::less<typename Val<I>::type>());}
template<class I,class R> void shuffle(int,I a,I b,R& rng) {
    std::vector<typename Val<I>::type> v;
    for(auto i=a;i!=b;++i)v.push_back(*i);
    // Scalar form of Thrust 1.17.2 generic Feistel shuffle. The original
    // consumes exactly 24 minstd_rand outputs, including for empty ranges.
    uint64_t bits=4;
    if(v.size()>16) {bits=0;for(uint64_t m=v.size()-1;m;m>>=1)++bits;}
    uint64_t left=bits/2,right=bits-left;
    uint32_t lm=(uint64_t(1)<<left)-1,rm=(uint64_t(1)<<right)-1;
    uint32_t key[24];for(auto &k:key)k=rng();
    for(uint64_t i=0;i<(uint64_t(1)<<bits);++i) {
        uint32_t l=i>>right,r=i&rm;
        for(auto k:key) {
            uint64_t product=UINT64_C(0xD2B74407B1CE6E93)*l;
            uint32_t hi=product>>32,lo=product;
            lo=(lo<<(right-left))|(r>>left);
            l=(hi^k^r)&lm;r=lo&rm;
        }
        uint64_t index=(uint64_t(l)<<right)|r;
        if(index<v.size()){*a=v[index];++a;}
    }
}
template<class K,class V> void sort_by_key(int,K a,K b,V v) {
    using KT=typename Val<K>::type;using VT=typename Val<V>::type;
    std::vector<std::pair<KT,VT>> x;
    for(auto i=a;i!=b;++i,++v)x.emplace_back(*i,*v);
    std::stable_sort(x.begin(),x.end(),[](const auto &l,const auto &r){return l.first<r.first;});
    v=v-static_cast<ptrdiff_t>(x.size());
    for(auto &e:x){*a++=e.first;*v++=e.second;}
}
template<class I,class O> O inclusive_scan(int,I a,I b,O o) {
    typename Val<I>::type sum=0;for(;a!=b;++a,++o){sum+=*a;*o=sum;}return o;
}
template<class I,class T=int> void sequence(int,I a,I b,T start=0,T step=1) {for(;a!=b;++a,start+=step)*a=start;}
template<class I,class O,class P> O copy_if(int,I a,I b,O o,P pred) {for(;a!=b;++a)if(pred(*a))*o++=*a;return o;}
template<class I,class S,class O,class P> O copy_if(int,I a,I b,S s,O o,P pred) {for(;a!=b;++a,++s)if(pred(*s))*o++=*a;return o;}
template<class I,class S,class P> I remove_if(int,I a,I b,S s,P pred) {auto o=a;for(;a!=b;++a,++s)if(!pred(*s))*o++=*a;return o;}
template<class I,class P> I remove_if(int,I a,I b,P pred) {return std::remove_if(a,b,pred);}
template<class I,class T> I remove(int,I a,I b,T t) {return std::remove(a,b,t);}
template<class I> I unique(int,I a,I b) {return std::unique(a,b);}
template<class I,class S,class P,class T> void replace_if(int,I a,I b,S s,P p,T t) {for(;a!=b;++a,++s)if(p(*s))*a=t;}
template<class I,class O,class F> O transform(int,I a,I b,O o,F f) {return std::transform(a,b,o,f);}
template<class I,class T,class F=std::plus<T>> T reduce(int,I a,I b,T t,F f={}) {for(;a!=b;++a)t=f(t,*a);return t;}
template<class I> auto reduce(int p,I a,I b) {return reduce(p,a,b,typename Val<I>::type(0));}
template<class I,class F,class T,class B> T transform_reduce(int,I a,I b,F f,T t,B op) {for(;a!=b;++a)t=op(t,f(*a));return t;}
template<class I> I max_element(int,I a,I b) {return std::max_element(a,b);}
template<class I,class T> auto count(int,I a,I b,T t) {return std::count(a,b,t);}
}
