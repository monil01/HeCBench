#include <vector>
#include <algorithm>
#include <cstdint>
#include <cmath>
#include <cstring>
static uint32_t math_state(uint32_t state){return uint32_t((UINT64_C(26757677)*state+1)%UINT64_C(2147483648));}
static float math_uniform(uint32_t &state){state=math_state(state);return float(double(state)/2147483648.);}
static int math_index(uint32_t &state){int i=int(math_uniform(state)*30.f);return std::min(i,29);}
static std::vector<int> math_decode(const int*encrypted,const std::vector<int>&key){
  int inverse[30],offset[30];
  for(int p=0;p<30;++p)inverse[key[p]]=p;
  int cursor=0;for(int rank=0;rank<30;++rank){offset[rank]=cursor;cursor+=13+(inverse[rank]<7);}
  std::vector<int> plaintext(397);
  for(int j=0;j<397;++j)plaintext[j]=encrypted[offset[key[j%30]]+j/30];
  return plaintext;
}
static float math_score(const std::vector<int>&plain,const float *scores){
  float total=0;for(size_t j=1;j<plain.size();++j)total=total+scores[plain[j-1]*26+plain[j]];return total;
}
static std::vector<int> math_climb(const int*encrypted,const float*scores,uint32_t seed,int steps){
  std::vector<int> key(30);for(int j=0;j<30;++j)key[j]=j;
  for(int j=0;j<30;++j){int right=math_index(seed);std::swap(key[j],key[right]);}
  std::vector<int> best;float bestscore=999999.f;
  for(int cycle=0;cycle<steps;++cycle){
    const auto previous=key;
    int branch=int(math_uniform(seed)*100.f);
    if(branch<50){
      int j=0;
      while(float(j)<1.f+math_uniform(seed)*4.f){int left=math_index(seed),right=math_index(seed);std::swap(key[left],key[right]);++j;}
    }else if(branch<70){
      int j=0;
      while(float(j)<1.f+math_uniform(seed)*2.f){
        int left=int(math_uniform(seed)*30.f),right=int(math_uniform(seed)*30.f);
        int length=int(1.f+math_uniform(seed)*(std::abs(left-right)-1));
        for(int i=0;i<length;++i)std::swap(key[(left+i)%30],key[(right+i)%30]);++j;
      }
    }else{
      int length=int(1.f+math_uniform(seed)*28.f),first=int(math_uniform(seed)*29.f);
      int target=int(float(first+1)+math_uniform(seed)*28.f)%30;
      int shift=(target-first+30)%30,n=(shift+length)%30;
      if(n){std::vector<int> window(n);for(int j=0;j<n;++j)window[j]=key[(first+j)%30];
        int k=shift%n;std::rotate(window.begin(),window.end()-k,window.end());
        for(int j=0;j<n;++j)key[(first+j)%30]=window[j];}
    }
    auto plain=math_decode(encrypted,key);float value=math_score(plain,scores);
    if(value<bestscore){bestscore=value;best=plain;}else key=previous;
  }
  return best;
}
