#define main columnar_native_main
#include "main.cpp"
#undef main
#include "math_model.h"
static size_t checks=0;
static void must(bool ok,const char*name){++checks;if(!ok){fprintf(stderr,"FAIL %s\n",name);exit(1);}}
static bool key_search(const std::vector<int>&plain,const std::vector<int>&cipher,int offset,unsigned used,int rank,std::vector<int>&key){
  if(rank==30)return offset==397;
  for(int col=0;col<30;++col)if(!(used&(1u<<col))){
    int length=13+(col<7);bool same=true;
    for(int row=0;row<length;++row)if(plain[col+row*30]!=cipher[offset+row]){same=false;break;}
    if(same){key[col]=rank;if(key_search(plain,cipher,offset+length,used|(1u<<col),rank+1,key))return true;}
  }
  return false;
}
int main(int argc,char**argv){
  if(argc!=2)return 1;
  static_assert(THREADS==1024&&KEY_LENGTH==30&&CLIMBINGS==150000&&ENCRYPTEDLEN==397,"original shape");
  float table[676];must(!extractBigrams(table,argv[1]),"all original676FP32scores");
  std::vector<int> cipher(397),plain(397),key(30),out(397);
  for(int j=0;j<397;++j){cipher[j]=ENCRYPTED_T[j]-'a';plain[j]=DECRYPTED_T[j]-'a';}
  must(key_search(plain,cipher,0,0,0,key),"independent knownplaintext cipher-column decomposition");
  decrypt(cipher.data(),key.data(),out.data());must(out==plain,"known plaintext all397letters");must(math_decode(cipher.data(),key)==plain,"different inverse-prefix decoder all397letters");
  uint32_t p=0,m=0;
  for(int i=0;i<100000;++i){float a=LCG_random_float(&p),b=math_uniform(m);must(a==b&&p==m,"RNG uint64 modular/double-tofloat independent");}
  uint64_t inv=1,base=26757677,exponent=(UINT64_C(1)<<30)-1,mask=(UINT64_C(1)<<31)-1;
  while(exponent){if(exponent&1)inv=inv*base&mask;base=base*base&mask;exponent>>=1;}
  unsigned edge=unsigned(inv*((UINT64_C(1)<<31)-2)&mask),copy=edge;
  must(LCG_random_float(&copy)==1.f,"source raw RNG upper endpoint genuinely retained");must(random_key_index(&edge)==29&&edge==copy,"only undefined directkeyindex bounded");
  unsigned states[1024];for(int i=0;i<1024;++i){states[i]=i;for(int j=0;j<i;++j)LCG_random_init(states+i);}
  std::vector<int> all(size_t(397)*1024,-7);
  for(int i=0;i<1024;++i){uint32_t initial=i;for(int j=0;j<i;++j)initial=math_state(initial);must(states[i]==initial,"every original worker seed-init state");
    must(decodeKernel(table,cipher.data(),states,all.data(),table,i,4),"every logicalidx exercised");auto gold=math_climb(cipher.data(),table,initial,4);
    must(std::equal(gold.begin(),gold.end(),all.data()+i*397),"independent every4climb workerplaintext");
  }
  for(int i:{0,1,31,32,511,1023})for(int steps:{1,2,3,17,257}){
    must(decodeKernel(table,cipher.data(),states,all.data(),table,i,steps),"worker tail/extendedclimbs");auto gold=math_climb(cipher.data(),table,states[i],steps);
    must(std::equal(gold.begin(),gold.end(),all.data()+i*397),"independent allmutation branches/dynamic-conditiondraworder");
  }
  must(!decodeKernel(table,cipher.data(),states,all.data(),table,-1,1)&&!decodeKernel(table,cipher.data(),states,all.data(),table,1024,1)&&!decodeKernel(table,cipher.data(),states,all.data(),table,0,0),"invalidhelperdomains");
  printf("PASS Columnar independent checks=%zu all1024workers/seeds/mutations/397letters/RNGendpoint/knownplaintext\n",checks);
}
