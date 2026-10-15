"""Test-only mechanical host adapter of the immutable CUDA source (no GPU)."""
import pathlib, sys, hashlib, json
root=pathlib.Path(__file__).resolve().parents[2]
src=root/'src/atomicCAS-cuda/kernels.h'
text=src.read_text()
prefix='''#include "types.h"
namespace literal {
struct Dim { unsigned x; }; Dim threadIdx,blockIdx,blockDim;
U64 load_bits(const void*p){return read_word(p);}
U64 atomicCAS(U64*p,U64 a,U64 b){return cas_word(p,a,b);}
U64 __double_as_longlong(double x){return bits(x);}
double __longlong_as_double(U64 x){return double_value(x);}
'''
text=text.replace('__device__','').replace('__forceinline__','inline').replace('__global__','')
# Defined loads preserve object representations without CUDA's aliasing extension.
text=text.replace('long long ret = *address;', 'long long ret = signed_value(read_word(address));', 1)
text=text.replace('unsigned long long ret = *address;', 'unsigned long long ret = read_word(address);')
text=text.replace('long long ret = *address;', 'long long ret = signed_value(read_word(address));')
text=text.replace('unsigned long long ret = *ptr;', 'unsigned long long ret = load_bits(ptr);')
suffix='''
}
void source_control(unsigned type,unsigned op,void*p,unsigned blocks,unsigned lanes){
 U64 u=read_word(p); S64 s=signed_value(u); double f=double_value(u);
 literal::blockDim.x=lanes;
 for(unsigned b=0;b<blocks;++b)for(unsigned l=0;l<lanes;++l){
 literal::blockIdx.x=b;literal::threadIdx.x=l;
 #define CALL(T,P) if(op==0)literal::atomicMinDerived<T>(P);else if(op==1)literal::atomicMaxDerived<T>(P);else literal::atomicAddDerived<T>(P)
 if(type==0){CALL(U64,&u);}else if(type==1){CALL(S64,&s);}else{CALL(double,&f);}
 #undef CALL
 }
 if(type==0)std::memcpy(p,&u,8);else if(type==1)std::memcpy(p,&s,8);else std::memcpy(p,&f,8);
}
'''
dest=pathlib.Path(sys.argv[1]);dest.write_text(prefix+text+suffix)
print(json.dumps({'upstream':str(src),'sha256':hashlib.sha256(src.read_bytes()).hexdigest(),'policy':'CUDA <12080 plain-load branch; memcpy bit load/CAS adapter; original 9 helpers and 3 kernels; ascending block/lane serialization'}))
