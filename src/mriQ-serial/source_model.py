#!/usr/bin/env python3
"""Emit apply_patch for test-only host lifting of actual CUDA source Q kernel.

The input kernel statement body and struct are unchanged except scalar xIndex/
private argument ownership. Original source remains read-only. Native CUDA's
unguarded rounded tail lanes are not called beyond numX. Only defined source
K shapes are accepted by this exact oracle; undefined odd multi-tile tails are
tested separately against independent math, not claimed source-exact.
"""
from pathlib import Path
import hashlib
import sys

root=Path(__file__).resolve().parents[2]
text=(root/'src/mriQ-cuda/computeQ.cu').read_text()
start=text.index('struct kValues');end=text.index('};',start)+2
out='// Original Illinois2007 mriQ CUDA source, read-only CPU test lift.\n'
out+='// SHA256 '+hashlib.sha256(text.encode()).hexdigest()+'\nnamespace source_reference {\n'
out+=text[start:end]+'\nstatic kValues ck[1024];\n'
start=text.index('{',text.index('ComputeQ_GPU('));end=text.index('\nvoid computePhiMag_GPU',start)
body=text[start+1:end].rstrip();assert body.endswith('}')
body=body[:-1].replace('int xIndex = blockIdx.x*KERNEL_Q_THREADS_PER_BLOCK + threadIdx.x;',
 'int kGlobalIndex = base;')
out+='void kernel(int numK,int base,int numX,const float* x,const float* y,const float* z,float* Qr,float* Qi) {\n'
out+='for(int xIndex=0;xIndex<numX;++xIndex) {\n'+body+'\n}\n}\n'
out+='void phi(int n,const float* r,const float* i,float* p) {\n'
out+='for(int k=0;k<n;++k) {float real=r[k];float imag=i[k];p[k]=real*real+imag*imag;}\n}\n'
out+='void q(int nk,int nx,const float* x,const float* y,const float* z,const kValues* k,float* r,float* i) {\n'
out+='for(int tile=0;tile<(nk+1023)/1024;++tile) {int base=tile*1024;int count=nk-base<1024?nk-base:1024;\n'
out+='memcpy(ck,k+base,count*sizeof(kValues));kernel(nk,base,nx,x,y,z,r,i);}\n}\n}\n'
print('*** Begin Patch\n*** Add File: '+sys.argv[1])
for line in out.splitlines():print('+'+line)
print('*** End Patch')
