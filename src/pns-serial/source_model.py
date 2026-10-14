#!/usr/bin/env python3
"""Emit an apply_patch addition for a private CPU source-phase test header.

Original files are read only. Statement bodies between original barriers are
unchanged except omp lane/team lookup replacements; lane locals persist across
barriers. This is a test-only mechanical source comparison, NOT production.
Usage: source_model.py .porting-state/porting_logs/pns-serial/source_phase.hpp
Pipe emitted patch to apply_patch. Keep original copyright/LICENSE with evidence.
"""
from pathlib import Path
import hashlib
import re
import sys

root=Path(__file__).resolve().parents[2]
kernel=(root/'src/pns-omp/petri_kernel.cpp').read_text()
rng=(root/'src/pns-omp/rand_gen.cpp').read_text()

def body(text,name):
    definition=re.search(r'void\s+'+name+r'\s*\([^;{}]*\)\s*\{',text)
    assert definition,name
    start=definition.end()-1
    depth=1;end=start+1
    while depth:
        depth+=(text[end]=='{')-(text[end]=='}');end+=1
    return text[start+1:end-1]

out='// TEST ONLY: original Illinois PNS source; see src/pns-omp/LICENSE.\n'
out+='// Original SHA256 kernel='+hashlib.sha256(kernel.encode()).hexdigest()+'\n'
out+='// Original SHA256 rng='+hashlib.sha256(rng.encode()).hexdigest()+'\n'
out+='namespace source_phase {\n'
init=body(rng,'RandomInit').replace('omp_get_thread_num()','0').replace('#pragma omp barrier','')
out+='void init(uint32* mt,uint32 seed) {\n'+init+'\n}\n'
random=body(rng,'BRandom').split('// Tempering')[0]
random=random.replace('uint32 y;','').replace('int thdx;','')
random=random.replace('int threadIdx_x = omp_get_thread_num();','')
out+='void random(uint32* mt) { uint32 ys[256]={};int indices[256]={};\n'
for phase in random.split('#pragma omp barrier'):
    out+='for(int threadIdx_x=0;threadIdx_x<256;++threadIdx_x) {\n'
    out+='uint32& y=ys[threadIdx_x]; int& thdx=indices[threadIdx_x];\n'+phase+'\n}\n'
out+='}\n'
fire=body(kernel,'fire_transition')
fire=fire.replace('int val1, val2, val3, to_update;','').replace('int mark1, mark2;','')
fire=fire.replace('omp_get_thread_num()','lane')
out+='void fire(unsigned char* bytes,int* conflict_array,const int* selected,int step,int N,int thd_thrd) {\n'
out+='char* g_places=reinterpret_cast<char*>(bytes); int locals[256][6]={};\n'
for phase in fire.split('#pragma omp barrier'):
    out+='for(int lane=0;lane<256;++lane) {\n'
    out+='int tr=lane<thd_thrd?selected[lane]/N:0,tc=lane<thd_thrd?selected[lane]%N:0;\n'
    out+='int& val1=locals[lane][0];int& val2=locals[lane][1];int& val3=locals[lane][2];\n'
    out+='int& to_update=locals[lane][3];int& mark1=locals[lane][4];int& mark2=locals[lane][5];\n'
    out+=phase+'\n}\n'
out+='}\n'
reward=body(kernel,'compute_reward_stat')
lane_phase=reward[reward.index('  for (i=0;'):reward.index('#pragma omp barrier')]
out+='void reward(const unsigned char* bytes,int nsquare2,float& variance,int& maximum) {\n'
out+='int* g_places=(int*)bytes; uint32 mt[624]={};\n'
out+='for(int threadIdx_x=0;threadIdx_x<256;++threadIdx_x) {float sum=0; int max=0;int i,temp,data;\n'
out+='int loop_num=nsquare2>>(BLOCK_SIZE_BITS+2);\n'+lane_phase+'\n}\n'
reduction=reward[reward.index('  for (i=(BLOCK_SIZE>>1);'):reward.index('  if (threadIdx_x==0)')]
# The barrier is inside the reduction loop. Lift lane execution around only its
# original guarded body, retaining original i=128..1 controller and statements.
reduction_body=reduction[reduction.index('    if (threadIdx_x<i)'):reduction.index('#pragma omp barrier')]
out+='for(int i=128;i>0;i>>=1) for(int threadIdx_x=0;threadIdx_x<256;++threadIdx_x) {\n'+reduction_body+'\n}\n'
out+='variance=(((float*)mt)[0])/nsquare2-1;maximum=(int)mt[BLOCK_SIZE];\n}\n'
host=(root/'src/pns-omp/main.cpp').read_text()
out+='void statistics(float* h_vars,int* h_maxs,int T,float* results) {\n'+body(host,'compute_statistics')+'\n}\n}\n'
target=sys.argv[1]
print('*** Begin Patch\n*** Add File: '+target)
for line in out.splitlines():print('+'+line)
print('*** End Patch')
