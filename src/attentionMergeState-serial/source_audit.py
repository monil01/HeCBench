#!/usr/bin/env python3
"""Read-only local source token audit; no GPU/runtime parity claim."""
import pathlib
import re
p=pathlib.Path(__file__).resolve().parent
def clean(s):
    s=re.sub(r'/\*.*?\*/|//[^\n]*','',s,flags=re.S)
    s=s.replace('\\\n',' ')
    return re.sub(r'^\s*#pragma[^\n]*','',s,flags=re.M)
def tokens(s):
    return re.findall(r'\w+|[^\s]',clean(s))
def body(s,marker):
    start=s.index('{',s.index(marker)); depth=1; end=start+1
    while depth:
        depth+=(s[end]=='{')-(s[end]=='}'); end+=1
    return s[start+1:end-1]
omp=(p.parent/'attentionMergeState-omp/main.cpp').read_text()
cuda=(p.parent/'attentionMergeState-cuda/main.cu').read_text()
kernel=(p/'kernel.cpp').read_text()
ref=(p.parent/'attentionMergeState-sycl/reference.h').read_text()
local=(p/'source_cpu.cpp').read_text()
for marker in ('uint32_t xorshift32','float uint32_to_uniform','void uniform_fill_kernel'):
    assert tokens(body(omp,marker))==tokens(body(kernel,marker)),marker
assert tokens(body(omp,'void merge_attn_states_kernel('))==tokens(body(kernel,'void merge_attn_states_kernel('))
assert tokens(body(ref,'void reference ('))==tokens(body(local,'void reference ('))
packed=body(omp,'void merge_attn_states_kernel2(')
packed=re.sub(r'  typedef struct alignas\(16\) \{.*?  \} pack_128b_t;','',packed,flags=re.S)
packed=packed.replace('pack_128b_t p_out_pack = reinterpret_cast<const pack_128b_t*>(prefix_head_ptr)[pack_idx];\n          pack_128b_t s_out_pack = reinterpret_cast<const pack_128b_t*>(suffix_head_ptr)[pack_idx];\n          pack_128b_t o_out_pack;',
'''scalar_t p_out_pack[pack_size], s_out_pack[pack_size], o_out_pack[pack_size];
          std::memcpy(p_out_pack, prefix_head_ptr + pack_offset, 16);
          std::memcpy(s_out_pack, suffix_head_ptr + pack_offset, 16);''')
for name in ('p','s'):
    packed=packed.replace('reinterpret_cast<const scalar_t*>(&'+name+'_out_pack)[i]',name+'_out_pack[i]')
packed=packed.replace('reinterpret_cast<scalar_t*>(&o_out_pack)[i]','o_out_pack[i]')
packed=packed.replace('reinterpret_cast<pack_128b_t*>(output_head_ptr)[pack_idx] = o_out_pack;',
                      'std::memcpy(output_head_ptr + pack_offset, o_out_pack, 16);')
assert tokens(packed)==tokens(body(kernel,'void merge_attn_states_kernel2(')),'packed scalar16byte extraction'
for line in ('const float max_lse = fmaxf(p_lse, s_lse);','const float p_se = expf(p_lse);',
             'const float out_se = p_se + s_se;','const float p_scale = p_se / out_se;',
             'const float o_out_f = p_out_f * p_scale + (s_out_f * s_scale);'):
    assert line in cuda and line in kernel,line
main=(p/'main.cpp').read_text()
assert 'for (int i = 0; i < 100; ++i)' in main and 'for (int i = 0; i < repeat; ++i)' in main
assert main.count('fill_data(')==4 and 'const uint64_t seed = 1234;' in main
assert 'std::fabs(a-r) > 1e-3f' in main and 'std::fabs(lse[i]-r_lse[i]) > 1e-3f' in main
for h in (32,64,128,256):
    assert f'1024 {h} 128 1000' in (p/'Makefile').read_text()
for name in ('kernel.cpp','source_cpu.cpp','attention.h','main.cpp','capture.cpp','check.cpp'):
    s=clean((p/name).read_text())
    assert not re.search(r'#\s*include\s*[<"]\.\./|omp\.h|cuda\.h|#\s*pragma|std::thread|_mm\w*',s),name
assert 'source_cpu(' not in kernel
print('PASS scalar kernel/CPUref/RNG-fill bodies literal; packed body token-equal modulo scalar16byte memcpy; CUDA packed FP32 expressions; all4shapes/100warmup/seed1234/abs1e-3; local plain host')
print('GPU unavailable; no GPU bit/performance parity. Existing templates only. BF16 finite RNE adapter; no CUDA NaN-payload parity claim.')
