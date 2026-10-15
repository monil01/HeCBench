#!/usr/bin/env python3
from pathlib import Path
import re
p=Path(__file__).resolve().parent
source=(p.parent/'jaccard-cuda/main.cu').read_text()
production=(p/'pipeline.cpp').read_text()
driver=(p/'main.cpp').read_text()
reference=(p/'source_cpu.cpp').read_text()
for text in (source,production):
    assert 'Wi/(Ws-Wi)' in re.sub(r'\s+','',text)
assert 'jaccard_is_opt<weighted,T><<<' in source
assert 'jaccard_is<weighted,T><<<' not in source
assert 'nthreads.x = 64/y;' in source and 'const int y = 4;' in source
assert 'nthreads.x = 32/y;' in source and 'nthreads.z = 8;' in source
for token in ['float sum[16]={0},prior[16]','offset=1;offset<16;offset*=2','sum[lane]+=prior[lane-offset]','sum[lane]+=last','return sum[15]']:
    assert token in production,token
assert 'history[level-1][lane-(1<<(level-1))]' in reference
assert 'while(left<=right)' in reference and 'while(i_ptr<ref_end&&j_ptr<cur_end)' in production
assert 'if(x==0)' in production and 'if(local_sum!=0)weight_i[j]+=local_sum;' in production
assert 'for(int y=0;y<4;++y)' in production and 'for(int x=0;x<8;++x)' in production
assert 'w[j]=weighted?float(j+1)/e:value;' in production
assert 'weighted?float(j+1)/g.e:1.f' in reference
assert '(gamma*g.val[j])*(Wi/(Ws-Wi))' in production
assert 'std::srand(2)' in driver and 'rowElems[c]=std::rand()%10;' in driver
assert driver.index('fill_stage(g.e,wj.data()')<driver.index('row_stage(g,')<driver.index('intersection_stage(g,')<driver.index('final_stage(g,')
assert 'if(error>1e-5)' in driver
for literal in ['0.306667','3.680000','1.380000','0.788571','0.230000','0.920000']:
    assert literal in driver and literal in source
assert './$(program) 1024 512 1000' in (p/'Makefile').read_text()
for f in list(p.glob('*.cpp'))+list(p.glob('*.h')):
    text=f.read_text()
    assert not re.search(r'#\s*include\s*[<"][^>"\n]*(?:cuda|omp\.h|\.\./)',text),f
    assert not re.search(r'\btemplate\s*<',text),f
print('SOURCE AUDIT PASS: active optimized CSR kernel, exact scalar FP32 expressions, 16lane snapshot/carry DAG, full launch groups, all stages, original input/order/DEBUGtolerance; no newtemplates/sibling dependencies')
print('Read-only CUDA audit; intended width16 projection only, NOT GPU/fullmask-divergence bitparity. Inactive binary-search kernel is CPU oracle, NOT extra timed variant.')
