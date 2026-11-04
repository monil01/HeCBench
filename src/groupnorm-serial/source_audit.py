#!/usr/bin/env python3
"""Read-only literal token audit; never compile/import sibling implementation."""
import hashlib
from pathlib import Path
import re

here = Path(__file__).resolve().parent
omp = (here.parent / 'groupnorm-omp/main.cpp').read_text()
local = (here / 'main.cpp').read_text()
original_ref = (here.parent / 'groupnorm-cuda/reference.h').read_text()

def tokens(text):
    text = re.sub(r'//[^\n]*|/\*.*?\*/', '', text, flags=re.S)
    return re.findall(r'[A-Za-z_]\w*|\d+(?:\.\d*)?(?:[eE][+-]?\d+)?[fF]?|[^\s]', text)

def function(text, name):
    pos = text.index('void ' + name + '(')
    start = text.index('{', pos)
    depth = 1
    end = start + 1
    while depth:
        depth += (text[end] == '{') - (text[end] == '}')
        end += 1
    return text[pos:end]

# Remove only directives, including the single continued backward directive.
lines = omp.splitlines(keepends=True)
kept = []
continuation = False
for line in lines:
    directive = continuation or line.lstrip().startswith('#pragma')
    continuation = directive and line.rstrip().endswith('\\')
    if not directive:
        kept.append(line)
plain = ''.join(kept)
observed = local.replace('if (groupnorm_variance) groupnorm_variance[block_idx] = var;', '')
observed = observed.replace('++forward_calls;', '').replace('++backward_calls;', '')
for name in ('groupnorm_forward_kernel','groupnorm_backward_kernel','groupnorm_forward','groupnorm_backward'):
    assert tokens(function(plain,name)) == tokens(function(observed,name)), name
    print('TOKEN EXACT pragma-stripped OMP', name)
assert tokens(original_ref) == tokens((here/'source_cpu.cpp').read_text())
print('TOKEN EXACT complete original CPU reference extraction')
original_common = (here.parent/'groupnorm-cuda/common.h').read_text()
def random_body(text):
    body=text[text.index('for (size_t i'):text.index('return arr;')]
    return tokens(body)
assert random_body(original_common)==random_body((here/'common.h').read_text())
assert local.index('make_random_float(B * C * img_size)') < local.index('make_random_float(C)')
assert 'srand(0);' in local and 'float fwd_acc = 1e-2;' in local and 'float acc = 1e-2;' in local
assert '"dx", B * C * img_size, 1.0f)' in local
for f in here.glob('*.cpp'):
    assert not re.search(r'#\s*include\s*[<"][^>"\n]*(?:omp\.h|\.\./)', f.read_text()), f
for f in ('src/groupnorm-omp/main.cpp','src/groupnorm-cuda/main.cu','src/groupnorm-cuda/reference.h','src/groupnorm-cuda/common.h'):
    p=here.parent.parent/f
    print(hashlib.sha256(p.read_bytes()).hexdigest(),f)
print('SOURCE AUDIT PASS; OMP CPU projection, not CUDA/GPU parity')
