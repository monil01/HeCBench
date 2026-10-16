#!/usr/bin/env python3
"""Read-only source-body audit; never launches a benchmark or edits evidence."""
import hashlib
import json
from pathlib import Path
import re

src = Path(__file__).resolve().parent
root = src.parent

def normal(text):
    text = re.sub(r'/\*.*?\*/|//[^\n]*', '', text, flags=re.S)
    text = re.sub(r'^\s*#pragma omp[^\n]*', '', text, flags=re.M)
    return re.sub(r'\s+', '', text)

def body(text):
    return text[text.index('{'):]

assert normal((src/'kernels.h').read_text()) == normal(
    (root/'addBiasResidualLayerNorm-omp/kernels.h').read_text())
assert normal(body((src/'reference.h').read_text())) == normal(body(
    (root/'addBiasResidualLayerNorm-cuda/reference.h').read_text()))
assert './$(program) 10000' in (src/'Makefile').read_text()
main = (src/'main.cpp').read_text()
assert 'int m = 4096;' in main and 'i < 100' in main and 'n <= 8192' in main
assert 'float error_bound = sizeof(T) >= 4 ? 1e-4f : 0.5f;' in main
print(json.dumps({'status': 'PASS', 'kernel': 'literal pragma-stripped OMP',
                  'reference': 'literal pragma-stripped source CPU body',
                  'hashes': {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                             for p in src.iterdir() if p.suffix in ('.cpp', '.h')}}))
