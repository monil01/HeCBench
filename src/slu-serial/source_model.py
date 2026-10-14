#!/usr/bin/env python3
"""Emit test-only actual OMP source FP32 arithmetic as an apply_patch header."""
from pathlib import Path
import hashlib
import sys
text=(Path(__file__).resolve().parents[1]/'slu-omp/numeric.cpp').read_text()
divide='val_dev[currentLPos + offset] /= val_dev[l_col_ptr_dev[currentCol]];'
update='val_dev[subColElem] += -tmpMem[ridx+n*bid]*s[wid];'
assert divide in text and update in text
out='// Actual original OMP source arithmetic; SHA256 '+hashlib.sha256(text.encode()).hexdigest()+'\n'
out+='static float source_divide(float value,float pivot) {float val_dev[2]={pivot,value};unsigned currentLPos=1,offset=0,currentCol=0,l_col_ptr_dev[1]={0};\n'+divide+'\nreturn val_dev[1];}\n'
out+='static float source_update(float value,float lower,float upper) {float val_dev[1]={value},tmpMem[1]={lower},s[1]={upper};unsigned subColElem=0,ridx=0,n=1,bid=0,wid=0;\n'+update+'\nreturn val_dev[0];}\n'
print('*** Begin Patch\n*** Add File: '+sys.argv[1])
for line in out.splitlines():print('+'+line)
print('*** End Patch')
