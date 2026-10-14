#!/usr/bin/env python3
"""Real source file-mode/CLI tests; never substitutes for native ./main r."""
from array import array
import json
from pathlib import Path
import struct
import subprocess
import sys
import os

binary=Path(sys.argv[1]).resolve()
base=Path(sys.argv[2]).resolve();base.mkdir(parents=True,exist_ok=True)
cases={'one':'-3\n','constant':' '.join(['7']*129),
       'signed_zero':'0 -0 0 -0 -1 1 -0 0\n',
       'negative':'-10 -1 -3.5 -1 0 2 0.25 -0 100 -20 0.5\n',
       'duplicates':' '.join(str((i%17)-8) for i in range(4097)),
       'endpoint':'0 1 0.5 1 0 0.75 0.125\n',
       'empty':'','malformed':'1 2 junk 3\n','nonfinite':'1 nan 2\n',
       'infinite':'0 inf 1\n','span_overflow':'-3.4028234663852886e38 3.4028234663852886e38\n'}
valid={'one','constant','signed_zero','negative','duplicates','endpoint'}
results=[]
for name,content in cases.items():
    work=base/name;work.mkdir(exist_ok=True)
    path=work/'input.txt';path.write_text(content)
    environment=os.environ.copy();environment['HYBRIDSORT_RESULTS']=str(work/'result.bin')
    result=subprocess.run([str(binary),str(path)],cwd=work,env=environment,capture_output=True,text=True,timeout=60)
    diagnostic=result.stdout+result.stderr
    assert not any(t in diagnostic for t in ['AddressSanitizer','runtime error:','LeakSanitizer']),diagnostic
    assert result.returncode==(0 if name in valid else 1),(name,result.returncode,diagnostic)
    if name in valid:
        assert 'Checking result...PASSED.' in diagnostic,(name,diagnostic)
        expected=[struct.pack('<f',float(x)) for x in content.split()]
        raw=(work/'result.bin').read_bytes()
        actual=[raw[i:i+4] for i in range(0,len(raw),4)]
        assert sorted(expected)==sorted(actual),(name,'FP32 bit-multiset')
        values=[struct.unpack('<f',x)[0] for x in actual]
        assert values==sorted(values),(name,'numeric order')
        assert len((work/'hybridinput.txt').read_text().split())==len(expected)
        if (work/'hybridoutput.txt').exists():
            text=(work/'hybridoutput.txt').read_text().split()
            assert text==[format(x,'.6f') for x in values],(name,'OUTPUT used wrong result buffer')
    else: assert 'ERROR:' in diagnostic,(name,diagnostic)
    results.append({'case':name,'exit':result.returncode,'pass':True})
for args in [[],['r','extra'],['--size','16'],[str(base/'missing.txt')]]:
    result=subprocess.run([str(binary),*args],cwd=base,capture_output=True,text=True,timeout=5)
    diagnostic=result.stdout+result.stderr
    assert result.returncode==1,(args,diagnostic)
    assert not any(t in diagnostic for t in ['AddressSanitizer','runtime error:','LeakSanitizer'])
    results.append({'args':args,'exit':1,'pass':True})
print(json.dumps({'status':'PASS','cases':len(results),'results':results},indent=2))
