#!/usr/bin/env python3
"""Negative native CLI guards; no alternate size/reduced-workload entry point."""
import json
from pathlib import Path
import subprocess
import sys

binary=str(Path(sys.argv[1]).resolve())
cases=[[],['0'],['-1'],['oops'],['1junk'],[''],['2147483648'],
       ['999999999999999999999999999'],['1','extra'],['--size','16']]
results=[]
for args in cases:
    result=subprocess.run([binary,*args],capture_output=True,text=True,timeout=5)
    diagnostic=result.stdout+result.stderr
    assert result.returncode==1,(args,result.returncode,diagnostic)
    assert 'Usage:' in diagnostic or 'ERROR:' in diagnostic,(args,diagnostic)
    assert not any(token in diagnostic for token in ['AddressSanitizer','runtime error:','LeakSanitizer'])
    results.append({'args':args,'exit':result.returncode,'pass':True})
print(json.dumps({'status':'PASS','cases':len(results),'results':results},indent=2))
