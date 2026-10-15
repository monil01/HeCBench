#!/usr/bin/env python3
"""Native invalid CLI guards only: no reduced benchmark executable or workload."""
import json
from pathlib import Path
import subprocess
import sys

binary = str(Path(sys.argv[1]).resolve())
cases = [[], ['0'], ['0','1','extra'], ['0','0'], ['0','-1'],
         ['0','oops'], ['0','1junk'], ['0','2147483648'], ['0','999999999999999999999'],
         ['oops','100'], ['2147483648','100'], ['0x','100'], ['0','']]
results=[]
for args in cases:
    result=subprocess.run([binary,*args],capture_output=True,text=True,timeout=5)
    text=result.stdout+result.stderr
    assert result.returncode==1, (args,result.returncode,text)
    assert 'Usage:' in text or 'ERROR:' in text, (args,text)
    assert not any(token in text for token in ['AddressSanitizer','runtime error:','LeakSanitizer']),text
    results.append({'args':args,'exit':result.returncode,'pass':True})
print(json.dumps({'status':'PASS','cases':len(results),'results':results},indent=2))
