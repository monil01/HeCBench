#!/usr/bin/env python3
"""Optional native OUTPUT/DEBUG/tuning and explicit source storage limits."""
import json
from pathlib import Path
import subprocess
import sys

source=Path(__file__).resolve().parent
logs=Path(sys.argv[1]).resolve();logs.mkdir(parents=True,exist_ok=True)
base=['g++','-O2','-std=c++17','-fno-tree-vectorize','-fno-tree-slp-vectorize']
files=[str(source/x) for x in ['hybridsort.c','bucketsort.c','mergesort.c']]
configurations={'no_output':[], 'debug':['-DDEBUG','-DOUTPUT'],
 'tuned':['-DOUTPUT','-DHISTO_WG_SIZE_0=64','-DBUCKET_WG_SIZE_0=64',
          '-DBUCKET_WG_SIZE_1=16','-DMERGE_WG_SIZE_0=64','-DMERGE_WG_SIZE_1=64']}
results=[]
for name,flags in configurations.items():
    target=logs/('main_'+name)
    result=subprocess.run([*base,*flags,*files,'-o',str(target)],capture_output=True,text=True,timeout=60)
    (logs/(name+'-build.log')).write_text(result.stdout+result.stderr)
    assert result.returncode==0,(name,result.stderr)
    with (logs/(name+'-cli.json')).open('w') as output:
        guard=subprocess.run(['python3',str(source/'guard_test.py'),str(target),str(logs/(name+'-fixtures'))],stdout=output,stderr=subprocess.PIPE,text=True,timeout=120)
    assert guard.returncode==0,(name,guard.stderr)
    results.append({'variant':name,'build':'PASS','cli_file_cases':15})
for name,flag in [('histogram_storage','-DHISTO_WG_SIZE_0=128'),
                  ('bucket_storage','-DBUCKET_WG_SIZE_1=64')]:
    result=subprocess.run([*base,flag,'-c',str(source/'bucketsort.c'),'-o',str(logs/(name+'.o'))],capture_output=True,text=True,timeout=60)
    (logs/(name+'-expected-error.log')).write_text(result.stdout+result.stderr)
    assert result.returncode!=0 and 'static assertion failed' in result.stderr,(name,result.stderr)
    results.append({'limit_guard':name,'expected_build_rejection':True,'exit':result.returncode})
print(json.dumps({'status':'PASS','results':results},indent=2))
