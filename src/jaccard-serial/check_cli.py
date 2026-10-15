#!/usr/bin/env python3
import subprocess
import sys
b=sys.argv[1]
for args in [[],['1'],['0','1','1'],['-1','1','1'],['3','4','1'],['4','4','0'],['4','4','1x'],['2147483648','1','1'],['2147483647','1','2147483647'],['1','1','1']]:
    r=subprocess.run([b]+args,text=True,capture_output=True,timeout=5)
    assert r.returncode in (1,2),(args,r.returncode)
    print('EXPECTED-REJECT',args,'exit',r.returncode,r.stderr.strip())
print('CLI PASS; zeroedge source-undefined weighted domain explicitly rejected; no huge work')
