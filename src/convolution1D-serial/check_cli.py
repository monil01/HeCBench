#!/usr/bin/env python3
import subprocess
import sys
binary=sys.argv[1]
cases=[[],['1'],['0','1'],['-1','1'],['1','0'],['1','-1'],
       ['1x','1'],['1','1x'],['2147483648','1'],['1','2147483648'],
       ['2147483647','1'],['2147482625','2147483647']]
for args in cases:
    p=subprocess.run([binary]+args,text=True,capture_output=True,timeout=5)
    assert p.returncode in (1,2),(args,p.returncode)
    print('EXPECTED-REJECT',args,'exit',p.returncode,p.stderr.strip())
print('CLI PASS; no huge shape/repeat was executed')
