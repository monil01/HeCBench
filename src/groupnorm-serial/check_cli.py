#!/usr/bin/env python3
import subprocess
import sys
binary=sys.argv[1]
cases=[[],['1']*5,['0','4','1','1','1','2'],['-1','4','1','1','1','2'],
       ['1','4','1','1','3','2'],['1','4','1','1','1','0'],
       ['1','4','1','1','1','2x'],['1','4','1','1','1','2147483648'],
       ['2147483647','1','2','2','1','2147483647']]
for args in cases:
    p=subprocess.run([binary]+args,text=True,capture_output=True,timeout=5)
    assert p.returncode in (1,2),(args,p.returncode,p.stderr)
    if args and args[0]=='2147483647':
        assert 'signed-index overflow' in p.stderr, p.stderr
    print('EXPECTED-REJECT',args,'exit',p.returncode,p.stderr.strip())
print('CLI PASS; INT_MAX repeat parsed but unsafe shape rejected BEFORE work')
