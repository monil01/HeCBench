#!/usr/bin/env python3
"""All original-size keys must equal the independent comparison-sort oracle."""
from array import array
import hashlib
import json
from pathlib import Path
import sys

expected=Path(sys.argv[1]).read_bytes()
candidate=Path(sys.argv[2]).read_bytes()
assert len(expected)==len(candidate)==4194304*4
assert candidate==expected,'full source/oracle permutation mismatch'
keys=array('I');keys.frombytes(candidate)
assert keys.itemsize==4 and len(keys)==4194304
assert all(keys[i]<=keys[i+1] for i in range(len(keys)-1))
print(json.dumps({'status':'PASS','uint32_keys':len(keys),'bytes':len(candidate),
    'exact_oracle_match':True,'first':keys[0],'last':keys[-1],
    'sha256':hashlib.sha256(candidate).hexdigest()},indent=2))
