#!/usr/bin/env python3
"""Read-only audit of every copied score and ASCII encoding-table entry."""
from pathlib import Path
import re

here = Path(__file__).resolve().parent
cuda = (here.parent / "bsw-cuda/main.cu").read_text()
serial = (here / "blosum.h").read_text()
def entries(pattern, text):
    return list(map(int, re.findall(r"-?\d+", re.search(pattern, text, re.S).group(1))))
expected = entries(r"short scores_matrix\[\] = \{(.*?)\};", cuda)
actual = entries(r"blosum62\[24\]\[24\] = \{(.*?)\};", serial)
assert len(expected) == 576 and actual == expected, "BLOSUM62 source mismatch"
driver = (here.parent / "bsw-cuda/driver.cu").read_text()
encoding = entries(r"short h_encoding_matrix\[\] = \{(.*?)\};", driver)
alphabet = "ARNDCQEGHILKMFPSTWYVBZX*"
assert len(encoding) == 91
assert encoding == [alphabet.index(chr(i)) if chr(i) in alphabet else 0 for i in range(91)]
print("PASS authoritative source audit: 576 BLOSUM62 entries and 91 ASCII encoding entries")
