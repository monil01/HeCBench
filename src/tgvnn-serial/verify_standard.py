#!/usr/bin/env python3
"""Independent full-data output/SER checks; does not rerun reconstruction."""
import pathlib
import re
import sys
import numpy as np
from verify import read_ra

root = pathlib.Path(__file__).resolve().parent
img, dims = read_ra(root/"../tgvnn-cuda/data/pincat.ra")
mask, mdims = read_ra(root/"../tgvnn-cuda/data/pincat_mask.ra")
out, odims = read_ra(pathlib.Path(sys.argv[1]))
text = pathlib.Path(sys.argv[2]).read_text()
assert dims == mdims == (128, 128, 50)
assert odims == (128, 128, 50, 2)
assert out.size == img.size*2 and np.isfinite(out).all()
scale = abs(img[np.argmax(abs(img.real)+abs(img.imag))].real)
original = img.astype(np.complex128)/scale
shape = (dims[2], dims[1], dims[0])
# NULL embedding arrays select default contiguous timepoint batches in cuFFT.
b = np.fft.fftn(original.reshape(shape), axes=(1, 2), norm="ortho").ravel()*mask
z = np.fft.ifftn((b*mask).reshape(shape), axes=(1, 2), norm="ortho").ravel()
recon = out[:img.size].astype(complex)+out[img.size:]
for name, a in [("zerofill", z), ("recon", recon)]:
    expected = -20*np.log10(np.linalg.norm(abs(a)-abs(original))/np.linalg.norm(abs(original)))
    printed = float(re.search(r"The SER of "+name+r":\s+([-+.0-9]+) dB", text).group(1))
    # Compare the expected observable two-decimal output, without widening tolerance.
    assert printed == float(f"{expected:.2f}"), (name, printed, expected)
    print(f"PASS full standard {name} SER {printed:.2f} dB (independent {expected:.9f})")
print(f"PASS full standard RA shape/finite: {out.size} complex values")
