#!/usr/bin/env python3
"""Independent first-step oracle for the exact standard data.

Default perplexity 50 exceeds the 31 non-self neighbors, so the source's
200-round search reaches beta=2**-200 and every non-self exponential is 1
in float32. Repulsion is independently evaluated with the first Cauchy
series terms through point moments, with a conservative remainder bound.
This does not run the production search, interpolation or DFT algorithm.
"""
import array
import math
import pathlib
import sys

root = pathlib.Path(__file__).resolve().parent
data = root.parent / "tsne-cuda" / "data"
initial = [float(x) for x in (data / "points.txt").read_text().split()]
n = 60000
k = 32
assert len(initial) == 2*n
# Round textual inputs to their actual float32 representation.
points = array.array("f", initial)
indices = array.array("q")
with (data / "mnist_faissed" / "indices").open("rb") as stream:
    indices.fromfile(stream, n*k)
if sys.byteorder != "little":
    indices.byteswap()
distances = array.array("f")
with (data / "mnist_faissed" / "distances").open("rb") as stream:
    distances.fromfile(stream, n*k)
rows = [set(indices[i*k:(i+1)*k]) for i in range(n)]
assert all(len(row) == k for row in rows)
assert all(indices[i*k] == i and distances[i*k] == 0 for i in range(n))
assert all(math.isfinite(d) and d >= 0 for d in distances)
assert max(distances) > 0
extent = max(points)-min(points)
# d^2 <= 2*extent^2. For q^2, |q^2 - (1-2*d^2)| <= 3*d^4.
distance_bound = 2*extent*extent
sx = sum(points[:n]); sy = sum(points[n:])
sxx = sum(x*x for x in points[:n]); syy = sum(y*y for y in points[n:])
sxy = sum(points[i]*points[n+i] for i in range(n))
sr2 = sxx+syy
sxr2 = sum(points[i]*(points[i]**2+points[n+i]**2) for i in range(n))
syr2 = sum(points[n+i]*(points[i]**2+points[n+i]**2) for i in range(n))
normalization = n*(n-1) - (2*n*sr2-2*(sx*sx+sy*sy))
normalization_remainder = n*n*distance_bound**2
repulsion_remainder = 3*n*extent*distance_bound**2
expected = [0.0]*(2*n)
updates = []
for i in range(n):
    x=points[i]; y=points[n+i]
    r2=x*x+y*y
    sumd2=n*r2+sr2-2*x*sx-2*y*sy
    repx=n*x-sx-2*(x*sumd2-(r2*sx+sxr2-2*x*sxx-2*y*sxy))
    repy=n*y-sy-2*(y*sumd2-(r2*sy+syr2-2*x*sxy-2*y*syy))
    ax=ay=0.0
    for pos in range(i*k+1,(i+1)*k):
        j=indices[pos]
        dx=x-points[j]; dy=y-points[n+j]
        p=(1+int(i in rows[j]))/(31*2*n)
        q=1/(1+dx*dx+dy*dy)
        ax+=p*q*dx; ay+=p*q*dy
    for offset,coord,attr,rep in ((0,x,ax,repx),(n,y,ay,repy)):
        gradient=12*attr-rep/normalization
        gain=1.2 if math.copysign(1,gradient)<0 else 0.8
        update=-200*gain*gradient
        expected[offset+i]=coord+update
        updates.append(update)

output = pathlib.Path(sys.argv[1] if len(sys.argv)>1 else root/"tsne_mnist_output.txt")
lines = output.read_text().splitlines()
assert lines[0] == "60000 2" and len(lines) == n+1
worst = 0.0
for i,line in enumerate(lines[1:]):
    values=[float(x) for x in line.split()]
    assert len(values)==2
    for axis,value in enumerate(values):
        wanted=expected[axis*n+i]
        error=abs(value-wanted)/max(1,abs(wanted))
        assert math.isfinite(value) and error <= 1e-3, (i,axis,value,wanted,error)
        worst=max(worst,error)
print(f"PASS exact-data independent first-step oracle: {2*n} coordinates; max scaled error {worst:.9g}")
print(f"Expected gradient norm {math.sqrt(sum(u*u for u in updates)):.9g}")
print(f"Cauchy series bounds: normalization {normalization_remainder:.9g}, repulsive component {repulsion_remainder:.9g}; tolerance remains 0.001")
