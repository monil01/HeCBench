#!/usr/bin/env python3
"""Independent dense-operator/NumPy-SVD oracle; smoke is NOT standard data."""
import pathlib
import struct
import subprocess
import sys
import tempfile
import numpy as np

MAGIC = 0x7961727261776172

def write_ra(path, data, dims):
    z = np.asarray(data, dtype="<c8").ravel()
    path.write_bytes(struct.pack("<6Q", MAGIC, 0, 4, 8, z.nbytes, len(dims))
                     + struct.pack("<" + "Q"*len(dims), *dims) + z.tobytes())

def read_ra(path):
    raw = path.read_bytes()
    magic, flags, kind, width, size, rank = struct.unpack_from("<6Q", raw)
    assert (magic, flags, kind, width) == (MAGIC, 0, 4, 8)
    dims = struct.unpack_from("<" + "Q"*rank, raw, 48)
    assert len(raw) == 48 + rank*8 + size
    return np.frombuffer(raw, dtype="<c8", offset=48+rank*8).copy(), dims

def oracle(img, mask, rows, cols, nt, iterations, mu):
    # Dense Fourier basis, independent of the port's recursive FFT.
    n = rows*cols*nt
    basis_r = np.exp(-2j*np.pi*np.outer(np.arange(rows), np.arange(rows))/rows)
    basis_c = np.exp(-2j*np.pi*np.outer(np.arange(cols), np.arange(cols))/cols)
    basis = np.kron(basis_c, basis_r)/np.sqrt(rows*cols)
    def fwd(a):
        return (basis @ a.reshape(rows*cols, nt, order="F")).ravel(order="F")*mask
    def back(a):
        return (basis.conj().T @ (a*mask).reshape(rows*cols, nt, order="F")).ravel(order="F")
    # Explicit incidence matrices: spatial planes, Neumann endpoints.
    gradients = []
    adjoints = []
    for axis, stride, length in [(0, rows, cols), (1, 1, rows), (2, rows*cols, nt)]:
        d = np.zeros((n, n), dtype=np.float64)
        for k in range(n):
            coord = (k//stride)%length
            if coord+1 < length:
                scale = 1/mu if axis == 2 else 1
                d[k, k], d[k, k+stride] = -scale, scale
        gradients.append(d)
        adj = -d.T
        if axis == 2:
            # Preserve the original source's unscaled temporal endpoints.
            for k in range(n):
                coord = (k//stride)%length
                if coord in (0, length-1):
                    adj[k] *= mu
        adjoints.append(adj)
    img = img/abs(img[np.argmax(abs(img.real)+abs(img.imag))].real)
    b = fwd(img)
    z = back(b)
    l = np.maximum(z.real, 0).astype(complex)
    s = np.zeros(n, complex)
    w = np.zeros((3, n), complex)
    p = w.copy()
    q = np.zeros((6, n), complex)
    r = s.copy()
    lb, sb, wb = l.copy(), s.copy(), w.copy()
    sigma = tau = .25
    for it in range(1, iterations+1):
        lo, so, wo = l.copy(), s.copy(), w.copy()
        alpha1 = np.exp(it/iterations*np.log(.002)
                        + (iterations-it)/iterations*np.log(.004))
        alpha0 = np.sqrt(2)*alpha1
        r = (r+sigma*(fwd(lb+sb)-b))/(1+sigma)
        p -= sigma*(np.array([d @ sb for d in gradients])+wb)
        p /= np.maximum(1, np.linalg.norm(p, axis=0)/alpha1)
        # Symmetrized negative-adjoint tensor, source q component ordering.
        ax, ay, at = adjoints
        tensor = np.array([ax @ wb[0], ay @ wb[1], at @ wb[2],
                           (ay @ wb[0]+ax @ wb[1])/2,
                           (ax @ wb[2]+at @ wb[0])/2,
                           (at @ wb[1]+ay @ wb[2])/2])
        q -= sigma*tensor
        qnorm = np.sqrt(np.sum(abs(q[:3])**2, axis=0)
                        + 2*np.sum(abs(q[3:])**2, axis=0))
        q /= np.maximum(1, qnorm/alpha0)
        z = back(r)
        s -= tau*(z + sum(adjoints[k] @ p[k] for k in range(3)))
        dx, dy, dt = gradients
        divq = np.array([dx @ q[0]+dy @ q[3]+dt @ q[4],
                         dx @ q[3]+dy @ q[1]+dt @ q[5],
                         dx @ q[4]+dy @ q[5]+dt @ q[2]])
        w -= tau*(divq-p)
        matrix = (l-tau*z).reshape((rows*cols, nt), order="F")
        u, sv, vh = np.linalg.svd(matrix, full_matrices=False)
        l = ((u*np.maximum(sv-.5, 0)) @ vh).ravel(order="F")
        sb, wb, lb = 2*s-so, 2*w-wo, 2*l-lo
    return np.concatenate([l, s])

def main():
    executable = pathlib.Path(sys.argv[1] if len(sys.argv)>1 else "./main").resolve()
    rng = np.random.default_rng(20261013)
    count = 0
    worst = 0.
    with tempfile.TemporaryDirectory(prefix="tgvnn-codex-oracle-") as directory:
        root = pathlib.Path(directory)
        for rows, cols, nt in [(3, 4, 3), (4, 3, 4), (3, 3, 2)]:
            n = rows*cols*nt
            img = (rng.uniform(.2, 2., n)+1j*rng.uniform(-.3,.3,n)).astype(np.complex64)
            for complex_mask in [False, True]:
                mask = rng.integers(0, 2, n).astype(np.complex64)
                if complex_mask:
                    mask *= np.complex64(.8+.2j)
                write_ra(root/"image.ra", img, (rows, cols, nt))
                write_ra(root/"mask.ra", mask, (rows, cols, nt))
                for iterations, mu in [(0, 1.), (1, 1.), (2, 2.), (5, .7)]:
                    result = subprocess.run([str(executable), "-i", str(iterations),
                                             "-m", str(mu), "-o", str(root/"out.ra"),
                                             str(root/"image.ra"), str(root/"mask.ra")],
                                            capture_output=True, text=True, check=True)
                    actual, dims = read_ra(root/"out.ra")
                    assert dims == (rows, cols, nt, 2)
                    expected = oracle(img.astype(complex), mask.astype(complex),
                                      rows, cols, nt, iterations, mu)
                    errors = abs(actual-expected)/np.maximum(1, abs(expected))
                    worst = max(worst, errors.max())
                    assert np.isfinite(actual).all()
                    assert (errors <= 1e-3).all(), (rows, cols, nt, iterations, mu, errors.max())
                    assert "The SER of recon:" in result.stdout
                    assert "Total execution time of tgv:" in result.stdout
                    count += actual.size
    print(f"PASS independent dense-DFT/incidence/NumPy-SVD oracle: {count} complex values; max scaled error {worst:.9g}; tolerance 1e-3")

if __name__ == "__main__":
    main()
