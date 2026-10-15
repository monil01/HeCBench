#!/usr/bin/env python3
"""Independent mathematical validation; not part of production pricing."""
from pathlib import Path
import struct
import sys
import numpy as np


def inspect(path, expected_run=None, expected_runs=None):
    raw = Path(path).read_bytes()
    h = struct.unpack_from('=8I', raw)
    assert h[0] == 0x414f5031
    _, run, runs, steps, paths, put, slots, _ = h
    if expected_run is not None:
        assert run == expected_run and runs == expected_runs
    parameters = np.frombuffer(raw, dtype=np.float64, count=7, offset=32)
    T, S0, K, rate, sigma, dt, probability = parameters
    price = struct.unpack_from('=d', raw, 88)[0]
    cells = steps * paths
    samples = np.frombuffer(raw, dtype=np.float64, count=cells, offset=96).reshape(steps, paths)
    values = np.frombuffer(raw, dtype=np.float64, count=cells, offset=96+cells*8).reshape(steps, paths)
    matrices = np.frombuffer(raw, dtype=np.float64, count=16*steps, offset=96+16*cells).reshape(steps, 16)
    flags = np.frombuffer(raw, dtype=np.int32, count=steps, offset=96+16*cells+128*steps)
    assert len(raw) == 96+16*cells+132*steps
    # Different path formula: cumulative log prices rather than multiplying
    # per-step exponentials. Float64 is an oracle here, not a production change.
    log_prices = np.cumsum((rate-.5*sigma*sigma)*dt + sigma*np.sqrt(dt)*samples, axis=0)
    stock = S0*np.exp(log_prices)
    payoff = (lambda x: np.maximum(K-x, 0)) if put else (lambda x: np.maximum(x-K, 0))
    assert np.all(np.isfinite(values))
    assert np.allclose(values[:-1], stock[:-1], rtol=1e-11, atol=1e-11)
    source_cashflow = values[-1]
    assert abs(price - np.exp(-rate*dt)*source_cashflow.mean()) <= 1e-11*max(1, abs(price))
    cashflow = payoff(stock[-1])
    max_gram = 0.
    max_inverse = 0.
    for t in range(steps-2, -1, -1):
        eligible = stock[t] < K if put else stock[t] > K
        assert flags[t] == (eligible.sum() < 4)
        if eligible.sum() < 4:
            cashflow *= np.exp(-rate*dt)
            continue
        x = stock[t, eligible]
        design = np.stack([np.ones_like(x), x, x*x], axis=1)
        beta = np.linalg.lstsq(design, cashflow[eligible], rcond=None)[0]
        R = np.array([[matrices[t, 0], matrices[t, 1], matrices[t, 2]],
                      [0, matrices[t, 3], matrices[t, 4]], [0, 0, matrices[t, 5]]])
        gram = design.T @ design
        max_gram = max(max_gram, np.max(np.abs(R.T@R-gram)/np.maximum(1, np.abs(gram))))
        if slots == 12:
            W = np.array([[matrices[t, 6], matrices[t, 7], matrices[t, 8]],
                          [0, matrices[t, 9], matrices[t, 10]], [0, 0, matrices[t, 11]]])
        else:
            W = matrices[t, 6:15].reshape(3, 3)
        max_inverse = max(max_inverse, np.max(np.abs(W@R-np.eye(3))))
        continuation = beta[0] + beta[1]*stock[t] + beta[2]*stock[t]**2
        immediate = payoff(stock[t])
        cashflow = np.where((immediate > 1e-8) & (immediate > np.exp(-rate*dt)*continuation),
                            immediate, np.exp(-rate*dt)*cashflow)
    independent_price = np.exp(-rate*dt)*cashflow.mean()
    assert max_gram <= 1e-8
    assert max_inverse <= 1e-3
    assert abs(price-independent_price) <= 1e-3*max(1, abs(independent_price))
    print(f'run={run}/{runs} paths={paths} steps={steps} source={price:.12g} independent_LS={independent_price:.12g} '
          f'price_error={abs(price-independent_price):.12g} gram_scaled={max_gram:.12g} inverse_abs={max_inverse:.12g}', flush=True)
    return price, independent_price, max_gram, max_inverse


if __name__ == '__main__':
    if len(sys.argv) == 2:
        inspect(sys.argv[1])
    else:
        assert len(sys.argv) == 3
        runs = int(sys.argv[2])
        assert runs > 0
        results = [inspect(f'{sys.argv[1]}.{run}.bin', run, runs) for run in range(runs)]
        values = np.array(results)
        print(f'PASS independent all{runs} actual runs: maximum_price_error={np.max(np.abs(values[:,0]-values[:,1])):.12g} '
              f'maximum_gram_scaled={values[:,2].max():.12g} maximum_inverse_abs={values[:,3].max():.12g} '
              f'mean_source_price={values[:,0].mean():.12g}; source MonteCarlo estimator, not exact optimal-American price', flush=True)
