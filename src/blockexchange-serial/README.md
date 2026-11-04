# Serial block exchange

The serial reference uses 256 logical threads and four items per thread.
Inputs are the integers `0..n-1`. Each tile maps destination `d` to origin
`base + 256 * (local % 4) + local / 4`.

For a partial tile, an absent source item has the explicitly selected value
zero. Every in-range destination is written on every repetition. This defines
the repaired serial reference; the original CUDA guarded load leaves absent
thread items uninitialized, so equivalence to those undefined values is not
claimed.

The inherited native check accepts partial tiles without inspecting their
contents. Numerical verification therefore checks every input and output
independently, including every zero-filled tail value. Timing, GPU scheduling,
and original undefined behavior are outside that numerical claim.
