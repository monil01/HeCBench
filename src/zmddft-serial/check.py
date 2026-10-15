#!/usr/bin/env python3
"""Independent full-stage transform validation; no production FFT dependency."""
import hashlib
import json
import pathlib
import re
import subprocess
import sys


def cli(binary):
    binary = str(pathlib.Path(binary).resolve())
    cases = [[], ["0"], ["-1"], ["1bad"], [""], ["2147483648"],
             ["99999999999999999999999999999"], ["1", "extra"]]
    for args in cases:
        run = subprocess.run([binary, *args], capture_output=True, text=True)
        assert run.returncode == 1, (args, run.returncode, run.stdout, run.stderr)
        assert "checksum" not in run.stdout
    print("CLI PASS: 8 invalid/malformed/nonpositive/overflow/argc cases; no duplicate full shape run")


def standard(directory):
    import numpy as np

    directory = pathlib.Path(directory)
    metadata = json.loads((directory / "counts.json").read_text())
    assert metadata == dict(repeat=100, completed=100, teams_per_stage=16384,
                            lanes_per_team=64, stages_per_rep=3,
                            double_count_per_field=33554432, fp_bytes=8,
                            seed=33554432, finite=True), metadata
    assert (directory / "standard.exit").read_text().strip() == "0"
    native = (directory / "standard.log").read_text()
    assert "./main 100" in native and "Average kernel execution time:" in native and "checksum =" in native
    source = (directory / "standard-source.log").read_text()
    assert "FULL SOURCE PASS: x RNG33554432 and p1/p2/y 100663296 original-CUDA-source bit-exact finite doubles" in source
    sequential = float(re.search(r"source full stage2 PASS .* sequential_sum=([^\s]+)", source).group(1))
    assert f"checksum = {sequential:.6f}" in native, (sequential, native)
    fields = {}
    hashes = {}
    for name in ["x", "p1", "p2", "y"]:
        path = directory / f"{name}.bin"
        assert path.stat().st_size == 268435456
        fields[name] = np.memmap(path, mode="r", dtype=np.complex128, shape=(256, 256, 256))
        checksum = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                checksum.update(block)
        hashes[name] = checksum.hexdigest()
    stats = []
    for stage, (input_name, output_name) in enumerate([("x", "p1"), ("p1", "p2"), ("p2", "y")]):
        original, actual = fields[input_name], fields[output_name]
        # Each generated source stage transforms every contiguous 256-complex
        # line, then rotates the transformed coordinate to the leading axis.
        expected = np.fft.fft(original, axis=2).transpose(2, 0, 1)
        max_abs = max_scaled = 0.0
        input_energy = output_energy = 0.0
        for plane in range(256):
            values, reference = actual[plane], expected[plane]
            assert np.isfinite(values).all()
            error = np.abs(values - reference)
            scale = np.maximum(1.0, np.abs(reference))
            # Source supplies only checksum, no error tolerance. Apply the
            # runbook fallback, unchanged: 1e-3*max(1,abs(expected)).
            assert np.all(error <= 1e-3 * scale), (stage, plane, float(error.max()))
            max_abs = max(max_abs, float(error.max()))
            max_scaled = max(max_scaled, float((error / scale).max()))
            input_energy += float(np.sum(np.abs(original[plane]) ** 2, dtype=np.float64))
            output_energy += float(np.sum(np.abs(values) ** 2, dtype=np.float64))
        # Physical mathematical invariants appropriate to a complex transform;
        # no Hermitian symmetry is assumed for complex-valued random input.
        energy_relative = abs(output_energy - 256 * input_energy) / max(1.0, 256 * input_energy)
        assert energy_relative <= 1e-3
        dc_reference = np.sum(original, axis=2)
        dc_error = np.abs(actual[0] - dc_reference)
        assert np.all(dc_error <= 1e-3 * np.maximum(1.0, np.abs(dc_reference)))
        result = dict(stage=stage, checked_complex_values=16777216,
                      max_abs=max_abs, max_scaled=max_scaled,
                      parseval_relative=energy_relative, dc_max_abs=float(dc_error.max()))
        stats.append(result)
        print("independent full stage PASS", json.dumps(result), file=sys.stderr, flush=True)
        del expected
    # Separate complete 3-D operation, not just local stage interpretation.
    complete = np.fft.fftn(fields["x"])
    max_final = 0.0
    for plane in range(256):
        error = np.abs(fields["y"][plane] - complete[plane])
        assert np.all(error <= 1e-3 * np.maximum(1.0, np.abs(complete[plane])))
        max_final = max(max_final, float(error.max()))
    checksum_identity = 16777216 * (fields["x"].flat[0].real + fields["x"].flat[0].imag)
    assert abs(sequential - checksum_identity) <= 1e-3 * max(1.0, abs(checksum_identity))
    twiddle = np.fromfile(directory / "twiddle.bin", dtype=np.complex128)
    assert twiddle.shape == (256,)
    order = np.array([0, 8, 4, 12, 1, 9, 5, 13, 2, 10, 6, 14, 3, 11, 7, 15])
    roots = np.exp(-2j * np.pi * np.arange(16)[:, None] * order[None, :] / 256)
    twiddle_error = float(np.max(np.abs(twiddle.reshape(16, 16) - roots)))
    assert twiddle_error < 1e-14
    print(json.dumps(dict(status="PASS", counts=metadata,
                         full_source_bitexact_doubles=100663296,
                         independent_stage_stats=stats, independent_complete_3d_max_abs=max_final,
                         original_sequential_checksum=sequential,
                         mathematical_checksum_identity=float(checksum_identity),
                         actual_twiddle_max_abs=twiddle_error, sha256=hashes,
                         numpy_version=np.__version__, source_tolerance="none; checksum only",
                         independent_tolerance="runbook default abs<=1e-3*max(1,abs(expected)); exact source CPU comparison",
                         limits=["No GPU execution; source comparison is a mechanical host adapter of untouched original CUDA.",
                                 "Generic NumPy FFT is VALIDATION ONLY; production retains all generated butterflies and 100 physical repetitions."]), indent=2))


if __name__ == "__main__":
    assert len(sys.argv) == 3 and sys.argv[1] in ("cli", "standard")
    (cli if sys.argv[1] == "cli" else standard)(sys.argv[2])
