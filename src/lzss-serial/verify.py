"""Independent byte-exact oracle; synthetic cases are verification-only."""
import pathlib
import random
import struct
import subprocess
import sys
import tempfile

root = pathlib.Path(__file__).resolve().parent
with tempfile.TemporaryDirectory(prefix="lzss-serial-check-") as work:
    work = pathlib.Path(work)
    oracle = work / "oracle"
    subprocess.run(["g++", "-std=c++17", "-O2", "-Wall", "-Wextra",
                    str(root / "oracle.cpp"), "-o", str(oracle)], check=True)
    rng = random.Random(731)
    cases = []
    for n in [1, 7, 31, 32, 33, 127, 511, 512, 513, 1025]:
        cases.extend([[0] * n, list(range(n)),
                      [rng.getrandbits(32) for _ in range(n)],
                      [rng.randrange(8) for _ in range(n)],
                      [i % 17 for i in range(n)]])
    cases.append([0x7fc00001, 0x80000000, 0, 0x7f800000] * 257)
    paths = []
    for i, words in enumerate(cases):
        path = work / f"case-{i}.bin"
        path.write_bytes(struct.pack("=" + "I" * len(words), *words))
        paths.append(path)
    if "--smoke" not in sys.argv:
        paths.append(root / "QCLOUDf48.bin.f32.errctrl.1e-3")
    for path in paths:
        artifact = work / "encoded.bin"
        result = subprocess.run([str(root / "main"), "-i", str(path), "-n", "2",
                                 "--dump", str(artifact)], capture_output=True, text=True, check=True)
        if "verification failed" in result.stdout:
            raise RuntimeError(result.stdout)
        sizes = struct.unpack("=4I", artifact.read_bytes()[:16])
        expected_ratio = path.stat().st_size / (4 * (sizes[0] + sizes[1]) + sizes[2] + sizes[3])
        ratio_line = next(line for line in result.stdout.splitlines()
                          if line.startswith("compression ratio: "))
        actual_ratio = float(ratio_line.split(": ")[1])
        assert abs(actual_ratio - expected_ratio) <= 1e-3 * max(1, abs(expected_ratio))
        subprocess.run([str(oracle), str(path), str(artifact)], check=True)
    # Invalid/undefined source inputs must fail cleanly.
    for content in [b"", b"x", b"xyz"]:
        path = work / "invalid.bin"
        path.write_bytes(content)
        assert subprocess.run([str(root / "main"), "-i", str(path)],
                              capture_output=True).returncode != 0
    assert subprocess.run([str(root / "main"), "-i", str(paths[0]), "-n", "0"],
                          capture_output=True).returncode != 0
    assert subprocess.run([str(root / "main"), "-i", str(work / "missing")],
                          capture_output=True).returncode != 0
    print(f"PASS {len(paths)} exact oracle cases and 5 invalid-input checks")
