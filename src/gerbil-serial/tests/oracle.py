#!/usr/bin/env python3
"""Independent literal-substring oracle; no minimizers or packed counting keys.

Accuracy is exact for integer counts. Standard checking partitions literal ASCII
k-mers by CRC32 purely to bound Python memory, then compares every output key.
The partition function is unrelated to Gerbil's ranked-minimizer distribution.
"""
import argparse
import bz2
from collections import Counter
import gzip
import hashlib
import os
from pathlib import Path
import random
import re
import struct
import subprocess
import tempfile
import zlib

COMPLEMENT = bytes.maketrans(b"ACGT", b"TGCA")


def windows(sequence, k, normalized=True):
    sequence = sequence.upper()
    for run in re.findall(b"[ACGT]+", sequence):
        reverse = run.translate(COMPLEMENT)[::-1]
        for i in range(len(run) - k + 1):
            word = run[i:i+k]
            if normalized:
                opposite = reverse[len(run)-i-k:len(run)-i]
                word = min(word, opposite)
            yield word


def binary_records(path, k):
    with open(path, "rb") as inp:
        while tag := inp.read(1):
            count = tag[0]
            if count == 255:
                raw = inp.read(4)
                assert len(raw) == 4, "truncated extended count"
                count = struct.unpack("<I", raw)[0]
                assert count >= 255, "noncanonical extended counter"
            raw = inp.read((k + 3) // 4)
            assert len(raw) == (k + 3) // 4, "truncated key"
            assert count > 0, "zero output count"
            if k % 4:
                assert raw[-1] & ((1 << (2 * (4-k%4))) - 1) == 0, "nonzero key padding"
            word = bytes(b"ACGT"[(raw[i//4] >> (6-2*(i%4))) & 3] for i in range(k))
            yield word, count


def decode(path, k, fasta=False):
    if fasta:
        lines = Path(path).read_bytes().splitlines()
        assert len(lines) % 2 == 0
        records = [(lines[i+1], int(lines[i][1:])) for i in range(0, len(lines), 2)]
    else:
        records = binary_records(path, k)
    result = {}
    for word, count in records:
        assert word not in result, f"duplicate output key {word!r}"
        result[word] = count
    return result


def command(binary, args, cwd, env=None, success=True):
    r = subprocess.run([str(binary), *map(str, args)], cwd=cwd, env=env,
                       capture_output=True, text=True, timeout=300)
    if success:
        assert r.returncode == 0, (args, r.stdout, r.stderr)
    else:
        assert r.returncode != 0, (args, r.stdout, r.stderr)
    return r


def smoke(binary):
    rng = random.Random(71817)
    sequences = [b"ACGTACGTACGT", b"TTTTTTTT", b"AAAAAAAA", b"acgtnACGTACGT",
                 b"GGGGGGGG", b"CCGGCCGG", b"ACG.NTACGTACGT", b"ACGT", b""]
    sequences += [b"".join(rng.choice([b"A", b"C", b"G", b"T", b"N"]) for _ in range(210)) for _ in range(40)]
    # Counter escape boundary and histogram overflow bin, plus long reads.
    sequences += [b"AAAAAAAA"] * 254 + [b"CCCCCCCC"] * 255 + [b"ACGTACGT"] * 512
    sequences += [b"ACGT" * 18000, b"TGCA" * 300, b"A" * 160]
    cases = 0
    with tempfile.TemporaryDirectory(prefix="smoke-", dir=binary.parent) as name:
        root = Path(name)
        ml = b"\n".join(sequences) + b"\n"
        (root / "reads.ml").write_bytes(ml)
        fasta = b"".join(b">read\n" + s[:len(s)//2] + b"\n" + s[len(s)//2:] + b"\n" for s in sequences)
        fastq = b"".join(b"@read\n" + s + b"\n+\n" + b"!" * len(s) + b"\n" for s in sequences)
        (root / "reads.fa").write_bytes(fasta)
        (root / "reads.fq.gz").write_bytes(gzip.compress(fastq))
        (root / "reads.fa.bz2").write_bytes(bz2.compress(fasta))
        (root / "reads_crlf.fq").write_bytes(fastq.replace(b"\n", b"\r\n"))
        for k in [8, 9, 15, 16, 28, 31, 32, 33, 63, 64, 65, 127, 128, 135]:
            for norm in [True, False]:
                expected = Counter(w for s in sequences for w in windows(s, k, norm))
                for fmt in ["gerbil", "fasta"]:
                    prefix = f"case{cases}-"
                    source = ["reads.ml", "reads.fa", "reads.fq.gz", "reads.fa.bz2", "reads_crlf.fq"][cases % 5]
                    args = ["-i", "-k", k, "-m", 5, "-f", 4, "-l", 1, "-o", fmt, "-x", "h"]
                    if not norm:
                        args += ["-d"]
                    result = command(binary, args + [source, prefix, "out"], root)
                    actual = decode(root / "out", k, fasta=fmt == "fasta")
                    assert actual == expected, (k, norm, fmt, len(actual), len(expected))
                    histogram = Counter(expected.values())
                    rows = (root / (prefix + "histogram.csv")).read_text().splitlines()
                    assert len(rows) == 513 and rows[0] == "counter; number of uk-mers"
                    for count in range(1, 512):
                        assert int(rows[count].split(";")[1]) == histogram[count]
                    assert int(rows[512].split(";")[1]) == sum(n for c, n in histogram.items() if c >= 512)
                    assert f"kmers (CPU)     : {sum(expected.values())}" in result.stdout
                    assert f"ukmers (CPU)    : {len(expected)}" in result.stdout
                    assert not list(root.glob(prefix + "temp*.bin"))
                    cases += 1
        # Force multi-pass external merging with a tiny sort buffer. Threshold
        # must be applied after combining chunks, not independently per chunk.
        expected = Counter(w for s in sequences for w in windows(s, 8))
        env = os.environ.copy(); env["GERBIL_SERIAL_SORT_BYTES"] = "3400"
        command(binary, ["-k", 8, "-m", 5, "-f", 2, "-l", 255, "reads.ml", "spill-", "spill.out"], root, env)
        assert decode(root / "spill.out", 8) == {w: c for w, c in expected.items() if c >= 255}
        assert not list(root.glob("spill-serial-sort-*"))
        cases += 1
        command(binary, ["-k", 8, "-m", 5, "-f", 4, "-x", 1, "reads.ml", "phase-"], root)
        assert (root / "phase-binStatFile.txt").exists()
        command(binary, ["-k", 8, "-m", 5, "-f", 4, "-l", 1, "-x", 2, "-x", "b", "phase-", "phase.out"], root)
        assert decode(root / "phase.out", 8) == expected
        assert len((root / "phase-binStatFile.txt").read_text().splitlines()) == 4
        cases += 1
        (root / "files.txt").write_text("reads.fa\nreads.fa.bz2\n")
        command(binary, ["-k", 8, "-m", 5, "-f", 2, "-l", 1, "files.txt", "list-", "list.out"], root)
        assert decode(root / "list.out", 8) == {w: 2*c for w, c in expected.items()}
        cases += 1
        directory = root / "inputs"; directory.mkdir()
        (directory / "one.ml").write_bytes(b"AAAAAAAA\n")
        (directory / "two.ml").write_bytes(b"TTTTTTTT\n")
        command(binary, ["-k", 8, "-m", 5, "-f", 2, "-l", 1, "inputs", "dir-", "dir.out"], root)
        assert decode(root / "dir.out", 8) == {b"AAAAAAAA": 2}
        cases += 1
        command(binary, ["-o", "none", "reads.ml", "none-", "absent.out"], root)
        assert not (root / "absent.out").exists()
        cases += 1
        command(binary, ["-k", 7, "reads.ml", "bad-", "bad.out"], root, success=False)
        command(binary, ["-k"], root, success=False)
        (root / "bad.fq").write_bytes(b"@bad\nACGTACGT\n+\n!!\n")
        command(binary, ["bad.fq", "bad-", "bad.out"], root, success=False)
        (root / "bad.fq.gz").write_bytes(gzip.compress(fastq)[:-8])
        command(binary, ["bad.fq.gz", "badgzip-", "bad.out"], root, success=False)
        cases += 4
        # Check exact counter escape boundaries independently of mixed fixtures.
        golden = b"AAAAAAAA\n" * 254 + b"CCCCCCCC\n" * 255 + b"ACGTACGT\n" * 512
        (root / "golden.ml").write_bytes(golden)
        command(binary, ["-k", 8, "-m", 5, "-f", 2, "-l", 1, "-d", "golden.ml", "gold-", "gold.out"], root)
        assert decode(root / "gold.out", 8) == {b"AAAAAAAA": 254, b"CCCCCCCC": 255, b"ACGTACGT": 512}
        encoded = (root / "gold.out").read_bytes()
        assert len(encoded) == 17  # one short record (3 B), two extended (7 B)
        assert b"\xff\xff\x00\x00\x00\x55\x55" in encoded  # CCCCCCCC=255
        assert b"\xff\x00\x02\x00\x00\x1b\x1b" in encoded  # ACGTACGT=512
        cases += 1
        original = (root / "reads.ml").read_bytes()
        command(binary, ["reads.ml", "alias-", "reads.ml"], root, success=False)
        assert (root / "reads.ml").read_bytes() == original
        command(binary, ["reads.ml", "alias-", "alias-temp0.bin"], root, success=False)
        (root / "mixed.txt").write_text("reads.ml\nreads.fa\n")
        command(binary, ["mixed.txt", "mixed-", "mixed.out"], root, success=False)
        cases += 3
    print(f"SMOKE PASS: {cases} cases; exact counts, k=8..135 boundary cases, normalization, formats, phases, spill merge, histogram, input/error contracts")


def standard(binary, dataset, output):
    from fetch_dataset import validate
    validate(dataset)
    # CRC32 partitions only the oracle's raw ASCII records; production code does
    # not use CRC32 or these files. Every input window and output record is checked.
    with tempfile.TemporaryDirectory(prefix="oracle-", dir=binary.parent) as name:
        root = Path(name)
        refs = [open(root / f"ref{i}", "wb") for i in range(128)]
        total = reads = 0
        with gzip.open(dataset, "rb") as inp:
            while header := inp.readline():
                sequence = inp.readline().rstrip(b"\r\n")
                plus = inp.readline(); quality = inp.readline().rstrip(b"\r\n")
                assert header.startswith(b"@") and plus.startswith(b"+") and len(sequence) == len(quality)
                reads += 1
                for word in windows(sequence, 28):
                    refs[zlib.crc32(word) % 128].write(word)
                    total += 1
        for stream in refs:
            stream.close()
        actuals = [open(root / f"actual{i}", "wb") for i in range(128)]
        output_records = 0
        for word, count in binary_records(output, 28):
            actuals[zlib.crc32(word) % 128].write(word + struct.pack("<I", count))
            output_records += 1
        for stream in actuals:
            stream.close()
        unique = below = compared = 0
        digest = hashlib.sha256()
        for i in range(128):
            raw = (root / f"ref{i}").read_bytes()
            assert len(raw) % 28 == 0
            counts = Counter(raw[j:j+28] for j in range(0, len(raw), 28))
            unique += len(counts)
            below += sum(c < 3 for c in counts.values())
            expected = {w: c for w, c in counts.items() if c >= 3}
            del counts, raw
            raw = (root / f"actual{i}").read_bytes()
            assert len(raw) % 32 == 0
            actual = {}
            for j in range(0, len(raw), 32):
                word = raw[j:j+28]; count = struct.unpack_from("<I", raw, j+28)[0]
                assert word not in actual, "duplicate standard output key"
                actual[word] = count
            assert expected == actual, f"standard mismatch in independent CRC bucket {i}"
            compared += len(expected)
            for word, count in sorted(expected.items()):
                digest.update(word + struct.pack("<I", count))
        assert compared == output_records
    print(f"STANDARD ACCURACY PASS: reads={reads} occurrences={total} unique={unique} below_threshold={below} compared_records={compared} mismatches=0 tolerance=exact")
    print(f"Canonical CRC-bucket/sorted-record SHA256: {digest.hexdigest()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--standard", action="store_true")
    parser.add_argument("binary", type=Path)
    parser.add_argument("dataset", type=Path, nargs="?")
    parser.add_argument("output", type=Path, nargs="?")
    args = parser.parse_args()
    if args.smoke:
        smoke(args.binary.resolve())
    elif args.standard:
        standard(args.binary.resolve(), args.dataset.resolve(), args.output.resolve())
    else:
        parser.error("select --smoke or --standard")
