#!/usr/bin/env python3
"""Extract a distinct 8x8 smoke crop from the exact public standard TIFFs.

This script does not generate synthetic NDVI or replace the standard data.
It uses a separate struct-based TIFF implementation from Raster.h.
"""
from pathlib import Path
import struct
import sys

ROOT = Path(__file__).resolve().parent

def crop(source, destination):
    with source.open('rb') as f:
        header = f.read(8)
        assert header[:4] == b'II*\0'
        directory = struct.unpack('<I', header[4:])[0]
        f.seek(directory)
        count = struct.unpack('<H', f.read(2))[0]
        entries = [struct.unpack('<HHII', f.read(12)) for _ in range(count)]
        tags = {}
        for tag, typ, n, value in entries:
            if typ not in (3, 4):
                continue
            fmt = 'H' if typ == 3 else 'I'
            size = struct.calcsize(fmt) * n
            if size <= 4:
                data = struct.pack('<I', value)[:size]
            else:
                f.seek(value)
                data = f.read(size)
            tags[tag] = struct.unpack('<' + fmt*n, data)
        width, height, bands, bits = (tags[t][0] for t in (256, 257, 277, 258))
        assert (width, height, bands) == (1200, 1200, 23)
        assert tags[259][0] == tags[278][0] == tags[284][0] == 1
        payload = bytearray()
        for row in range(500, 508):
            offset = tags[273][row] + 500*bands*(bits//8)
            f.seek(offset)
            payload.extend(f.read(8*bands*(bits//8)))
    # All samples in a TIFF tag have the same size; put arrays outside IFD.
    fields = [(256, 4, [8]), (257, 4, [8]), (258, 3, [bits]*bands),
              (259, 3, [1]), (262, 3, [1]), (273, 4, [0]),
              (277, 3, [bands]), (278, 4, [8]), (279, 4, [len(payload)]),
              (284, 3, [1]), (339, 3, [2 if bits == 16 else 1]*bands)]
    position = 8 + 2 + 12*len(fields) + 4
    external = bytearray()
    packed = []
    for tag, typ, values in fields:
        data = struct.pack('<'+('H' if typ == 3 else 'I')*len(values), *values)
        if len(data) > 4:
            value = position + len(external)
            external.extend(data)
        else:
            value = struct.unpack('<I', data.ljust(4, b'\0'))[0]
        packed.append([tag, typ, len(values), value])
    for entry in packed:
        if entry[0] == 273:
            entry[3] = position + len(external)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open('wb') as f:
        f.write(b'II*\0'+struct.pack('<I', 8))
        f.write(struct.pack('<H', len(fields)))
        for entry in packed:
            f.write(struct.pack('<HHII', *entry))
        f.write(struct.pack('<I', 0))
        f.write(external)
        f.write(payload)
    print(source.name, 'exact crop bytes', len(payload))

def main():
    destination = Path(sys.argv[1]).resolve()
    for year in range(2001, 2019):
        for folder, prefix in [('NDVI', 'NDVI_test_'), ('Reliability', 'Reliability_test_')]:
            name = prefix + str(year)
            crop(ROOT/'TestData'/folder/name, destination/'TestData'/folder/name)
    original = (ROOT/'example.txt').read_text()
    original = original.replace('./TestData/', str(destination/'TestData')+'/')
    (destination/'smoke.txt').write_text(original)

if __name__ == '__main__':
    main()
