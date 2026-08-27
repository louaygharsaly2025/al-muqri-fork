"""Print the size and SHA-256 of each model file, ready to paste into
model_fetch.FILES.

Run this ONCE against the exact files you upload. Without the hashes the
downloader can only check size, and a 2.4 GB file that arrives subtly corrupt
is very hard to diagnose from the symptoms -- the app just judges badly.

    python tools/model_hashes.py
"""
import hashlib
import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

from model_fetch import FILES, CHUNK, human   # noqa: E402


def sha256(path):
    h = hashlib.sha256()
    size = os.path.getsize(path)
    read = 0
    with open(path, 'rb') as f:
        while True:
            b = f.read(CHUNK)
            if not b:
                break
            h.update(b)
            read += len(b)
            pct = 100.0 * read / size if size else 100
            sys.stdout.write(f"\r  hashing {os.path.basename(path)} {pct:5.1f}%")
            sys.stdout.flush()
    sys.stdout.write("\r" + " " * 60 + "\r")
    return h.hexdigest()


def main():
    rows = []
    for name in FILES:
        path = os.path.join(HERE, name)
        if not os.path.exists(path):
            print(f"  MISSING: {name}")
            continue
        size = os.path.getsize(path)
        rows.append((name, size, sha256(path)))
        print(f"  {name}  {human(size)}")

    if not rows:
        return
    print("\nPaste into model_fetch.py:\n")
    print("FILES = {")
    width = max(len(n) for n, _s, _h in rows) + 3
    for name, size, digest in rows:
        key = f"'{name}':".ljust(width)
        print(f"    {key}({size:_}, '{digest}'),")
    print("}")


if __name__ == '__main__':
    main()
