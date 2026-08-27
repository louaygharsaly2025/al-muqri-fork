"""First-run download of the pronunciation model.

WHY THIS EXISTS
---------------
The fp32 model is 2.4 GB across two files (`muaalem.fp32.onnx` holds the graph,
`muaalem.fp32.onnx.data` holds the weights -- ONNX splits any model over 2 GB
because protobuf cannot address more than that in one file). Shipping that
inside the installer would mean handing every user a 2.5 GB download before
they can see whether they want the app, and it does not fit GitHub's 2 GB
per-release-asset limit either.

So the installer carries the app and nothing else, and the weights are fetched
once, on the first launch that needs them. After that the app is fully offline
forever -- which is the whole point of Al-Muqri and must not be quietly lost by
moving the model to a server.

WHAT IT GUARANTEES
------------------
* Downloads to a .part file and renames only on success, so an interrupted
  download can never leave a half-written model that fails strangely later.
* Verifies SHA-256 before the rename when a checksum is known. A truncated or
  corrupted 2.4 GB file is otherwise very hard to diagnose from the symptoms.
* Resumes with an HTTP Range request when the server allows it, because a
  failure at 90% of 2.4 GB should not cost the whole download.
* Reports progress through a callback, so the caller decides how to show it.
"""
import hashlib
import os
import shutil
import tempfile

import requests

# Where the weights are published. HuggingFace rather than GitHub Releases:
# the .data file is 2.4 GB and a release asset is capped at 2 GB, and HF is
# built for weights -- free, CDN-backed, no bandwidth ceiling.
BASE_URL = os.getenv(
    'MUAALEM_MODEL_URL',
    'https://huggingface.co/ahmedkhalaf123/al-muqri-model/resolve/main')

# filename -> (exact bytes, sha256). Regenerate with tools/model_hashes.py if
# the model is ever re-exported -- a stale hash here rejects a GOOD download.
FILES = {
    'muaalem.fp32.onnx':
        (5_109_417,
         '0eef2874abef778f68f37f9040c97ca941fdb4988ec1480dc1916b80e293ca50'),
    'muaalem.fp32.onnx.data':
        (2_423_062_528,
         'e3a57c01067fc8cf31b016ca3297f7d8a1605d771584ebbdf9d340f459b3cdf3'),
}

CHUNK = 1 << 20          # 1 MB


def missing(app_dir, files=None):
    """Which model files are absent or the wrong size."""
    out = []
    for name, (size, _sha) in (files or FILES).items():
        path = os.path.join(app_dir, name)
        if not os.path.exists(path):
            out.append(name)
        elif size and os.path.getsize(path) != size:
            # A wrong size is a failed earlier download, not a variant build.
            out.append(name)
    return out


def total_bytes(names, files=None):
    src = files or FILES
    return sum(src.get(n, (0, None))[0] for n in names)


def _sha256(path, on_progress=None, done_before=0, grand_total=0):
    h = hashlib.sha256()
    read = 0
    with open(path, 'rb') as f:
        while True:
            block = f.read(CHUNK)
            if not block:
                break
            h.update(block)
            read += len(block)
            if on_progress and grand_total:
                on_progress(done_before + read, grand_total, 'verifying')
    return h.hexdigest()


def fetch_one(name, app_dir, expect_size=None, expect_sha=None,
              on_progress=None, done_before=0, grand_total=0):
    """Download one file into app_dir. Returns the final path.

    Downloads to `<name>.part` and renames only after the size and, when known,
    the checksum agree -- so a killed download never leaves something that
    looks like a model but is not one.
    """
    final = os.path.join(app_dir, name)
    part = final + '.part'
    url = f"{BASE_URL}/{name}"

    have = os.path.getsize(part) if os.path.exists(part) else 0
    headers = {'Range': f'bytes={have}-'} if have else {}

    with requests.get(url, headers=headers, stream=True, timeout=60) as r:
        if have and r.status_code == 200:
            # Server ignored the range: start over rather than append and
            # silently produce a corrupt file.
            have = 0
        elif have and r.status_code != 206:
            r.raise_for_status()
        else:
            r.raise_for_status()

        mode = 'ab' if have else 'wb'
        got = have
        with open(part, mode) as f:
            for block in r.iter_content(CHUNK):
                if not block:
                    continue
                f.write(block)
                got += len(block)
                if on_progress:
                    on_progress(done_before + got, grand_total or got,
                                'downloading')

    if expect_size and os.path.getsize(part) != expect_size:
        os.remove(part)
        raise RuntimeError(
            f"{name}: expected {expect_size} bytes, got "
            f"{os.path.getsize(part) if os.path.exists(part) else 0}")

    if expect_sha:
        actual = _sha256(part, on_progress, done_before, grand_total)
        if actual.lower() != expect_sha.lower():
            os.remove(part)
            raise RuntimeError(f"{name}: checksum mismatch -- download corrupt")

    os.replace(part, final)
    return final


def ensure(app_dir, on_progress=None, files=None):
    """Make sure every model file is present. Downloads what is missing.

    on_progress(done_bytes, total_bytes, phase) is called as it goes; phase is
    'downloading' or 'verifying'.
    """
    src = files or FILES
    need = missing(app_dir, src)
    if not need:
        return False                      # nothing to do

    free = shutil.disk_usage(app_dir).free
    want = total_bytes(need, src)
    if free < want * 1.1:
        raise RuntimeError(
            f"not enough disk space: need about {want // (1 << 20)} MB, "
            f"{free // (1 << 20)} MB free")

    grand = want
    done = 0
    for name in need:
        size, sha = src[name]
        fetch_one(name, app_dir, size, sha, on_progress, done, grand)
        done += size or 0
    return True


def human(n):
    for unit in ('B', 'KB', 'MB', 'GB'):
        if n < 1024 or unit == 'GB':
            return f"{n:.0f} {unit}" if unit == 'B' else f"{n:.1f} {unit}"
        n /= 1024.0


if __name__ == '__main__':
    # Standalone: python model_fetch.py  -- useful for pre-seeding a machine.
    import sys
    here = os.path.dirname(os.path.abspath(__file__))
    last = [0]

    def show(done, total, phase):
        pct = 100.0 * done / total if total else 0
        if pct - last[0] >= 0.5 or done >= total:
            last[0] = pct
            sys.stdout.write(f"\r  {phase} {pct:5.1f}%  "
                             f"{human(done)} / {human(total)}   ")
            sys.stdout.flush()

    print(f"model directory: {here}")
    todo = missing(here)
    if not todo:
        print("  all model files already present")
    else:
        print(f"  fetching: {', '.join(todo)}")
        ensure(here, show)
        print("\n  done")
