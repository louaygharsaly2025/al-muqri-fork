"""Syntax-check the JavaScript inside an HTML file, without a browser.

Both UIs keep their logic in inline <script> blocks, so a stray bracket takes
the whole page down with nothing but a blank screen to show for it. This pulls
each block out and runs `node --check` over it.

    python tools/check_html_js.py                # both index.html files
    python tools/check_html_js.py index.html
"""
import os
import re
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT = [os.path.join(ROOT, 'index.html'),
           os.path.join(ROOT, 'mobile', 'www', 'index.html')]

BLOCK = re.compile(r'<script\b([^>]*)>(.*?)</script>', re.S | re.I)


def check(path):
    src = open(path, encoding='utf-8').read()
    bad = 0
    for n, m in enumerate(BLOCK.finditer(src), 1):
        attrs, body = m.group(1), m.group(2)
        if 'src=' in attrs.lower() or not body.strip():
            continue
        is_module = 'module' in attrs.lower()
        line = src.count('\n', 0, m.start(2)) + 1
        # keep the original line numbers so node's error points at the file
        with tempfile.NamedTemporaryFile('w', suffix='.js', delete=False,
                                         encoding='utf-8') as f:
            f.write('\n' * (line - 1) + body)
            tmp = f.name
        cmd = ['node', '--check'] + (['--input-type=module'] if is_module else [])
        p = subprocess.run(cmd + [tmp], stdout=subprocess.PIPE,
                           stderr=subprocess.PIPE)
        os.unlink(tmp)
        if p.returncode == 0:
            print(f"  OK    block {n} (line {line})")
        else:
            bad += 1
            err = p.stderr.decode('utf-8', 'replace').replace(tmp, path)
            print(f"  FAIL  block {n} (line {line})")
            print('        ' + '\n        '.join(err.strip().splitlines()[:8]))
    return bad


def main():
    targets = sys.argv[1:] or DEFAULT
    total = 0
    for t in targets:
        t = t if os.path.isabs(t) else os.path.join(ROOT, t)
        print(os.path.relpath(t, ROOT))
        total += check(t)
    print()
    print('  syntax OK' if not total else f'  {total} block(s) FAILED')
    return 1 if total else 0


if __name__ == '__main__':
    sys.exit(main())
