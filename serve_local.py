"""
AL-MUQRI (المقرئ) — launcher for the packaged Windows build.

This used to start the quran-muaalem engine in the main thread and wait for it
on port 8000 before showing the UI, which is why the frozen build needed the
whole PyTorch stack and downloaded weights on first run.

The model now runs inside the Flask app through ONNX Runtime
(muaalem_onnx.py), so there is no engine to spawn, no port to wait for, and
nothing to download. This just starts the UI.

Dev use:   python serve_local.py
Frozen:    al-muqri.exe   (built from this file — see al-muqri.spec)
"""

import os
import sys
import threading
import time
import webbrowser
import multiprocessing

# Windows consoles default to cp1252 and choke on Arabic — force UTF-8.
try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass


def _base_dir():
    """Folder that holds index.html / the model / reference_audio / fonts.
    Next to the .exe when frozen, else this file's folder."""
    if getattr(sys, "frozen", False):
        return os.path.dirname(sys.executable)
    return os.path.dirname(os.path.abspath(__file__))


def _open_browser_when_up(url, delay=2.0):
    time.sleep(delay)
    try:
        webbrowser.open(url)
    except Exception:
        pass


def main():
    base = _base_dir()
    os.chdir(base)

    os.environ.setdefault("HOST", "127.0.0.1")
    os.environ.setdefault("VERBOSE", "0")
    os.environ.setdefault("UI_PORT", "7070")

    host = os.environ["HOST"]
    port = int(os.environ["UI_PORT"])
    url = f"http://127.0.0.1:{port}"

    print("=" * 60, flush=True)
    print("  AL-MUQRI", flush=True)
    print("=" * 60, flush=True)

    # Fail loudly and usefully if the model file was not copied next to the
    # exe. Silently starting and then reporting "not ready" in the browser
    # tells the user nothing about what to do.
    model = os.path.join(base, "muaalem.fp32.onnx")
    if not os.path.exists(model):
        print(f"  MODEL NOT FOUND: {model}", flush=True)
        print("  The build should have copied it here (build_exe.bat).",
              flush=True)
        input("\n  Press Enter to close...")
        return 1

    print("  loading the recitation model...", flush=True)
    try:
        import muaalem_onnx
        muaalem_onnx.load()
    except Exception as exc:
        print(f"  FAILED TO LOAD THE MODEL: {exc}", flush=True)
        import traceback
        traceback.print_exc()
        input("\n  Press Enter to close...")
        return 1

    print(f"  READY  ->  {url}", flush=True)
    print("  Close this window to stop.", flush=True)

    threading.Thread(target=_open_browser_when_up, args=(url,),
                     daemon=True).start()

    from app import app
    # Werkzeug dev server; fine for a local single-user app.
    app.run(host=host, port=port, threaded=True, use_reloader=False)
    return 0


if __name__ == "__main__":
    multiprocessing.freeze_support()   # REQUIRED for frozen multiprocessing
    sys.exit(main())
