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

    # The model is not shipped with the app -- it is 2.4 GB. On the first
    # run it is fetched here, in the console, where a progress bar can
    # actually be seen. This used to abort with "MODEL NOT FOUND" and tell
    # the user the build was broken: true while the model shipped inside
    # the installer, wrong once it moved out. Nothing is missing -- it just
    # has not arrived yet.
    model = os.path.join(base, "muaalem.fp32.onnx")
    try:
        import model_fetch
        _incomplete = bool(model_fetch.missing(base))
    except Exception:
        _incomplete = not os.path.exists(model)
    if _incomplete:
        try:
            import model_fetch
            need = model_fetch.missing(base)
            size = model_fetch.human(model_fetch.total_bytes(need))
            print(f"  First run: downloading the recitation model ({size}).",
                  flush=True)
            print("  This happens once; the app is offline afterwards.\n",
                  flush=True)
            last = [-1.0]

            def show(done, total, phase):
                pct = 100.0 * done / total if total else 0
                if pct - last[0] >= 0.5 or done >= total:
                    last[0] = pct
                    bar = int(pct / 2)
                    print("\r  [%s%s] %5.1f%%  %s / %s  %s   "
                          % ("#" * bar, "." * (50 - bar), pct,
                             model_fetch.human(done),
                             model_fetch.human(total), phase),
                          end="", flush=True)

            model_fetch.ensure(base, show)
            print("\n", flush=True)
        except Exception as exc:
            print(f"\n  COULD NOT DOWNLOAD THE MODEL: {exc}", flush=True)
            print("  Check your connection and start the app again.",
                  flush=True)
            print("  Or fetch it manually:  python model_fetch.py",
                  flush=True)
            input("\n  Press Enter to close...")
            return 1

    # "Recite anywhere in the mushaf" searches quran_targets.json. If the
    # build did not stage it, the feature disables itself silently -- say
    # so here rather than let the user discover it by reciting and
    # watching nothing happen.
    try:
        import mushaf
        if not mushaf.available():
            print("  NOTE: mobile/www/quran_targets.json is missing, so\n"
                  "        reciting from elsewhere in the mushaf will not\n"
                  "        jump to that page. Everything else works.",
                  flush=True)
    except Exception:
        pass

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
