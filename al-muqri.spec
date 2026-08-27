# -*- mode: python ; coding: utf-8 -*-
# PyInstaller spec for AL-MUQRI (المقرئ) — builds a portable "onedir" folder.
#
#   Build:  pyinstaller al-muqri.spec --noconfirm
#   (or just run build_exe.bat, which also copies the runtime data.)
#
# Data files (index.html, reference_audio, layout JSON, fonts) are NOT frozen
# inside the bundle — build_exe.bat copies them NEXT TO the .exe, and app.py
# reads them from there (it is frozen-aware).

from PyInstaller.utils.hooks import collect_all, collect_submodules

datas, binaries, hiddenimports = [], [], []

# Packages that ship data files / lazy imports PyInstaller can't see on its own.
#
# This list used to include torch, transformers, litserve, fastapi, uvicorn,
# librosa, scipy, sklearn, numba and llvmlite, because inference ran in a
# separate quran-muaalem-engine process. It produced a 2.13 GB archive that
# STILL had to download ~2.4 GB of weights from Hugging Face on first run.
#
# Inference now runs in-process through ONNX Runtime (muaalem_onnx.py), which
# needs only onnxruntime and numpy, and the model ships as a plain file. None
# of the machine-learning stack belongs in the bundle any more.
_collect = [
    "quran_transcript",
    "onnxruntime",
]
for pkg in _collect:
    try:
        d, b, h = collect_all(pkg)
        datas += d
        binaries += b
        hiddenimports += h
    except Exception as e:
        print(f"[spec] skip {pkg}: {e}")

hiddenimports += collect_submodules("quran_transcript")

# model_fetch is imported lazily INSIDE muaalem_onnx.load(), so the
# analyser never sees it. Without this the frozen app cannot download
# its own weights and dies with "model not found" on a clean machine --
# which is every machine, since the weights are no longer shipped.
hiddenimports += ["model_fetch", "muaalem_onnx", "judging", "mushaf",
                  "word_map", "app"]

a = Analysis(
    ["serve_local.py"],
    pathex=[],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    # Named explicitly so a stray transitive import cannot drag the whole
    # machine-learning stack back into a bundle that no longer needs it.
    excludes=["tkinter", "matplotlib", "gradio", "IPython", "notebook",
              "torch", "torchaudio", "torchvision", "transformers",
              "quran_muaalem", "litserve", "fastapi", "starlette", "uvicorn",
              "librosa", "numba", "llvmlite", "sklearn", "scipy",
              "huggingface_hub", "safetensors", "tokenizers"],
    noarchive=False,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="al-muqri",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=True,          # keep a console so users see progress / errors
    disable_windowed_traceback=False,
    icon=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    name="al-muqri",
)
