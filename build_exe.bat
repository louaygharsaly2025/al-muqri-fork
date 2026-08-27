@echo off
setlocal
REM ============================================================
REM  Build AL-MUQRI (المقرئ) as a portable Windows folder.
REM  Run this INSIDE the quran_teacher conda env.
REM
REM  No torch decision to make any more: inference runs through ONNX
REM  Runtime, so the bundle carries onnxruntime instead of the whole
REM  machine-learning stack. Export the model ONCE first:
REM      python tools\export_fp32_dynamic.py
REM  and it ships with the app - no first-run download.
REM ============================================================

call conda activate quran_teacher

if not exist muaalem.fp32.onnx (
  echo.
  echo MODEL MISSING: muaalem.fp32.onnx
  echo Build it once ^(needs torch + quran-muaalem^):
  echo     python tools\export_fp32_dynamic.py
  goto :err
)

echo Installing PyInstaller...
pip install --quiet pyinstaller || goto :err

echo.
echo Building... (several minutes; needs several GB of free disk)
pyinstaller al-muqri.spec --noconfirm || goto :err

set DEST=dist\al-muqri
echo.
echo Copying runtime data next to the exe...
copy /Y index.html "%DEST%\" >nul
copy /Y page_layout_full.json "%DEST%\" >nul
if exist page_layout.json copy /Y page_layout.json "%DEST%\" >nul
echo   ...model (large - be patient)
REM The 2.4 GB model is deliberately NOT staged into the installer payload.
REM It is fetched on first run by model_fetch.py -- see MODEL_STAGE below to
REM build an offline bundle that carries it anyway.
if /I "%MODEL_STAGE%"=="1" (
  echo   staging model into the bundle ^(offline build^)
  copy /Y muaalem.fp32.onnx "%DEST%\" >nul
  if exist muaalem.fp32.onnx.data copy /Y muaalem.fp32.onnx.data "%DEST%\" >nul
)
copy /Y muaalem_fbank.npz "%DEST%\" >nul
echo   ...phoneme vocabulary
mkdir "%DEST%\mobile\www" 2>nul
copy /Y mobile\www\phoneme_vocab.json "%DEST%\mobile\www\" >nul
echo   ...fonts
xcopy /E /I /Y fonts "%DEST%\fonts\" >nul
echo   ...reference_audio (large - be patient)
xcopy /E /I /Y reference_audio "%DEST%\reference_audio\" >nul

echo.
echo ============================================================
echo  DONE.  Portable app folder:  %DEST%\
echo  Launch:  %DEST%\al-muqri.exe
echo  Fully offline - the model ships inside the folder.
echo ============================================================
pause
goto :eof

:err
echo.
echo BUILD FAILED — see the errors above.
pause
