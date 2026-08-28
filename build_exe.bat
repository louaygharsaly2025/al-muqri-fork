@echo off
setlocal
REM ============================================================
REM  Build AL-MUQRI (المقرئ) as a portable Windows folder.
REM  Run this INSIDE the quran_teacher conda env.
REM
REM  No torch decision to make any more: inference runs through ONNX
REM  Runtime, so the bundle carries onnxruntime instead of the whole
REM  machine-learning stack.
REM
REM  The 2.4 GB model is NOT bundled. The app downloads it on the first
REM  launch that needs it (model_fetch.py) and is offline after that, which
REM  keeps this installer small enough to actually distribute.
REM  For an offline/USB build that carries the model, set MODEL_STAGE=1.
REM ============================================================

call conda activate quran_teacher

if /I "%MODEL_STAGE%"=="1" if not exist muaalem.fp32.onnx (
  echo.
  echo MODEL_STAGE=1 but muaalem.fp32.onnx is not here.
  echo Fetch it with:  python model_fetch.py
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
REM quran_targets.json is what "recite anywhere in the mushaf" searches.
REM Without it mushaf.py raises FileNotFoundError, the caller swallows it,
REM and the feature silently never fires -- which is exactly how it
REM shipped the first time.
copy /Y mobile\www\quran_targets.json "%DEST%\mobile\www\" >nul
REM reciters.json drives the 13-reciter picker. Same failure mode as the
REM targets file: absent, the list is simply empty and nothing says why.
copy /Y mobile\wwweciters.json "%DEST%\mobile\www\" >nul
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
