#!/bin/bash
# Build the Linux AppImage for AL-MUQRI (المقرئ).
#
#   bash build_appimage.sh          ->  dist/Al-Muqri-x86_64.AppImage  (~80 MB)
#
# Run this ON LINUX. PyInstaller cannot cross-compile, so a Windows machine
# cannot produce this file -- WSL is enough, which is how it was first built.
#
# The 2.4 GB model is NOT inside the AppImage. It is downloaded once on the
# first run that needs it (model_fetch.py), into the user's data directory.
#
# WHY AppRun IS NOT JUST "exec the binary"
# ----------------------------------------
# An AppImage is mounted READ-ONLY, but this app writes next to its binary --
# the downloaded model, cached reciter audio. So AppRun runs the app from
# ~/.local/share/al-muqri instead, symlinking the read-only payload in and
# letting the writes land in a directory the user owns. Without that, the
# first run fails trying to write 2.4 GB onto a read-only mount.
set -e

SRC="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
W="${BUILD_DIR:-$HOME/almuqri-build}"
A="$W/AlMuqri.AppDir"
TOOL="$W/appimagetool"

echo "==> staging sources into $W"
rm -rf "$W"; mkdir -p "$W/mobile/www"
cd "$SRC"
cp app.py judging.py muaalem_onnx.py mushaf.py word_map.py model_fetch.py \
   serve_local.py run.py index.html page_layout_full.json muaalem_fbank.npz \
   al-muqri.spec "$W/"
[ -f page_layout.json ] && cp page_layout.json "$W/"
# All three are needed at runtime: the vocab, the corpus that "recite anywhere"
# searches, and the reciter list. Each has shipped missing at least once.
cp mobile/www/phoneme_vocab.json mobile/www/quran_targets.json \
   mobile/www/reciters.json "$W/mobile/www/"
cp -r fonts "$W/fonts"

echo "==> PyInstaller"
cd "$W"
python3 -m PyInstaller al-muqri.spec --noconfirm --distpath dist --workpath build

echo "==> laying out the AppDir"
rm -rf "$A"
mkdir -p "$A/usr/bin" "$A/usr/share/applications" \
         "$A/usr/share/icons/hicolor/256x256/apps"
cp -r "$W/dist/al-muqri/." "$A/usr/bin/"
# Data files live beside the binary, exactly as on Windows.
cp "$W"/index.html "$W"/page_layout*.json "$W"/muaalem_fbank.npz "$A/usr/bin/"
mkdir -p "$A/usr/bin/mobile/www"
cp "$W"/mobile/www/*.json "$A/usr/bin/mobile/www/"
cp -r "$W/fonts" "$A/usr/bin/fonts"
# Never ship the model inside the image -- it is fetched on first run.
rm -f "$A/usr/bin/muaalem.fp32.onnx" "$A/usr/bin/muaalem.fp32.onnx.data" \
      "$A/usr/bin"/*.part

cat > "$A/al-muqri.desktop" <<'DESKTOP'
[Desktop Entry]
Type=Application
Name=Al-Muqri
Comment=Qur'an recitation feedback, word by word, on your own machine
Exec=al-muqri
Icon=al-muqri
Categories=Education;
Terminal=true
DESKTOP
cp "$A/al-muqri.desktop" "$A/usr/share/applications/"

if [ -f "$SRC/mobile/store/play-icon-512.png" ]; then
  cp "$SRC/mobile/store/play-icon-512.png" "$A/al-muqri.png"
  cp "$A/al-muqri.png" "$A/usr/share/icons/hicolor/256x256/apps/"
fi

cat > "$A/AppRun" <<'APPRUN'
#!/bin/bash
# The AppImage mount is read-only and this app writes beside its binary (the
# downloaded model, cached audio). Run from a writable directory instead and
# symlink the read-only payload in.
HERE="$(dirname "$(readlink -f "${0}")")"
DATA="${XDG_DATA_HOME:-$HOME/.local/share}/al-muqri"
mkdir -p "$DATA"
for f in index.html page_layout_full.json page_layout.json muaalem_fbank.npz \
         fonts mobile _internal al-muqri; do
  [ -e "$DATA/$f" ] || ln -sfn "$HERE/usr/bin/$f" "$DATA/$f"
done
cd "$DATA"
exec ./al-muqri "$@"
APPRUN
chmod +x "$A/AppRun"

echo "==> appimagetool"
if [ ! -x "$TOOL" ]; then
  wget -q -O "$TOOL" \
    https://github.com/AppImage/AppImageKit/releases/download/continuous/appimagetool-x86_64.AppImage
  chmod +x "$TOOL"
fi
cd "$W"
# --appimage-extract because FUSE is unavailable under WSL; the extracted
# AppRun does the same job.
if [ ! -d "$W/squashfs-root" ]; then "$TOOL" --appimage-extract >/dev/null; fi
ARCH=x86_64 ./squashfs-root/AppRun "$A" "$W/Al-Muqri-x86_64.AppImage"

mkdir -p "$SRC/dist"
cp "$W/Al-Muqri-x86_64.AppImage" "$SRC/dist/"
echo
echo "==> dist/Al-Muqri-x86_64.AppImage  ($(du -h "$SRC/dist/Al-Muqri-x86_64.AppImage" | cut -f1))"
