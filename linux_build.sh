#!/usr/bin/env bash
# Build Gel Blot Analyzer for Linux (Debian / Ubuntu and other glibc distributions).
#
#   ./linux_build.sh               build + package  ->  dist/*.deb and dist/*.tar.gz
#   ./linux_build.sh --no-apt      skip installing the system packages (already installed)
#
# Uses the same files as the other builds, unchanged: Gel_blot_analyzer.py, the gba_*.py
# modules, build_windows.spec (PyInstaller ignores its Windows-only icon and version info on
# Linux), requirements.txt, Icon.png and user_guide.zip.
#
# The libraries are installed at exactly the versions the macOS release build uses (Python
# 3.9 included), so the Linux app measures bands with the same code and libraries.
# The newest versions are NOT used on purpose: Pillow 13 rejects Image.fromarray(..., mode=...)
# and the analysis image can then no longer be converted to grayscale.
#
# Needs: a 64-bit Linux with glibc 2.39 or newer on ARM (Debian 13, Ubuntu 24.04) or 2.34 or
# newer on x86-64 (Debian 12, Ubuntu 22.04), internet access, and sudo for the system packages.
set -euo pipefail

PROJ="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORK="${GBA_BUILD_DIR:-$HOME/.cache/gba-linux-build}"
NAME="gel-blot-analyzer"
APP_TITLE="Gel Blot Analyzer"
VERSION=$(sed -n 's/^APP_VERSION *= *["'\'']\([^"'\'']*\)["'\''].*/\1/p' "$PROJ/Gel_blot_analyzer.py" | head -1)
[ -n "$VERSION" ] || { echo "APP_VERSION not found in Gel_blot_analyzer.py"; exit 1; }
[ "$(uname -s)" = "Linux" ] || { echo "Run this on Linux."; exit 1; }
DEB_ARCH=$(dpkg --print-architecture 2>/dev/null || true)
case "$(uname -m)" in
    x86_64)  TAR_ARCH=x86_64;  DEB_ARCH=${DEB_ARCH:-amd64} ;;
    aarch64) TAR_ARCH=aarch64; DEB_ARCH=${DEB_ARCH:-arm64} ;;
    *)       TAR_ARCH=$(uname -m) ;;
esac
echo "== $APP_TITLE $VERSION for Linux ($TAR_ARCH) =="

# ---- 1. system packages: PyInstaller needs objdump; Qt's window plugin needs the xcb libraries
if [ "${1:-}" != "--no-apt" ] && command -v apt-get >/dev/null; then
    echo "-- system packages"
    sudo DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        binutils python3-venv curl ca-certificates libgl1 libegl1 libfontconfig1 libdbus-1-3 \
        libxkbcommon-x11-0 libxcb-cursor0 libxcb-icccm4 libxcb-image0 libxcb-keysyms1 \
        libxcb-randr0 libxcb-render-util0 libxcb-shape0 libxcb-xinerama0 libxcb-xkb1 \
        fonts-symbola fonts-liberation
fi

# ---- 2. Python 3.9 + the release library versions (uv provides Python 3.9 on any distribution)
mkdir -p "$WORK"
if [ ! -x "$WORK/tools/bin/uv" ]; then
    echo "-- uv (Python installer)"
    python3 -m venv "$WORK/tools"
    "$WORK/tools/bin/pip" install --quiet --upgrade pip uv
fi
UV="$WORK/tools/bin/uv"
ENV="$WORK/env"
if [ ! -x "$ENV/bin/python" ]; then
    echo "-- Python 3.9 environment"
    "$UV" python install 3.9
    "$UV" venv --python 3.9 "$ENV"
fi
CONSTRAINTS="$WORK/release-versions.txt"
cat > "$CONSTRAINTS" <<'EOF'
numpy==2.0.2
scipy==1.13.1
scikit-image==0.24.0
opencv-python==5.0.0.93
matplotlib==3.9.4
PySide6-Essentials==6.10.3
shiboken6==6.10.3
pillow==11.3.0
tifffile==2024.8.30
lmfit==1.3.4
asteval==1.0.6
uncertainties==3.2.3
dill==0.4.1
openpyxl==3.1.5
python-pptx==1.0.2
pypdf==5.1.0
networkx==3.2.1
imageio==2.37.2
lazy-loader==0.5
pyinstaller==6.22.2
pyinstaller-hooks-contrib==2026.7
EOF
echo "-- libraries (requirements.txt, at the release versions)"
"$UV" pip install --python "$ENV/bin/python" -r "$PROJ/requirements.txt" -c "$CONSTRAINTS"

# ---- 3. PyInstaller with the shared spec, from a copy of the sources (the project is not touched)
SRC="$WORK/src"
rm -rf "$SRC"; mkdir -p "$SRC"
for f in Gel_blot_analyzer.py gba_ai_bridge.py gba_ai_gel.py gba_mcp_schema.py gba_mcp_server.py \
         gba_overlay.py build_windows.spec build_user_guide.py requirements.txt Icon.png user_guide.zip; do
    cp -p "$PROJ/$f" "$SRC/"
done
echo "-- PyInstaller"
(cd "$SRC" && "$ENV/bin/python" -m PyInstaller --noconfirm --clean \
     --distpath "$WORK/dist" --workpath "$WORK/build" build_windows.spec)
APPDIR="$WORK/dist/$APP_TITLE"
[ -x "$APPDIR/$APP_TITLE" ] || { echo "build failed: $APPDIR/$APP_TITLE missing"; exit 1; }

# ---- 4. packages
PKG="$WORK/pkg"; rm -rf "$PKG"; mkdir -p "$PKG" "$PROJ/dist"
desktop_entry() {   # $1 = Exec line
    cat <<EOF
[Desktop Entry]
Type=Application
Name=$APP_TITLE
GenericName=Gel and Western Blot Analysis
Comment=Annotate, quantify and analyze gel and western blot images
Exec=$1
Icon=$NAME
Terminal=false
Categories=Science;Biology;Graphics;
Keywords=gel;western;blot;densitometry;electrophoresis;
EOF
}
icon_256() { "$ENV/bin/python" -c "import sys; from PIL import Image; Image.open(sys.argv[1]).convert('RGBA').resize((256, 256), Image.LANCZOS).save(sys.argv[2])" "$PROJ/Icon.png" "$1"; }

# .deb (Debian, Ubuntu, Mint ...): /opt/gel-blot-analyzer + menu entry + "gel-blot-analyzer" command
R="$PKG/deb"
mkdir -p "$R/DEBIAN" "$R/opt" "$R/usr/bin" "$R/usr/share/applications" "$R/usr/share/icons/hicolor/256x256/apps"
cp -a "$APPDIR" "$R/opt/$NAME"
ln -s "/opt/$NAME/$APP_TITLE" "$R/usr/bin/$NAME"
desktop_entry "$NAME" > "$R/usr/share/applications/$NAME.desktop"
icon_256 "$R/usr/share/icons/hicolor/256x256/apps/$NAME.png"
cat > "$R/DEBIAN/control" <<EOF
Package: $NAME
Version: $VERSION
Section: science
Priority: optional
Architecture: $DEB_ARCH
Installed-Size: $(du -sk "$R" | cut -f1)
Maintainer: Anindya Karmaker <71129551+Anindya-Karmaker@users.noreply.github.com>
Homepage: https://github.com/Anindya-Karmaker/Gel-Blot-Analyzer
Depends: libgl1, libegl1, libfontconfig1, libdbus-1-3, libxkbcommon-x11-0, libxcb-cursor0,
 libxcb-icccm4, libxcb-image0, libxcb-keysyms1, libxcb-randr0, libxcb-render-util0,
 libxcb-shape0, libxcb-xinerama0, libxcb-xkb1, fonts-symbola, fonts-liberation
Description: Gel and western blot image analysis
 Gel Blot Analyzer annotates, quantifies and analyzes gel and western blot
 images: molecular weight markers, densitometry with background subtraction,
 standard curves, multi-image overlays and publication-ready export.
EOF
printf '#!/bin/sh\nset -e\ncommand -v update-desktop-database >/dev/null 2>&1 && update-desktop-database -q /usr/share/applications || true\nexit 0\n' > "$R/DEBIAN/postinst"
cp "$R/DEBIAN/postinst" "$R/DEBIAN/postrm"; chmod 755 "$R/DEBIAN/postinst" "$R/DEBIAN/postrm"
find "$R/opt" -type d -exec chmod 755 {} +; find "$R/opt" -type f -exec chmod go+r {} +
DEB="$PROJ/dist/${NAME}_${VERSION}_${DEB_ARCH}.deb"
dpkg-deb --root-owner-group -Zxz --build "$R" "$DEB"

# .tar.gz (any distribution): unpack and run, or ./install.sh for a menu entry (no sudo)
T="$NAME-$VERSION-linux-$TAR_ARCH"; S="$PKG/$T"; mkdir -p "$S"
cp -a "$APPDIR" "$S/app"
icon_256 "$S/$NAME.png"
desktop_entry "$NAME" > "$S/$NAME.desktop"
cat > "$S/install.sh" <<'EOF'
#!/bin/sh
# Install for the current user:  ./install.sh      Remove:  ./install.sh --remove
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"; DEST="$HOME/.local/opt/gel-blot-analyzer"
APPS="$HOME/.local/share/applications"; ICONS="$HOME/.local/share/icons/hicolor/256x256/apps"
if [ "${1:-}" = "--remove" ]; then
    rm -rf "$DEST" "$HOME/.local/bin/gel-blot-analyzer" "$APPS/gel-blot-analyzer.desktop" "$ICONS/gel-blot-analyzer.png"
    echo "Removed (settings stay in ~/.gel_blot_analyzer)."; exit 0
fi
mkdir -p "$DEST" "$HOME/.local/bin" "$APPS" "$ICONS"; rm -rf "$DEST"/*
cp -a "$HERE/app/." "$DEST/"
ln -sf "$DEST/Gel Blot Analyzer" "$HOME/.local/bin/gel-blot-analyzer"
cp "$HERE/gel-blot-analyzer.png" "$ICONS/"
sed "s|^Exec=.*|Exec=\"$DEST/Gel Blot Analyzer\"|" "$HERE/gel-blot-analyzer.desktop" > "$APPS/gel-blot-analyzer.desktop"
echo "Installed: start Gel Blot Analyzer from the applications menu."
EOF
chmod 755 "$S/install.sh"
cat > "$S/README.txt" <<EOF
$APP_TITLE $VERSION for Linux ($TAR_ARCH)

Run directly:            ./app/"$APP_TITLE"
Add a menu entry:        ./install.sh        (remove with ./install.sh --remove)
On Debian/Ubuntu the .deb is simpler:  sudo apt install ./${NAME}_${VERSION}_${DEB_ARCH}.deb
If the window does not open, install the Qt runtime libraries, e.g. on Debian/Ubuntu:
    sudo apt install libxcb-cursor0 libxkbcommon-x11-0 libegl1 fonts-symbola
Settings and autosaves are kept in ~/.gel_blot_analyzer
EOF
TGZ="$PROJ/dist/$T.tar.gz"
tar -C "$PKG" -czf "$TGZ" "$T"
echo; echo "Packages:"; ls -la "$DEB" "$TGZ"
