#!/usr/bin/env bash
# PDF презентации из presentation/slides.html через Chrome без окна (macOS).
# Запуск из корня: bash presentation/build.sh
set -e
cd "$(dirname "$0")"
CHROME="${CHROME:-/Applications/Google Chrome.app/Contents/MacOS/Google Chrome}"
"$CHROME" --headless=new --disable-gpu --no-pdf-header-footer \
  --print-to-pdf="$PWD/slides.pdf" "file://$PWD/slides.html" 2>/dev/null
echo "готово: presentation/slides.pdf"
