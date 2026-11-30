#!/usr/bin/env bash
# Финал: scripts/reproduce.sh в Linux-контейнере (Docker), чтобы проверить перенос на другую платформу.
# Запуск из корня: bash scripts/reproduce_docker.sh [версия Python, по умолчанию 3.11.14]
# Контейнер получает чистую копию закоммиченного кода (git archive HEAD) и data/raw только на чтение,
# свой .venv ставит из uv.lock. Хеш коммита передается в SOURCE_COMMIT и попадает в reproduce_env.json. Локальные .venv и outputs/ не трогаются.
# Итог копируется в outputs/final/linux/py<версия>/ (reproduce_check.csv, reproduce_env.json,
# reproduce_results.csv - все 72 строки по фолдам).
set -e
PY="${1:-3.11.14}"
cd "$(dirname "$0")/.."
ROOT="$PWD"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
COMMIT="$(git rev-parse --verify HEAD)"  # один хеш для архива и отчета
git archive "$COMMIT" | tar -x -C "$WORK"
mkdir -p "$WORK/data/raw"
# закоммиченная таблица с эталонной платформы не должна выдать себя за результат контейнера
rm -f "$WORK"/outputs/final/reproduce_*

OUT="outputs/final/linux/py$PY"
rm -rf "$OUT"  # при сбое контейнера не останется результата прошлого запуска

set +e
docker run --rm -e PY="$PY" -e SOURCE_COMMIT="$COMMIT" \
  -v "$WORK:/work" -v "$ROOT/data/raw:/work/data/raw:ro" \
  python:3.12.10-slim bash -c '
    set -e
    apt-get update -qq && apt-get install -y -qq libgomp1 >/dev/null
    pip install -q uv==0.10.2
    cd /work
    uv python install "$PY"
    uv sync --frozen --no-dev --python "$PY"
    uv run --frozen --no-dev bash scripts/reproduce.sh
  '
status=$?
set -e

mkdir -p "$OUT"
cp "$WORK"/outputs/final/reproduce_{check.csv,env.json,results.csv} "$OUT/" \
  || echo "контейнер не записал результат, см. вывод выше"
echo "код возврата reproduce.sh в контейнере: $status; результат: $OUT/"
exit $status
