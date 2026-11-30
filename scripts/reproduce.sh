#!/usr/bin/env bash
# Финал: воспроизведение итогового результата одной командой (логика - в scripts/reproduce.py).
# Запуск: uv run --frozen bash scripts/reproduce.sh [--allow-dirty]
set -e
cd "$(dirname "$0")/.."
python scripts/reproduce.py "$@"
