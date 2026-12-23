#!/bin/sh
# Запуск из любой папки. Права на запуск могли потеряться при копировании через флешку.
here=$(dirname "$(readlink -f "$0")")
py="$here/runtime/python/bin/python3"
[ -x "$py" ] && [ -x "$here/engine/whisper-cli" ] || chmod +x "$here"/runtime/python/bin/* "$here"/engine/whisper-* \
  "$here"/runtime/python/lib/python3*/site-packages/imageio_ffmpeg/binaries/ffmpeg-* 2>/dev/null
exec "$py" -E -s "$here/app/main.py" "$@"
