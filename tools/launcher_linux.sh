#!/bin/sh
# Runs from any folder. Execute permissions may have been lost when copying through a USB stick.
here=$(dirname "$(readlink -f "$0")")
py="$here/runtime/python/bin/python3"
[ -x "$py" ] && [ -x "$here/engine/whisper-cli" ] || chmod +x "$here"/runtime/python/bin/* "$here"/engine/whisper-* \
  "$here"/engine/ffmpeg 2>/dev/null
exec "$py" -E -s "$here/app/main.py" "$@"
