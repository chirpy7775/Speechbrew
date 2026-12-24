#!/usr/bin/env bash
# Собирает переносимую папку dist/Speechbrew для Linux x86_64.
# Нужен только на машине разработчика. Права root не нужны.
# ВНИМАНИЕ: сборка под Linux целиком ещё не проверялась. Нужно от 4 ГБ свободной памяти.
#
#   tools/build_linux.sh            собрать всё
#   tools/build_linux.sh python     только один шаг: python | toolchain | engine | ffmpeg | models | app
set -euo pipefail

WHISPER_TAG=v1.9.6
PY_RELEASE=20261215
PY_VERSION=3.13.18
FFMPEG_VERSION=9.0.2
FFMPEG_SHA=8c3850283eb25fa026482078a04051e0be17347b09ef81a0849bec15a96e002e
ZLIB_VERSION=1.4
ZLIB_SHA=4f11c512053d7bab8d9e9b89bde3575add3e4c50a383b42ef6cb837035fc5a7c
MODELS=(ggml-small-q5_1.bin ggml-large-v3-turbo-q5_0.bin)

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CACHE="${BUILD_CACHE:-$ROOT/build}"
DIST="$ROOT/dist/Speechbrew"
JOBS="${JOBS:-$(nproc)}"
ENV="$CACHE/toolchain/env"
mkdir -p "$CACHE" "$DIST"/{runtime,engine,models,app}

fetch() { # url файл
  [ -s "$2" ] || { curl -fL --retry 3 -sS -o "$2.part" "$1" && mv "$2.part" "$2"; }
}

step_python() {
  local name="cpython-$PY_VERSION+$PY_RELEASE-x86_64-unknown-linux-gnu-install_only_stripped.tar.gz"
  local base="https://github.com/astral-sh/python-build-standalone/releases/download/$PY_RELEASE"
  mkdir -p "$CACHE/python"
  fetch "$base/${name/+/%2B}" "$CACHE/python/$name"
  fetch "$base/SHA256SUMS" "$CACHE/python/SHA256SUMS"
  (cd "$CACHE/python" && grep -F " $name" SHA256SUMS | sha256sum -c -)
  rm -rf "$DIST/runtime/python"
  tar -xzf "$CACHE/python/$name" -C "$DIST/runtime"
  "$DIST/runtime/python/bin/python3" -m pip install --no-cache-dir --disable-pip-version-check -q \
    -r "$ROOT/requirements.txt"
  "$DIST/runtime/python/bin/python3" "$ROOT/tools/trim.py" "$DIST/runtime/python"
}

step_toolchain() {
  mkdir -p "$CACHE/toolchain"
  fetch https://github.com/mamba-org/micromamba-releases/releases/latest/download/micromamba-linux-64 \
    "$CACHE/toolchain/micromamba"
  chmod +x "$CACHE/toolchain/micromamba"
  [ -d "$ENV/conda-meta" ] || MAMBA_ROOT_PREFIX="$CACHE/toolchain/root" "$CACHE/toolchain/micromamba" \
    create -y -q -p "$ENV" -c conda-forge --override-channels \
    gxx_linux-64=13 sysroot_linux-64=2.28 cmake ninja make nasm shaderc spirv-headers \
    libvulkan-headers libvulkan-loader patchelf \
    xcb-util-cursor xcb-util-wm xcb-util-image xcb-util-keysyms xcb-util-renderutil xcb-util libxkbcommon
}

step_engine() {
  local src="$CACHE/whisper.cpp" out="$CACHE/engine-build"
  [ -d "$src" ] || git clone -q --depth 1 -b "$WHISPER_TAG" https://github.com/ggml-org/whisper.cpp "$src"
  # Поиск речи всегда берёт 4 потока и на процессоре с двумя потоками почти зависает. Ему хватает одного.
  sed -i 's/\(vad_ctx_params = whisper_vad_default_context_params();\)$/\1 vad_ctx_params.n_threads = 1;/' "$src/src/whisper.cpp"
  grep -q 'vad_ctx_params.n_threads = 1;' "$src/src/whisper.cpp"
  local cross="$ENV/bin/x86_64-conda-linux-gnu"
  PATH="$ENV/bin:$PATH" cmake -S "$src" -B "$out" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_C_COMPILER="$cross-gcc" -DCMAKE_CXX_COMPILER="$cross-g++" \
    -DCMAKE_PREFIX_PATH="$ENV" -DCMAKE_FIND_ROOT_PATH="$ENV" \
    -DCMAKE_EXE_LINKER_FLAGS="-static-libgcc -static-libstdc++" \
    -DCMAKE_SHARED_LINKER_FLAGS="-static-libgcc -static-libstdc++" \
    -DCMAKE_MODULE_LINKER_FLAGS="-static-libgcc -static-libstdc++" \
    -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON -DCMAKE_INSTALL_RPATH='$ORIGIN' \
    -DBUILD_SHARED_LIBS=ON -DGGML_BACKEND_DL=ON -DGGML_NATIVE=OFF \
    -DGGML_CPU_ALL_VARIANTS=ON -DGGML_VULKAN=ON -DGGML_OPENMP=OFF \
    -DCMAKE_CXX_FLAGS_RELEASE="-O2 -DNDEBUG" \
    -DWHISPER_BUILD_TESTS=OFF -DWHISPER_BUILD_EXAMPLES=ON -DWHISPER_SDL2=OFF
  # Vulkan-плагин прожорлив по памяти, поэтому он собирается отдельно и в один поток.
  # choom: если память кончится, система завершит сборку, а не чужие программы.
  PATH="$ENV/bin:$PATH" choom -n 1000 -- cmake --build "$out" -j "$JOBS" --target whisper-cli whisper-server
  PATH="$ENV/bin:$PATH" choom -n 1000 -- cmake --build "$out" -j "${VULKAN_JOBS:-1}"
  rm -rf "$DIST/engine"; mkdir -p "$DIST/engine"
  cp "$out/bin/whisper-cli" "$out/bin/whisper-server" "$DIST/engine/"
  find "$out" -name '*.so*' -exec cp -P -t "$DIST/engine" {} +
  "$ENV/bin/x86_64-conda-linux-gnu-strip" --strip-unneeded "$DIST"/engine/whisper-* $(find "$DIST/engine" -name '*.so*' -type f)
  cp "$src/LICENSE" "$DIST/engine/LICENSE-whisper.cpp"
}

step_ffmpeg() {
  local src="$CACHE/ffmpeg" cross="$ENV/bin/x86_64-conda-linux-gnu-"
  mkdir -p "$src"
  fetch "https://ffmpeg.org/releases/ffmpeg-$FFMPEG_VERSION.tar.xz" "$CACHE/ffmpeg-$FFMPEG_VERSION.tar.xz"
  fetch "https://github.com/madler/zlib/releases/download/v$ZLIB_VERSION/zlib-$ZLIB_VERSION.tar.xz" "$CACHE/zlib-$ZLIB_VERSION.tar.xz"
  (cd "$CACHE" && printf '%s  %s\n' "$FFMPEG_SHA" "ffmpeg-$FFMPEG_VERSION.tar.xz" "$ZLIB_SHA" "zlib-$ZLIB_VERSION.tar.xz" | sha256sum -c -)
  local n
  for n in "ffmpeg-$FFMPEG_VERSION" "zlib-$ZLIB_VERSION"; do
    [ -d "$src/$n" ] || tar -xJf "$CACHE/$n.tar.xz" -C "$src"
  done
  PATH="$ENV/bin:$PATH" "$ROOT/tools/build_ffmpeg.sh" "$src" "$DIST/engine" "$cross" "${cross}gcc" "$JOBS"
  "${cross}strip" "$DIST/engine/ffmpeg"
}

step_models() {
  fetch https://huggingface.co/ggml-org/whisper-vad/resolve/main/ggml-silero-v6.2.0.bin \
    "$DIST/models/ggml-silero-v6.2.0.bin"
  local m
  for m in "${MODELS[@]}"; do
    fetch "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/$m" "$DIST/models/$m"
  done
}

step_app() {
  rm -rf "$DIST/app"; cp -r "$ROOT/app" "$DIST/app"
  find "$DIST/app" -name __pycache__ -prune -exec rm -rf {} +
  install -m755 "$ROOT/tools/launcher_linux.sh" "$DIST/Speechbrew.sh"
  cp "$ROOT"/README*.md "$ROOT/LICENSE" "$DIST/"
  rm -rf "$DIST/licenses"; cp -r "$ROOT/licenses" "$DIST/licenses"
  mkdir -p "$DIST/licenses/ffmpeg-source"
  cp "$CACHE/ffmpeg-$FFMPEG_VERSION.tar.xz" "$CACHE/zlib-$ZLIB_VERSION.tar.xz" "$ROOT/tools/build_ffmpeg.sh" "$DIST/licenses/ffmpeg-source/"
  # Библиотеки, которые нужны Qt под X11, но на чистой системе часто отсутствуют.
  local qtlib; qtlib="$(echo "$DIST"/runtime/python/lib/python3*/site-packages/PySide6/Qt/lib)"
  local l
  for l in libxcb-cursor.so.0 libxcb-icccm.so.4 libxcb-image.so.0 libxcb-keysyms.so.1 \
           libxcb-render-util.so.0 libxcb-util.so.1 libxkbcommon.so.0 libxkbcommon-x11.so.0; do
    cp -L "$ENV/lib/$l" "$qtlib/$l"
    chmod u+w "$qtlib/$l"
    "$ENV/bin/patchelf" --set-rpath '$ORIGIN' "$qtlib/$l"
  done
  # На флешках с FAT/exFAT нет символических ссылок, поэтому заменяем их файлами.
  find "$DIST" -type l | while read -r l; do
    if [ -f "$l" ]; then cp -L --remove-destination "$(readlink -f "$l")" "$l"; else rm "$l"; fi
  done
}

if [ $# -gt 0 ]; then
  for s in "$@"; do "step_$s"; done
else
  step_python & p1=$!; step_models & p2=$!
  step_toolchain; step_engine; step_ffmpeg
  wait $p1; wait $p2
  step_app
  echo "Готово: $DIST"
fi
