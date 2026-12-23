#!/usr/bin/env bash
# Собирает маленький ffmpeg только из собственного кода FFmpeg и zlib.
# Лицензия результата: LGPL 2.1 или новее (без --enable-gpl и сторонних библиотек).
#   build_ffmpeg.sh <папка с ffmpeg-X и zlib-X> <куда положить> <префикс компилятора> <компилятор> <потоков>
set -euo pipefail
src="$1" out="$2" cross="$3" cc="$4" jobs="$5"
cd "$src"/zlib-*/
zlib="$PWD"
[ -f libz.a ] || {
  for f in adler32 crc32 deflate inffast inflate inftrees trees zutil compress uncompr; do "$cc" -O2 -c "$f.c"; done
  "${cross}ar" rcs libz.a ./*.o
}
cd "$src"/ffmpeg-*/
options=(
  --disable-autodetect --disable-doc --disable-debug --disable-network
  --disable-programs --enable-ffmpeg --disable-encoders --enable-encoder=pcm_s16le,aac
  --enable-zlib --extra-cflags="-I../$(basename "$zlib")" --extra-ldflags="-L../$(basename "$zlib") ${EXTRA_LDFLAGS:-}"
  --cross-prefix="$cross" --cc="$cc" --enable-static --disable-shared
)
case "$cc" in
  *mingw*) exe=.exe; options+=(--target-os=mingw64 --arch=x86_64 --enable-w32threads) ;;
  *) exe=; options+=(--enable-pthreads) ;;
esac
[ -f ffbuild/config.mak ] || ./configure "${options[@]}" || { tail -30 ffbuild/config.log; exit 1; }
grep -E '^(CONFIG_GPL|CONFIG_NONFREE|CONFIG_VERSION3)=yes' ffbuild/config.mak && { echo "Не LGPL 2.1"; exit 1; }
make -j"$jobs" "ffmpeg$exe" 2>&1 | grep -vE '^(CC|X86ASM|AR|LD|STRIP|GEN|HOSTCC|HOSTLD|BIN2C|SED|MINIFY|GZIP|printf)\s' | tail -20
cp "ffmpeg$exe" "$out/"
