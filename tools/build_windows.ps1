# Builds the portable Speechbrew folder for Windows x64.
# Only the developer needs it. No administrator rights required, nothing is installed into the system.
#   powershell -ExecutionPolicy Bypass -File tools\build_windows.ps1 [steps]
#   steps: python llvm conda source models engine ffmpeg nemo app   (no arguments: all of them in order)
#   release: a separate step, packs the finished folder into an archive without personal data and Whisper models
param([Parameter(ValueFromRemainingArguments=$true)][string[]]$Steps)
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
[Console]::OutputEncoding = [Text.Encoding]::UTF8
(Get-Process -Id $PID).PriorityClass = 'BelowNormal'  # do not get in the way of other work on the computer

$WhisperTag = 'v1.9.6'
$PyRelease  = '20261215'
$PyVersion  = '3.13.18'
$LlvmTag    = '20261215'
$LlvmSha    = '3a8a99a53ba23f48e8f9c41214e3170a97aeb1b0b7d9dd2eb4e2c514669a2797'
$FfmpegVer  = '9.0.2'
$FfmpegSha  = '8c3850283eb25fa026482078a04051e0be17347b09ef81a0849bec15a96e002e'  # FFmpeg's signature is verified
$ZlibVer    = '1.4'
$ZlibSha    = '4f11c512053d7bab8d9e9b89bde3575add3e4c50a383b42ef6cb837035fc5a7c'
$NemoVer    = '0.4.0'
$NemoSha    = '4b63d229e79ac286db87f9363e319eba04054011c8b6b03db7efbfcaf2634918'
$Models = [ordered]@{
  'ggml-small-q5_1.bin' = 'ae85e4a935d7a567bd102fe55afc16bb595bdb618e11b2fc7591bc08120411bb'
}
$VadModel = 'ggml-silero-v6.2.0.bin'
$VadSha   = '2aa269b785eeb53a82983a20501ddf7c1d9c48e33ab63a41391ac6c9f7fb6987'

$Root  = Split-Path -Parent $PSScriptRoot
$Cache = Join-Path $Root 'build'
$Dist  = if ($env:SPEECHBREW_DIST) { $env:SPEECHBREW_DIST } else { Join-Path (Split-Path -Parent $Root) 'Speechbrew' }
$Llvm  = "$Cache\llvm-mingw-$LlvmTag-ucrt-x86_64"
$Conda = "$Cache\conda\env"
$Cores = [Environment]::ProcessorCount
$Jobs  = if ($Cores -gt 8) { $Cores - 4 } else { $Cores }
$Version = [regex]::Match([IO.File]::ReadAllText("$Root\app\paths.py"), 'VERSION = "([\d.]+)"').Groups[1].Value
foreach ($d in $Cache, $Dist, "$Dist\runtime", "$Dist\models") { New-Item -ItemType Directory -Force $d | Out-Null }

function Run([string]$exe, [string[]]$argv) {
  $old = $ErrorActionPreference; $ErrorActionPreference = 'Continue'
  & $exe @argv 2>&1 | ForEach-Object { "$_" }
  $code = $LASTEXITCODE; $ErrorActionPreference = $old
  if ($code -ne 0) { throw "$exe exited with code $code" }
}
function Fetch($url, $file, $sha) {
  if (-not (Test-Path $file)) {
    Run curl.exe @('-fL', '--retry', '5', '--retry-all-errors', '-C', '-', '-sS', '-o', "$file.part", $url)
    Move-Item "$file.part" $file
  }
  if ($sha -and (Get-FileHash $file -Algorithm SHA256).Hash -ne $sha) { throw "Checksum mismatch: $file" }
}

function Step-python {
  $name = "cpython-$PyVersion+$PyRelease-x86_64-pc-windows-msvc-install_only_stripped.tar.gz"
  $base = "https://github.com/astral-sh/python-build-standalone/releases/download/$PyRelease"
  Fetch "$base/SHA256SUMS" "$Cache\SHA256SUMS-python"
  $line = Select-String -Path "$Cache\SHA256SUMS-python" -SimpleMatch "  $name" | Select-Object -First 1
  $sha = $line.Line.Split(' ')[0]
  Fetch "$base/$($name.Replace('+','%2B'))" "$Cache\$name" $sha
  if (Test-Path "$Dist\runtime\python") { Remove-Item -Recurse -Force "$Dist\runtime\python" }
  Run tar.exe @('-xzf', "$Cache\$name", '-C', "$Dist\runtime")
  Run "$Dist\runtime\python\python.exe" @('-m','pip','install','--no-cache-dir','--disable-pip-version-check','-q','-r',"$Root\requirements.txt")
  Run "$Dist\runtime\python\python.exe" @('-X','utf8',"$Root\tools\trim.py","$Dist\runtime\python")
}
function Step-llvm {
  $zip = "llvm-mingw-$LlvmTag-ucrt-x86_64.zip"
  Fetch "https://github.com/mstorsjo/llvm-mingw/releases/download/$LlvmTag/$zip" "$Cache\$zip" $LlvmSha
  if (-not (Test-Path "$Llvm\bin\clang.exe")) { Run tar.exe @('-xf', "$Cache\$zip", '-C', $Cache) }
}
function New-CondaEnv($path, [string[]]$packages) {
  New-Item -ItemType Directory -Force "$Cache\conda" | Out-Null
  $mm = "$Cache\conda\micromamba.exe"
  Fetch 'https://github.com/mamba-org/micromamba-releases/releases/latest/download/micromamba-win-64.exe' $mm
  if (-not (Test-Path "$path\conda-meta")) {
    $env:MAMBA_ROOT_PREFIX = "$Cache\conda\root"
    Run $mm (@('create','-y','-q','--no-rc','-p',$path,'-c','conda-forge','--override-channels') + $packages)
  }
}
function Step-conda { New-CondaEnv $Conda @('cmake','ninja','shaderc','spirv-headers','libvulkan-headers','libvulkan-loader') }
function Step-source {
  if (-not (Test-Path "$Cache\whisper.cpp\CMakeLists.txt")) {
    Run git.exe @('-c','advice.detachedHead=false','clone','-q','--depth','1','-b',$WhisperTag,'https://github.com/ggml-org/whisper.cpp',"$Cache\whisper.cpp")
  }
}
function Step-models {
  Fetch "https://huggingface.co/ggml-org/whisper-vad/resolve/main/$VadModel" "$Dist\models\$VadModel" $VadSha
  foreach ($m in $Models.Keys) { Fetch "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/$m" "$Dist\models\$m" $Models[$m] }
}
function Step-engine {
  $out = "$Cache\engine-build"; $c = $Conda.Replace('\','/'); $l = $Llvm.Replace('\','/')
  # Speech detection always takes 4 threads and almost hangs on a CPU with two. One is enough for it.
  $file = "$Cache\whisper.cpp\src\whisper.cpp"; $text = [IO.File]::ReadAllText($file)
  $line = 'vad_ctx_params = whisper_vad_default_context_params();'; $fix = ' vad_ctx_params.n_threads = 1;'
  if (-not $text.Contains($line)) { throw 'whisper.cpp has changed: check the number of threads in speech detection' }
  if (-not $text.Contains($line + $fix)) { [IO.File]::WriteAllText($file, $text.Replace($line, $line + $fix)) }
  $old = $env:PATH
  $env:PATH = "$Llvm\bin;$Conda\Library\bin;$Conda;$env:SystemRoot\System32;$env:SystemRoot"
  Run cmake.exe @('-S',"$Cache\whisper.cpp",'-B',$out,'-G','Ninja','-DCMAKE_BUILD_TYPE=Release',
    "-DCMAKE_C_COMPILER=$l/bin/x86_64-w64-mingw32-clang.exe", "-DCMAKE_CXX_COMPILER=$l/bin/x86_64-w64-mingw32-clang++.exe",
    '-DCMAKE_EXE_LINKER_FLAGS=-static','-DCMAKE_SHARED_LINKER_FLAGS=-static','-DCMAKE_MODULE_LINKER_FLAGS=-static',
    "-DCMAKE_PREFIX_PATH=$c/Library", "-DVulkan_INCLUDE_DIR=$c/Library/include", "-DVulkan_LIBRARY=$c/Library/lib/vulkan-1.lib",
    "-DVulkan_GLSLC_EXECUTABLE=$c/Library/bin/glslc.exe",
    '-DBUILD_SHARED_LIBS=ON','-DGGML_BACKEND_DL=ON','-DGGML_NATIVE=OFF','-DGGML_CPU_ALL_VARIANTS=ON','-DGGML_VULKAN=ON','-DGGML_OPENMP=OFF',
    '-DWHISPER_BUILD_TESTS=OFF','-DWHISPER_BUILD_EXAMPLES=ON','-DWHISPER_SDL2=OFF')
  Run cmake.exe @('--build',$out,'-j',"$Jobs")
  New-Item -ItemType Directory -Force "$Dist\engine" | Out-Null
  Get-ChildItem "$Dist\engine" -File | Where-Object Name -ne 'ffmpeg.exe' | Remove-Item -Force
  Copy-Item "$out\bin\whisper-cli.exe","$out\bin\whisper-server.exe" "$Dist\engine"
  Get-ChildItem $out -Recurse -Filter *.dll | Copy-Item -Destination "$Dist\engine"
  Get-ChildItem "$Dist\engine" -File | ForEach-Object { Run "$Llvm\bin\llvm-strip.exe" @('--strip-unneeded', $_.FullName) }
  Copy-Item "$Cache\whisper.cpp\LICENSE" "$Dist\engine\LICENSE-whisper.cpp.txt"
  $env:PATH = $old
}
function Step-ffmpeg {
  Step-llvm
  New-CondaEnv "$Cache\conda\ffmpeg" @('make','nasm')
  $src = "$Cache\ffmpeg"
  New-Item -ItemType Directory -Force $src, "$Dist\engine" | Out-Null
  Fetch "https://ffmpeg.org/releases/ffmpeg-$FfmpegVer.tar.xz" "$Cache\ffmpeg-$FfmpegVer.tar.xz" $FfmpegSha
  Fetch "https://github.com/madler/zlib/releases/download/v$ZlibVer/zlib-$ZlibVer.tar.xz" "$Cache\zlib-$ZlibVer.tar.xz" $ZlibSha
  foreach ($n in "ffmpeg-$FfmpegVer", "zlib-$ZlibVer") {
    if (-not (Test-Path "$src\$n")) { Run tar.exe @('-xf', "$Cache\$n.tar.xz", '-C', $src) }
  }
  $git = Split-Path -Parent (Split-Path -Parent (Get-Command git.exe).Source)   # bash from Git for Windows
  $old = $env:PATH; $env:EXTRA_LDFLAGS = '-static'
  $env:PATH = "$git\usr\bin;$Llvm\bin;$Cache\conda\ffmpeg\Library\bin;$env:SystemRoot\System32"
  try {
    Run "$git\usr\bin\bash.exe" @("$Root\tools\build_ffmpeg.sh".Replace('\','/'), $src.Replace('\','/'), "$Dist\engine".Replace('\','/'),
      'x86_64-w64-mingw32-', 'x86_64-w64-mingw32-clang', "$Jobs")
    Run "$Llvm\bin\llvm-strip.exe" @("$Dist\engine\ffmpeg.exe")
  } finally { $env:PATH = $old }
}
function Step-nemo {
  # The engine for fast live text. NVIDIA's ready-made CPU build, it comes with its own ggml*.dll, hence a separate folder.
  $name = "nemo-speech-$NemoVer-windows-x86_64-cpu"; $out = "$Dist\engine\nemo"
  Fetch "https://github.com/NVIDIA/NeMo-Speech.cpp/releases/download/v$NemoVer/$name.zip" "$Cache\$name.zip" $NemoSha
  foreach ($d in $out, "$Cache\$name") { if (Test-Path $d) { Remove-Item -Recurse -Force $d } }
  Expand-Archive "$Cache\$name.zip" $Cache
  New-Item -ItemType Directory -Force $out | Out-Null
  Copy-Item "$Cache\$name\bin\*" $out
  Copy-Item -Recurse "$Cache\$name\share\licenses\nemo-speech" "$out\licenses"
  Run "$Dist\runtime\python\python.exe" @('-X','utf8',"$Root\tools\utf8_exe.py","$out\nemo-speech.exe")
}
function Step-app {
  if (Test-Path "$Dist\app") { Remove-Item -Recurse -Force "$Dist\app" }
  Copy-Item -Recurse "$Root\app" "$Dist\app"
  Get-ChildItem "$Dist\app" -Recurse -Directory -Filter __pycache__ | Remove-Item -Recurse -Force
  Copy-Item "$Root\README*.md","$Root\LICENSE" $Dist
  if (Test-Path "$Dist\licenses") { Remove-Item -Recurse -Force "$Dist\licenses" }
  Copy-Item -Recurse "$Root\licenses" "$Dist\licenses"
  # LGPL: FFmpeg's sources and build recipe ship with the program
  New-Item -ItemType Directory -Force "$Dist\licenses\ffmpeg-source" | Out-Null
  Fetch "https://ffmpeg.org/releases/ffmpeg-$FfmpegVer.tar.xz" "$Cache\ffmpeg-$FfmpegVer.tar.xz" $FfmpegSha
  Fetch "https://github.com/madler/zlib/releases/download/v$ZlibVer/zlib-$ZlibVer.tar.xz" "$Cache\zlib-$ZlibVer.tar.xz" $ZlibSha
  Copy-Item "$Cache\ffmpeg-$FfmpegVer.tar.xz","$Cache\zlib-$ZlibVer.tar.xz","$Root\tools\build_ffmpeg.sh" "$Dist\licenses\ffmpeg-source"
  if (-not (Test-Path "$Llvm\bin")) {  # the compiler is only needed for the exe itself
    if (Test-Path "$Dist\Speechbrew.exe") { return }
    Step-llvm
  }
  $text = "#define VERSION_NUMBERS $($Version.Replace('.',',')),0`n#define VERSION_TEXT `"$Version`"`n"
  [IO.File]::WriteAllText("$Cache\version.h", $text)
  Push-Location "$Root\tools"
  try {
    Run "$Llvm\bin\x86_64-w64-mingw32-windres.exe" @("-I$Cache",'launcher.rc','-O','coff','-o',"$Cache\launcher.res")
    Run "$Llvm\bin\x86_64-w64-mingw32-clang.exe" @('-Os','-s','-static','-municode','-mwindows','launcher.c',"$Cache\launcher.res",'-o',"$Dist\Speechbrew.exe")
  } finally { Pop-Location }
}
function Step-release {
  # Only what is listed: settings, recordings, texts and the user's own models do not get into the archive.
  $items = @('app','engine','licenses','runtime','LICENSE','README.md','README.ru.md','Speechbrew.exe',"models/$VadModel")
  $name = Join-Path (Split-Path -Parent $Root) "Speechbrew-$Version-windows-x64"
  Run "$Dist\runtime\python\python.exe" (@('-X','utf8','-B',"$Root\tools\pack.py",$Dist,"$name.zip") + $items)
}

if (-not $Steps) { $Steps = 'python','llvm','conda','source','models','engine','ffmpeg','nemo','app' }
foreach ($s in $Steps) { $t = Get-Date; & "Step-$s"; "[$s] done in {0:N0} s" -f ((Get-Date) - $t).TotalSeconds }
