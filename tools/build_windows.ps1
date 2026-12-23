# Собирает переносимую папку Speechbrew для Windows x64.
# Нужен только разработчику. Права администратора не нужны, в систему ничего не ставится.
#   powershell -ExecutionPolicy Bypass -File tools\build_windows.ps1 [шаги]
#   шаги: python llvm conda source models engine app   (без аргументов: все по очереди)
param([Parameter(ValueFromRemainingArguments=$true)][string[]]$Steps)
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
[Console]::OutputEncoding = [Text.Encoding]::UTF8
(Get-Process -Id $PID).PriorityClass = 'BelowNormal'  # не мешаем работать за компьютером

$WhisperTag = 'v1.9.6'
$PyRelease  = '20261215'
$PyVersion  = '3.13.18'
$LlvmTag    = '20261215'
$LlvmSha    = '3a8a99a53ba23f48e8f9c41214e3170a97aeb1b0b7d9dd2eb4e2c514669a2797'
$Models = [ordered]@{
  'ggml-small-q5_1.bin'          = 'ae85e4a935d7a567bd102fe55afc16bb595bdb618e11b2fc7591bc08120411bb'
  'ggml-large-v3-turbo-q5_0.bin' = '394221709cd5ad1f40c46e6031ca61bce88931e6e088c188294c6d5a55ffa7e2'
}
$VadModel = 'ggml-silero-v6.2.0.bin'
$VadSha   = '2aa269b785eeb53a82983a20501ddf7c1d9c48e33ab63a41391ac6c9f7fb6987'

$Root  = Split-Path -Parent $PSScriptRoot
$Cache = Join-Path $Root 'build'
$Dist  = if ($env:SPEECHBREW_DIST) { $env:SPEECHBREW_DIST } else { Join-Path (Split-Path -Parent $Root) 'Speechbrew' }
$Llvm  = "$Cache\llvm-mingw-$LlvmTag-ucrt-x86_64"
$Conda = "$Cache\conda\env"
foreach ($d in $Cache, $Dist, "$Dist\runtime", "$Dist\models") { New-Item -ItemType Directory -Force $d | Out-Null }

function Run([string]$exe, [string[]]$argv) {
  $old = $ErrorActionPreference; $ErrorActionPreference = 'Continue'
  & $exe @argv 2>&1 | ForEach-Object { "$_" }
  $code = $LASTEXITCODE; $ErrorActionPreference = $old
  if ($code -ne 0) { throw "$exe завершился с кодом $code" }
}
function Fetch($url, $file, $sha) {
  if (-not (Test-Path $file)) {
    Run curl.exe @('-fL', '--retry', '5', '--retry-all-errors', '-C', '-', '-sS', '-o', "$file.part", $url)
    Move-Item "$file.part" $file
  }
  if ($sha -and (Get-FileHash $file -Algorithm SHA256).Hash -ne $sha) { throw "Контрольная сумма не совпала: $file" }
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
function Step-conda {
  New-Item -ItemType Directory -Force "$Cache\conda" | Out-Null
  $mm = "$Cache\conda\micromamba.exe"
  Fetch 'https://github.com/mamba-org/micromamba-releases/releases/latest/download/micromamba-win-64.exe' $mm
  if (-not (Test-Path "$Conda\conda-meta")) {
    $env:MAMBA_ROOT_PREFIX = "$Cache\conda\root"
    Run $mm @('create','-y','-q','--no-rc','-p',$Conda,'-c','conda-forge','--override-channels',
              'cmake','ninja','shaderc','spirv-headers','libvulkan-headers','libvulkan-loader')
  }
}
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
  $env:PATH = "$Llvm\bin;$Conda\Library\bin;$Conda;$env:SystemRoot\System32;$env:SystemRoot"
  Run cmake.exe @('-S',"$Cache\whisper.cpp",'-B',$out,'-G','Ninja','-DCMAKE_BUILD_TYPE=Release',
    "-DCMAKE_C_COMPILER=$l/bin/x86_64-w64-mingw32-clang.exe", "-DCMAKE_CXX_COMPILER=$l/bin/x86_64-w64-mingw32-clang++.exe",
    '-DCMAKE_EXE_LINKER_FLAGS=-static','-DCMAKE_SHARED_LINKER_FLAGS=-static','-DCMAKE_MODULE_LINKER_FLAGS=-static',
    "-DCMAKE_PREFIX_PATH=$c/Library", "-DVulkan_INCLUDE_DIR=$c/Library/include", "-DVulkan_LIBRARY=$c/Library/lib/vulkan-1.lib",
    "-DVulkan_GLSLC_EXECUTABLE=$c/Library/bin/glslc.exe",
    '-DBUILD_SHARED_LIBS=ON','-DGGML_BACKEND_DL=ON','-DGGML_NATIVE=OFF','-DGGML_CPU_ALL_VARIANTS=ON','-DGGML_VULKAN=ON','-DGGML_OPENMP=OFF',
    '-DWHISPER_BUILD_TESTS=OFF','-DWHISPER_BUILD_EXAMPLES=ON','-DWHISPER_SDL2=OFF')
  Run cmake.exe @('--build',$out,'-j',"$([Math]::Max(1,[Environment]::ProcessorCount - 4))")
  if (Test-Path "$Dist\engine") { Remove-Item -Recurse -Force "$Dist\engine" }
  New-Item -ItemType Directory "$Dist\engine" | Out-Null
  Copy-Item "$out\bin\whisper-cli.exe","$out\bin\whisper-server.exe" "$Dist\engine"
  Get-ChildItem $out -Recurse -Filter *.dll | Copy-Item -Destination "$Dist\engine"
  Get-ChildItem "$Dist\engine" -File | ForEach-Object { Run "$Llvm\bin\llvm-strip.exe" @('--strip-unneeded', $_.FullName) }
  Copy-Item "$Cache\whisper.cpp\LICENSE" "$Dist\engine\LICENSE-whisper.cpp.txt"
}
function Step-app {
  if (Test-Path "$Dist\app") { Remove-Item -Recurse -Force "$Dist\app" }
  Copy-Item -Recurse "$Root\app" "$Dist\app"
  Get-ChildItem "$Dist\app" -Recurse -Directory -Filter __pycache__ | Remove-Item -Recurse -Force
  Copy-Item "$Root\README*.md" $Dist
  if (-not (Test-Path "$Llvm\bin")) {  # компилятор нужен только для самого exe
    if (Test-Path "$Dist\Speechbrew.exe") { return }
    Step-llvm
  }
  Push-Location "$Root\tools"
  try {
    Run "$Llvm\bin\x86_64-w64-mingw32-windres.exe" @('launcher.rc','-O','coff','-o',"$Cache\launcher.res")
    Run "$Llvm\bin\x86_64-w64-mingw32-clang.exe" @('-Os','-s','-static','-municode','-mwindows','launcher.c',"$Cache\launcher.res",'-o',"$Dist\Speechbrew.exe")
  } finally { Pop-Location }
}

if (-not $Steps) { $Steps = 'python','llvm','conda','source','models','engine','app' }
foreach ($s in $Steps) { $t = Get-Date; & "Step-$s"; "[$s] готово за {0:N0} с" -f ((Get-Date) - $t).TotalSeconds }
