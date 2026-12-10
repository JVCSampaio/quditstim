# build_quditstim.ps1 — Compila QuditStim v0.1 (CLI + quditstim.dll) no Windows 11 com AVX2
$ErrorActionPreference = 'Stop'

$compiler = $null
$kind = $null
if (Get-Command clang++ -ErrorAction SilentlyContinue) {
    $compiler = "clang++"; $kind = "clang"
} elseif (Test-Path "C:/TheRock/build/lib/llvm/bin/clang++.exe") {
    $compiler = "C:/TheRock/build/lib/llvm/bin/clang++.exe"; $kind = "clang"
} elseif (Get-Command g++ -ErrorAction SilentlyContinue) {
    $compiler = "g++"; $kind = "gcc"
} elseif (Test-Path "C:/msys64/ucrt64/bin/g++.exe") {
    $compiler = "C:/msys64/ucrt64/bin/g++.exe"; $kind = "gcc"
} elseif (Get-Command cl -ErrorAction SilentlyContinue) {
    $compiler = "cl"; $kind = "msvc"
} else {
    throw "Nenhum compilador C++20 encontrado (clang++, g++ ou MSVC cl.exe). Instale LLVM/MinGW ou abra o Developer PowerShell."
}

Write-Host "Compilando QuditStim v0.1 com: $compiler ($kind, AVX2 + C++20)..."

if ($kind -eq "msvc") {
    & $compiler /O2 /std:c++20 /arch:AVX2 /EHsc /Iinclude /DQUDITSTIM_BUILD_CLI src\quditstim_v01.cpp /Fe:quditstim_bench.exe
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    & $compiler /O2 /std:c++20 /arch:AVX2 /EHsc /LD /Iinclude src\quditstim_v01.cpp /Fe:quditstim.dll
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
} elseif ($kind -eq "gcc") {
    # Linka runtimes do MinGW estaticamente para evitar erro de DLL ausente no ctypes do Python!
    & $compiler -O3 -std=c++20 -mavx2 -mbmi -pthread -static-libgcc -static-libstdc++ '-Wl,-Bstatic' -lwinpthread '-Wl,-Bdynamic' -Iinclude -DQUDITSTIM_BUILD_CLI src/quditstim_v01.cpp -o quditstim_bench.exe
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    & $compiler -O3 -std=c++20 -mavx2 -mbmi -pthread -shared -static-libgcc -static-libstdc++ '-Wl,-Bstatic' -lwinpthread '-Wl,-Bdynamic' -Iinclude src/quditstim_v01.cpp -o quditstim.dll
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
} else {
    & $compiler -O3 -std=c++20 -mavx2 -mbmi -Iinclude -DQUDITSTIM_BUILD_CLI src/quditstim_v01.cpp -o quditstim_bench.exe
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    & $compiler -O3 -std=c++20 -mavx2 -mbmi -shared -Iinclude src/quditstim_v01.cpp -o quditstim.dll
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

Write-Host "[OK] Gerados: quditstim_bench.exe e quditstim.dll"
Write-Host "Proximos comandos:"
Write-Host "  .\quditstim_bench.exe --shots 8192000 --json benchmarks\bench_results.json"
Write-Host "  python tests\test_quditstim.py"
Write-Host "  python scripts\plot_benchmarks.py"
