# Fork validation of 5.x native MSVC world. Scheduling recipe adapted from
# DinahK-2SO's opencv/ci-gha-workflow#359; no unmerged shared action is used.
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$BuildDirectory
)
$ErrorActionPreference = 'Stop'
if ($env:RUNNER_ENVIRONMENT -ne 'github-hosted' -or
    $env:RUNNER_OS -ne 'Windows' -or $env:RUNNER_ARCH -ne 'ARM64') {
    throw 'This validation caller requires a genuine hosted Windows ARM64 runner.'
}
if (Test-Path $BuildDirectory) { throw 'Build directory must initially be absent.' }
$source = Split-Path (Split-Path $PSScriptRoot)
$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
$instances = @(& $vswhere -products '*' -version '[18.0,19.0)' -format json | ConvertFrom-Json)
if ($LASTEXITCODE -ne 0) { throw 'Visual Studio inventory failed.' }
$instance = @($instances | Where-Object {
    Test-Path (Join-Path $_.installationPath 'VC\Tools\MSVC\14.44.35207\bin\Hostarm64\arm64\cl.exe')
})
if ($instance.Count -ne 1) { throw 'Exactly one installed native v143 14.44.35207 toolchain required; no installs.' }
# Same workload in both timed arms of the associated proof. No /Od, RM,
# cgthreads or temporary-directory experiments.
$definitions = @(
    '-DCMAKE_BUILD_TYPE=Release', '-DBUILD_opencv_world=ON',
    '-DWITH_ITT=OFF', '-DWITH_OPENCL=OFF', '-DWITH_OPENCLAMDBLAS=OFF',
    '-DWITH_OPENCLAMDFFT=OFF', '-DWITH_OPENCL_D3D11_NV=OFF',
    '-DWITH_DIRECTML=OFF', '-DWITH_DIRECTX=OFF', '-DWITH_ADE=OFF',
    '-DWITH_CAROTENE=OFF', '-DBUILD_opencv_python2=OFF',
    '-DBUILD_opencv_python3=OFF', '-DWITH_PYTHON=OFF',
    '-DBUILD_opencv_python_bindings_generator=OFF', '-DBUILD_opencv_python_tests=OFF',
    '-DOPENCV_SKIP_PYTHON_LOADER=ON', '-DOPENCV_PYTHON_SKIP_DETECTION=ON',
    '-DBUILD_PERF_TESTS=OFF', '-DBUILD_TESTS=OFF',
    '-DPYTHON_EXECUTABLE=', '-DPYTHON3_EXECUTABLE=', '-DPYTHON2_EXECUTABLE=',
    '-DENABLE_PRECOMPILED_HEADERS=ON', '-DENABLE_WORLD_PRECOMPILED_HEADERS=ON',
    '-DOPENCV_WORLD_PCH_INCLUDE_CORE=ON'
)
& cmake -S $source -B $BuildDirectory -G 'Visual Studio 18 2026' -A ARM64 `
    -T 'v143,version=14.44.35207' "-DCMAKE_GENERATOR_INSTANCE=$($instance[0].installationPath)" @definitions
if ($LASTEXITCODE -ne 0) { throw 'Configure failed.' }
$n = [Environment]::ProcessorCount
if ($n -lt 1) { throw 'Invalid logical processor count.' }
& cmake --build $BuildDirectory --config Release --parallel $n -- `
    /p:MultiProcCL=true "/p:MultiProcMaxCount=$n" `
    /p:EnforceProcessCountAcrossBuilds=true /p:EnableClServerMode=true
if ($LASTEXITCODE -ne 0) { throw 'Combined world build failed.' }
& "$BuildDirectory\bin\Release\opencv_version.exe" --verbose
if ($LASTEXITCODE -ne 0) { throw 'Native version check failed.' }
