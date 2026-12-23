@echo off
REM Build the N2-2 Step 1 G-1b bandwidth bench: bench.cu + native/cuda-sm75/bn_cuda.cu
REM compiled together with nvcc 13.5 -arch=sm_75 (CUDAToolkit_ROOT pinned v13.5).
REM Mirrors tools/n2-ceilings/build.ps1 vcvars detection. Read-only w.r.t. model.
setlocal
set "VSWHERE=C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe"
if not exist "%VSWHERE%" (echo STOP: vswhere not found & exit /b 1)
for /f "usebackq tokens=*" %%i in (`"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VSPATH=%%i"
if not defined VSPATH (echo STOP: no VC toolset & exit /b 1)
set "VCVARS=%VSPATH%\VC\Auxiliary\Build\vcvars64.bat"
if not exist "%VCVARS%" (echo STOP: missing vcvars64 & exit /b 1)
set "NVCC=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5\bin\nvcc.exe"
if not exist "%NVCC%" (echo STOP: missing CUDA v13.5 nvcc & exit /b 1)

set "SRC=%~dp0"
set "ROOT=%SRC%..\.."
set "BIN=%SRC%bin"
if not exist "%BIN%" mkdir "%BIN%"

call "%VCVARS%" >nul
"%NVCC%" -arch=sm_75 -O3 -std=c++17 -Xptxas -v --compiler-options /MD -o "%BIN%\g1b_bench.exe" "%SRC%bench.cu" "%ROOT%\native\cuda-sm75\bn_cuda.cu" -I"%ROOT%\native\cuda-sm75" 2> "%SRC%ptxas_report.txt"
type "%SRC%ptxas_report.txt"
if errorlevel 1 (echo STOP: nvcc failed & exit /b 1)
echo [PASS] built %BIN%\g1b_bench.exe
exit /b 0
