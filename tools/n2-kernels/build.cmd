@echo off
REM N2-1 Step 3 G-3b: build the standalone kernel ceiling bench.
REM Compiles native/kernels-cpu/bn_kernels.c (AVX-512) + tools/n2-kernels/kernel_bench.c
REM with the SAME flags beast-ffi/build.rs uses for the kernel lib, and links
REM kernel_bench.exe. Std-only (vswhere -> vcvars64 -> cl), no third-party deps.
setlocal
set "ROOT=%~dp0..\.."
set "BIN=%ROOT%\tools\n2-kernels\bin"
if not exist "%BIN%" mkdir "%BIN%"

set "VCBAT=C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat"
if not exist "%VCBAT%" (
  for /f "usebackq tokens=*" %%p in (`"C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VSPATH=%%p"
  set "VCBAT=%VSPATH%\VC\Auxiliary\Build\vcvars64.bat"
)
call "%VCBAT%" >nul 2>&1

set "COMMON=/nologo /std:c17 /O2 /W3 /MD /arch:AVX512 /I%ROOT%\native\kernels-cpu /c"
pushd "%BIN%"
cl %COMMON% /Fo:kb_bench.obj "%ROOT%\tools\n2-kernels\kernel_bench.c"
if errorlevel 1 ( popd & endlocal & exit /b 1 )
cl %COMMON% /Fo:bn_kernels.obj "%ROOT%\native\kernels-cpu\bn_kernels.c"
if errorlevel 1 ( popd & endlocal & exit /b 1 )
link /nologo /SUBSYSTEM:CONSOLE /OUT:kernel_bench.exe kb_bench.obj bn_kernels.obj
set RC=%errorlevel%
popd
endlocal & exit /b %RC%