call "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
set "PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5\bin;%PATH%"
set "CUDAToolkit_ROOT=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5"
cl /nologo /std:c17 /O2 /W3 /Fo"C:\Beast\runtime\tools\n2-ceilings\bin\\" "C:\Beast\runtime\tools\n2-ceilings\ddr5_bench.c" /Fe:"C:\Beast\runtime\tools\n2-ceilings\bin\ddr5_bench.exe"
if errorlevel 1 exit /b 1
cl /nologo /std:c17 /O2 /W3 /Fo"C:\Beast\runtime\tools\n2-ceilings\bin\\" "C:\Beast\runtime\tools\n2-ceilings\nvme_bench.c" /Fe:"C:\Beast\runtime\tools\n2-ceilings\bin\nvme_bench.exe"
if errorlevel 1 exit /b 1
nvcc -arch=sm_75 -O3 "C:\Beast\runtime\tools\n2-ceilings\cuda_bench.cu" -o "C:\Beast\runtime\tools\n2-ceilings\bin\cuda_bench.exe" -lcublas
if errorlevel 1 exit /b 1
exit /b 0
