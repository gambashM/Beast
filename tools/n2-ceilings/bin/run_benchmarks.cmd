@echo off
set "PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5\bin;%PATH%"
"%binDir%\ddr5_bench.exe" %1 "%resultsDir%\ddr5_bench.txt"
if errorlevel 1 exit /b 1
"%binDir%\nvme_bench.exe" %1 "%resultsDir%\nvme_bench.txt"
if errorlevel 1 exit /b 1
"%binDir%\cuda_bench.exe" %1 "%resultsDir%\cuda_bench.txt"
if errorlevel 1 exit /b 1
