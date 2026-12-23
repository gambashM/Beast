call "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
cl /nologo /std:c17 /O2 /W3 /Fo"C:\Beast\runtime\tools\n2-ceilings\bin\\" "C:\Beast\runtime\native\io-c\beast_io.c" "C:\Beast\runtime\tools\n2-ceilings\io_lib_bench.c" /Fe:"C:\Beast\runtime\tools\n2-ceilings\bin\io_lib_bench.exe"
if errorlevel 1 exit /b 1
exit /b 0
