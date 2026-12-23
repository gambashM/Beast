call "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
cl /nologo /std:c17 /O2 /W3 /Fo"C:\Beast\runtime\tools\n2-ceilings\bin\\" "C:\Beast\runtime\tools\n2-ceilings\bin\repro_io.c" "C:\Beast\runtime\native\io-c\beast_io.c" /Fe:"C:\Beast\runtime\tools\n2-ceilings\bin\repro_io.exe"
