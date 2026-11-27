@echo off
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
cd /d "%~dp0build"
cl /nologo /O2 /EHsc /W1 /FI"%~dp0nopause.h" /Fe:SINGLE.exe ..\..\C_PROGRAMS\Single\*.CPP
