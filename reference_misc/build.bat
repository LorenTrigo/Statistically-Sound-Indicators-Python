@echo off
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
cd /d "%~dp0build"
cl /nologo /O2 /EHsc /W1 /Fe:harness.exe ..\harness.cpp ..\..\C_PROGRAMS\Single\STATS.CPP ..\..\C_PROGRAMS\Single\QSORTD.CPP ..\..\C_PROGRAMS\Single\MEM64.CPP ..\..\C_PROGRAMS\ROC\RAND32.CPP
