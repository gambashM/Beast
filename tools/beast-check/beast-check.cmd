@echo off
rem beast-check wrapper: runs the CLI from this directory with stdlib Python.
setlocal
cd /d "%~dp0"
python -m beast_check.cli %*
endlocal