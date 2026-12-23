@echo off
rem beast-check-rs: invoke the Rust release executable from the repo tools dir.
setlocal
cd /d "%~dp0"
"%~dp0..\..\target\release\beast-check.exe" %*
endlocal