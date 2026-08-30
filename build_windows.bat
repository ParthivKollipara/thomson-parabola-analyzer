@echo off
REM ============================================================
REM  Thomson Parabola Analyzer -- Windows standalone build
REM ============================================================
REM  Produces dist\ThomsonParabolaAnalyzer\ThomsonParabolaAnalyzer.exe
REM
REM  Usage:
REM      1. Open a command prompt in this folder (with your venv active)
REM      2. Run:  build_windows.bat
REM ============================================================

setlocal

echo Installing/upgrading build dependencies...
pip install --upgrade pyinstaller >nul
if errorlevel 1 goto :error

echo Cleaning previous build...
rmdir /s /q build 2>nul
rmdir /s /q dist 2>nul
del /q ThomsonParabolaAnalyzer.spec 2>nul

echo Building executable (this can take a few minutes)...
pyinstaller main.py ^
    --name ThomsonParabolaAnalyzer ^
    --windowed ^
    --noconfirm ^
    --add-data "resources;resources" ^
    --collect-all pyqtgraph ^
    --collect-all cv2 ^
    --hidden-import scipy.optimize ^
    --hidden-import scipy.optimize._minpack

if errorlevel 1 goto :error

echo.
echo ============================================================
echo Build complete: dist\ThomsonParabolaAnalyzer\ThomsonParabolaAnalyzer.exe
echo ============================================================
goto :eof

:error
echo.
echo Build FAILED. See the output above for details.
exit /b 1
