@echo off
cd /d "%~dp0"

echo ========================================
echo   Pull from GitHub
echo ========================================
echo.

git rev-parse --is-inside-work-tree >nul 2>&1
if errorlevel 1 (
    echo [ERROR] This folder is not a Git repository.
    pause
    exit /b 1
)

for /f "delims=" %%b in ('git branch --show-current 2^>nul') do set "BRANCH=%%b"
if "%BRANCH%"=="" set "BRANCH=main"
echo Branch: %BRANCH%
echo.

echo Pulling latest changes from origin/%BRANCH%...
git pull --rebase origin %BRANCH%
if errorlevel 1 (
    echo.
    echo [ERROR] Pull failed. Resolve any conflicts and try again.
    pause
    exit /b 1
)

echo.
echo Pull complete!
pause
