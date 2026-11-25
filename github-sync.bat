@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"

echo ========================================
echo   GitHub One-Click Sync (Pull ^& Push)
echo ========================================
echo.

git rev-parse --is-inside-work-tree >nul 2>&1
if errorlevel 1 (
    echo [ERROR] This folder is not a Git repository.
    echo Run "git init" and add a remote first.
    echo.
    pause
    exit /b 1
)

for /f "delims=" %%b in ('git branch --show-current 2^>nul') do set "BRANCH=%%b"
if "%BRANCH%"=="" set "BRANCH=main"
echo Branch: %BRANCH%
echo.

echo [1/3] Pulling latest changes from origin/%BRANCH%...
git pull --rebase origin %BRANCH%
if errorlevel 1 (
    echo.
    echo [ERROR] Pull failed. Resolve any conflicts and try again.
    pause
    exit /b 1
)

echo.
echo [2/3] Checking for local changes...
git status -s
for /f "delims=" %%i in ('git status --porcelain') do set "HAS_CHANGES=1"

if defined HAS_CHANGES (
    for /f "tokens=1-4 delims=/ " %%a in ('date /t') do set "TODAY=%%d-%%b-%%c"
    set "MSG=Sync: %DATE% %TIME%"
    echo Staging and committing changes...
    git add -A
    git commit -m "!MSG!"
    if errorlevel 1 (
        echo [ERROR] Commit failed.
        pause
        exit /b 1
    )
) else (
    echo No local changes to commit.
)

echo.
echo [3/3] Pushing to origin/%BRANCH%...
git push origin %BRANCH%
if errorlevel 1 (
    echo.
    echo [ERROR] Push failed.
    pause
    exit /b 1
)

echo.
echo ========================================
echo   Sync complete!
echo ========================================
pause
