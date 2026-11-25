@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"

echo ========================================
echo   Push to GitHub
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

git status -s
for /f "delims=" %%i in ('git status --porcelain') do set "HAS_CHANGES=1"

if defined HAS_CHANGES (
    set "MSG=Update: %DATE% %TIME%"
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
echo Pushing to origin/%BRANCH%...
git push origin %BRANCH%
if errorlevel 1 (
    echo.
    echo [ERROR] Push failed.
    pause
    exit /b 1
)

echo.
echo Push complete!
pause
