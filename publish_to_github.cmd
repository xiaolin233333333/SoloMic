@echo off
setlocal
cd /d "%~dp0"

set REPO_NAME=SoloMic

where gh >nul 2>nul
if errorlevel 1 (
  echo [SoloMic] GitHub CLI gh is not installed.
  echo Install it first: winget install --id GitHub.cli
  pause
  exit /b 1
)

gh auth status >nul 2>nul
if errorlevel 1 (
  echo [SoloMic] GitHub CLI is not logged in.
  echo Run: gh auth login
  pause
  exit /b 1
)

git rev-parse --is-inside-work-tree >nul 2>nul
if errorlevel 1 (
  echo [SoloMic] This folder is not a Git repository.
  pause
  exit /b 1
)

git remote get-url origin >nul 2>nul
if not errorlevel 1 (
  echo [SoloMic] origin already exists. Pushing current branch...
  git push -u origin main
  pause
  exit /b %errorlevel%
)

echo [SoloMic] Creating public GitHub repository: %REPO_NAME%
gh repo create "%REPO_NAME%" --public --source . --remote origin --push
pause
