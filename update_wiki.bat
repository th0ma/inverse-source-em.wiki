@echo off
echo ============================================
echo   GitHub Wiki Smart Sync Utility
echo ============================================
echo.

REM --- Step 1: Pull latest changes ---
echo [1/4] Checking for remote updates...
git fetch

echo.
echo Comparing local and remote...
git status -uno | findstr /C:"behind" >nul
if %errorlevel%==0 (
    echo Remote changes detected. Pulling...
    git pull
) else (
    echo No remote updates.
)

echo.
REM --- Step 2: Check for local changes ---
echo [2/4] Checking for local modifications...
git status --porcelain > temp_git_status.txt

for /f %%i in (temp_git_status.txt) do (
    set LOCAL_CHANGES=true
)

if not defined LOCAL_CHANGES (
    echo No local changes detected.
    del temp_git_status.txt
    goto push_check
)

echo Local changes found:
type temp_git_status.txt
del temp_git_status.txt

echo.
REM --- Step 3: Commit local changes ---
echo [3/4] Staging changes...
git add .

echo.
set /p msg="Enter commit message: "
if "%msg%"=="" set msg=Update wiki

echo Committing...
git commit -m "%msg%"

echo.
:push_check
REM --- Step 4: Push only if new commits exist ---
echo [4/4] Checking if push is needed...
git status | findstr /C:"ahead" >nul
if %errorlevel%==0 (
    echo New commits detected. Pushing...
    git push
    echo Push complete.
) else (
    echo Nothing to push.
)

echo.
echo ============================================
echo   Sync Complete
echo ============================================
pause
