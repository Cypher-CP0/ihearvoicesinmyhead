@echo off
setlocal
cd /d "%~dp0"
title Relay - AWS SAM local
set "SAM_CLI_TELEMETRY=0"
set "AWS_EC2_METADATA_DISABLED=true"
set "AWS_DEFAULT_REGION=us-east-1"
set "AWS_CONFIG_FILE=%~dp0empty-local-config"
set "AWS_SHARED_CREDENTIALS_FILE=%~dp0empty-local-credentials"
set "AWS_PROFILE="
set "AWS_DEFAULT_PROFILE="
set "AWS_ACCESS_KEY_ID="
set "AWS_SECRET_ACCESS_KEY="
set "AWS_SESSION_TOKEN="
set "AWS_WEB_IDENTITY_TOKEN_FILE="
set "AWS_ROLE_ARN="
set "PYTHONUTF8=1"
set "SAM_EXE=sam"
if exist "..\sam-cli\Scripts\sam.exe" set "SAM_EXE=..\sam-cli\Scripts\sam.exe"
docker info --format "{{.OSType}}" 2>nul | findstr /i linux >nul
if errorlevel 1 (
    echo Start Docker Desktop in Linux container mode, then reopen this launcher.
    pause
    exit /b 1
)
netstat -an -p tcp | findstr /c:"127.0.0.1:3001 " | findstr /i "LISTENING" >nul
if not errorlevel 1 (
    echo Port 3001 is already in use. If Relay SAM is running, open Relay and select Qwen3 + SAM local.
    pause
    exit /b 1
)
echo Relay - local translation at http://127.0.0.1:3001
echo Keep this window open during the demo. Press Ctrl+C to stop.
call "%SAM_EXE%" local start-lambda --template template.yaml --host 127.0.0.1 --port 3001 --warm-containers EAGER --skip-pull-image
if errorlevel 1 pause
