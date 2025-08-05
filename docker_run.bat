@echo off
setlocal

REM Host paths (edit if needed)
set INPUT_DIR=%CD%\photos
set OUTPUT_DIR=%CD%\output
set MLRUNS_DIR=%CD%\mlruns

if not exist "%OUTPUT_DIR%" mkdir "%OUTPUT_DIR%"
if not exist "%MLRUNS_DIR%" mkdir "%MLRUNS_DIR%"

REM Run container
docker run --rm ^
  -p 8000:8000 ^
  -p 5000:5000 ^
  -e USE_GPU=0 ^
  -v "%INPUT_DIR%":/data ^
  -v "%OUTPUT_DIR%":/app/output ^
  -v "%MLRUNS_DIR%":/app/mlruns ^
  trufor

echo.
echo Container started. Open http://localhost:8000 to run models.
echo MLflow artifacts stored in %MLRUNS_DIR%.
endlocal
