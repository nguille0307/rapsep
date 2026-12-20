@echo off
rem rapsep: "rapsep" opens the prompt, "rapsep <link> -m -s" separates once and exits, "rapsep tui" opens the
rem full-screen app. Python: RAPSEP_PYTHON, else .venv next to this file, else %%USERPROFILE%%\.venvs\rapsep, else python.
setlocal
set "PY=%RAPSEP_PYTHON%"
if not defined PY if exist "%~dp0.venv\Scripts\python.exe" set "PY=%~dp0.venv\Scripts\python.exe"
if not defined PY if exist "%USERPROFILE%\.venvs\rapsep\Scripts\python.exe" set "PY=%USERPROFILE%\.venvs\rapsep\Scripts\python.exe"
if not defined PY set "PY=python"
"%PY%" "%~dp0rapsep\cli.py" %*
