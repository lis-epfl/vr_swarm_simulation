@echo off
rem NASA-TLX survey: double-click this after the participant's last Unity trial.
rem It finds the participant from the newest Unity run and opens the survey page.
rem Needs Python 3.7 or later (standard library only). Arguments pass through, e.g. --keep.
setlocal
where python >nul 2>nul
if %errorlevel%==0 (set "PY=python") else (set "PY=py -3")
%PY% "%~dp0nasa_tlx.py" %*
if errorlevel 1 pause
