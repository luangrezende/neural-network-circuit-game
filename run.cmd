@echo off
rem Abre o simulador. Argumentos vao direto para o main.py, ex.: run.cmd --track original --algo es
cd /d "%~dp0"
where uv >nul 2>nul
if %errorlevel%==0 (
    uv run --no-project --with-requirements requirements.txt python main.py %*
) else (
    python main.py %*
)
