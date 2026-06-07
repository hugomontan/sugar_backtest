@echo off
REM Cockpit de Hedge - Açúcar SB=F
REM Duplo-clique neste arquivo para abrir o painel no navegador.

cd /d "%~dp0"

REM Cria venv se ainda não existir
if not exist ".venv\Scripts\python.exe" (
    echo [setup] Criando ambiente virtual...
    python -m venv .venv
    if errorlevel 1 (
        echo ERRO: Python 3 nao encontrado. Instale em https://python.org
        pause
        exit /b 1
    )
    echo [setup] Instalando dependencias (pode demorar ~2 minutos na primeira vez)...
    ".venv\Scripts\python.exe" -m pip install --quiet --upgrade pip
    ".venv\Scripts\python.exe" -m pip install --quiet -r requirements.txt
)

echo.
echo ============================================================
echo  Cockpit de Hedge - Acucar SB=F
echo  O navegador vai abrir em http://localhost:8501
echo  Para fechar, volte aqui e aperte Ctrl+C
echo ============================================================
echo.

".venv\Scripts\python.exe" -m streamlit run app.py --browser.gatherUsageStats false
pause
