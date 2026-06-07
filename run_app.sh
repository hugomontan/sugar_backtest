#!/usr/bin/env bash
# Cockpit de Hedge — Açúcar SB=F
# Uso: ./run_app.sh

set -e
cd "$(dirname "$0")"

if [ ! -x ".venv/bin/python" ]; then
    echo "[setup] Criando ambiente virtual..."
    python3 -m venv .venv
    echo "[setup] Instalando dependências (pode demorar ~2 minutos)..."
    .venv/bin/python -m pip install --quiet --upgrade pip
    .venv/bin/python -m pip install --quiet -r requirements.txt
fi

echo ""
echo "============================================================"
echo " Cockpit de Hedge — Açúcar SB=F"
echo " Abrindo em http://localhost:8501"
echo " Ctrl+C para encerrar"
echo "============================================================"
echo ""

exec .venv/bin/python -m streamlit run app.py --browser.gatherUsageStats false
