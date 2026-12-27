#!/bin/bash
# Double-click this file on macOS to verify EvalForge end to end:
# creates .venv if needed, installs the project, runs the test suite
# and a smoke test, then prints how to start the API and dashboard.

cd "$(dirname "$0")" || exit 1

echo "==============================================="
echo " EvalForge verification"
echo " Folder: $(pwd)"
echo "==============================================="

fail() {
    echo ""
    echo "RESULT: FAIL - $1"
    echo "Copy the error above and share it if you need help."
    read -r -p "Press Enter to close..."
    exit 1
}

if [ ! -d ".venv" ]; then
    echo ""
    echo "Creating virtual environment (.venv)..."
    python3 -m venv .venv || fail "could not create .venv (is Python 3.11+ installed?)"
fi

# shellcheck disable=SC1091
source .venv/bin/activate || fail "could not activate .venv"

echo ""
echo "Installing EvalForge (editable) with dev dependencies..."
python -m pip install --upgrade pip >/dev/null || fail "pip upgrade failed"
python -m pip install -e ".[dev]" || fail "pip install failed"

echo ""
echo "Running test suite (python -m pytest -q)..."
python -m pytest -q || fail "tests failed"

echo ""
echo "Running smoke test..."
python scripts/smoke_test.py || fail "smoke test failed"

echo ""
echo "==============================================="
echo " RESULT: PASS - EvalForge is working."
echo "==============================================="
echo ""
echo "To start the API (then open http://127.0.0.1:8000/docs):"
echo "  cd \"$(pwd)\""
echo "  source .venv/bin/activate"
echo "  uvicorn evalforge.api:app --reload"
echo ""
echo "To start the dashboard:"
echo "  cd \"$(pwd)\""
echo "  source .venv/bin/activate"
echo "  streamlit run app/evalforge/dashboard.py"
echo ""
read -r -p "Press Enter to close..."
