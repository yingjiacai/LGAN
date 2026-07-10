#!/bin/bash
#
# setup.sh — Idempotent environment setup for lgan4
#
# Usage:
#   bash setup.sh                  # check deps, create venv, install everything
#   bash setup.sh --check-only     # only check system dependencies, don't install
#
# What it does:
#   1. Checks for system build tools (cmake, g++, python3-dev)
#   2. Creates a Python virtual environment at ./venv/
#   3. Installs Python packages from requirements.txt
#   4. Installs OpenSpiel (with pre-flight checks and clear error messages)
#   5. Verifies all imports work

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="$SCRIPT_DIR/venv"
CHECK_ONLY=false

for arg in "$@"; do
    case "$arg" in
        --check-only) CHECK_ONLY=true ;;
        *) echo "Unknown option: $arg"; exit 1 ;;
    esac
done

# ──────────────────────────────────────────────
# Phase 1: System dependency check
# ──────────────────────────────────────────────
echo "========================================"
echo "Phase 1: Checking system build tools"
echo "========================================"

MISSING=()

check_cmd() {
    if command -v "$1" &>/dev/null; then
        echo "  [OK] $1 found: $(command -v "$1")"
        return 0
    else
        echo "  [MISSING] $1"
        MISSING+=("$1")
        return 1
    fi
}

check_cmd cmake
check_cmd g++ || check_cmd gcc-c++
check_cmd python3

# Check python3-dev / python3 headers
PYTHON_VERSION=$(python3 -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')
if python3 -c 'import sysconfig; print(sysconfig.get_config_var("INCLUDEPY"))' &>/dev/null; then
    PY_INCLUDE=$(python3 -c 'import sysconfig; print(sysconfig.get_config_var("INCLUDEPY"))')
    if [ -d "$PY_INCLUDE" ]; then
        echo "  [OK] Python dev headers found: $PY_INCLUDE"
    else
        echo "  [MISSING] python${PYTHON_VERSION}-dev (or python3-dev)"
        MISSING+=("python${PYTHON_VERSION}-dev")
    fi
else
    echo "  [MISSING] python${PYTHON_VERSION}-dev (or python3-dev)"
    MISSING+=("python${PYTHON_VERSION}-dev")
fi

if [ ${#MISSING[@]} -gt 0 ]; then
    echo ""
    echo "ERROR: Missing system dependencies: ${MISSING[*]}"
    echo ""
    echo "Install them with your system package manager:"
    echo ""
    if command -v apt &>/dev/null; then
        echo "  sudo apt update"
        echo "  sudo apt install -y cmake g++ python3-dev python3-venv"
    elif command -v dnf &>/dev/null; then
        echo "  sudo dnf install -y cmake gcc-c++ python3-devel"
    elif command -v yum &>/dev/null; then
        echo "  sudo yum install -y cmake gcc-c++ python3-devel"
    else
        echo "  (Could not detect package manager. Please install: cmake, g++, python3-dev/python3-devel)"
    fi
    exit 1
fi

if $CHECK_ONLY; then
    echo ""
    echo "All system dependencies present. (--check-only, stopping here.)"
    exit 0
fi

# ──────────────────────────────────────────────
# Phase 2: Virtual environment
# ──────────────────────────────────────────────
echo ""
echo "========================================"
echo "Phase 2: Virtual environment"
echo "========================================"

if [ -d "$VENV_DIR" ]; then
    echo "  [SKIP] venv already exists at $VENV_DIR"
else
    echo "  Creating venv at $VENV_DIR ..."
    python3 -m venv "$VENV_DIR"
    echo "  [OK] venv created"
fi

# Activate
source "$VENV_DIR/bin/activate"
echo "  Using: $(which python)"

# Upgrade pip
pip install --upgrade pip --quiet
echo "  [OK] pip upgraded"

# ──────────────────────────────────────────────
# Phase 3: Python packages
# ──────────────────────────────────────────────
echo ""
echo "========================================"
echo "Phase 3: Python packages (requirements.txt)"
echo "========================================"

pip install -r "$SCRIPT_DIR/requirements.txt"
echo "  [OK] Core packages installed"

# ──────────────────────────────────────────────
# Phase 4: OpenSpiel
# ──────────────────────────────────────────────
echo ""
echo "========================================"
echo "Phase 4: OpenSpiel"
echo "========================================"

if python -c "import pyspiel" 2>/dev/null; then
    OPENSPIEL_VER=$(python -c "import pyspiel; print(getattr(pyspiel, '__version__', 'unknown'))" 2>/dev/null || echo "unknown")
    echo "  [SKIP] OpenSpiel already installed (version: $OPENSPIEL_VER)"
else
    echo "  Installing open_spiel (this compiles C++ code, may take a few minutes)..."
    echo "  If this fails, see: https://github.com/deepmind/open_spiel/blob/master/docs/install.md"
    if pip install open_spiel; then
        echo "  [OK] OpenSpiel installed"
    else
        echo ""
        echo "ERROR: OpenSpiel installation failed."
        echo ""
        echo "Common causes:"
        echo "  - Missing Python dev headers (python3-dev / python3-devel)"
        echo "  - Old cmake version (need >= 3.10)"
        echo "  - Insufficient memory for compilation"
        echo ""
        echo "Manual install:"
        echo "  git clone https://github.com/deepmind/open_spiel.git"
        echo "  cd open_spiel"
        echo "  python3 -m pip install ."
        exit 1
    fi
fi

# ──────────────────────────────────────────────
# Phase 5: Verification
# ──────────────────────────────────────────────
echo ""
echo "========================================"
echo "Phase 5: Verification"
echo "========================================"

verify_import() {
    local module="$1"
    local import_stmt="$2"
    if python -c "$import_stmt" 2>/dev/null; then
        echo "  [OK] $module"
    else
        echo "  [FAIL] $module"
        return 1
    fi
}

ALL_OK=true

verify_import "torch"    "import torch; print('     ', torch.__version__)"  || ALL_OK=false
verify_import "ray"      "import ray; print('     ', ray.__version__)"      || ALL_OK=false
verify_import "numpy"    "import numpy; print('     ', numpy.__version__)"  || ALL_OK=false
verify_import "pandas"   "import pandas; print('     ', pandas.__version__)" || ALL_OK=false
verify_import "pyspiel"  "import pyspiel; print('     OK')"                 || ALL_OK=false
verify_import "src"      "import sys; sys.path.insert(0,'$SCRIPT_DIR'); from src import create_agent; print('     OK')" || ALL_OK=false

echo ""
if $ALL_OK; then
    echo "All checks passed! Environment is ready."
    echo ""
    echo "Activate with:  source venv/bin/activate"
    echo "Run experiments: python run_experiments.py --dry-run"
else
    echo "Some checks failed. Review output above."
    exit 1
fi
