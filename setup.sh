#!/bin/bash
# One-time setup: virtual environment, packages, tests.   bash setup.sh
set -e
cd "$(dirname "$0")"

case "$PWD" in
  *"/Desktop/"*|*"/Documents/"*)
    echo "WARNING: this folder is inside Desktop or Documents, which iCloud may sync; that breaks installs."
    echo "Move it first:  mkdir -p ~/projects && mv \"$PWD\" ~/projects/ && cd ~/projects/$(basename "$PWD") && bash setup.sh"
    read -r -p "Continue anyway? [y/N] " ans
    [[ "$ans" == "y" || "$ans" == "Y" ]] || exit 1 ;;
esac

PY=$(command -v python3 || true)
[[ -n "$PY" ]] || { echo "python3 not found. Install Python 3.10+ first."; exit 1; }
"$PY" -c 'import sys; assert sys.version_info >= (3, 10)' || { echo "Need Python 3.10+, found $("$PY" --version)"; exit 1; }
echo "Using $("$PY" --version) at $PY"

[[ -x .venv/bin/python ]] || "$PY" -m venv .venv
PIP=".venv/bin/python -m pip"
$PIP install --quiet --upgrade pip

echo "Installing core packages"
$PIP install --quiet -e ".[serve,dev]"

# Optional libraries one at a time, so one missing wheel (e.g. on a brand-new Python) doesn't block the rest
skipped=()
for pkg in lightgbm xgboost catboost optuna shap mlflow evidently kaggle; do
  if $PIP install --quiet "$pkg" >/dev/null 2>&1; then echo "  + $pkg"; else echo "  - $pkg (skipped: no wheel for this Python)"; skipped+=("$pkg"); fi
done

if [[ "$(uname)" == "Darwin" ]] && ! ls /opt/homebrew/opt/libomp/lib/libomp.dylib /usr/local/opt/libomp/lib/libomp.dylib >/dev/null 2>&1; then
  echo "NOTE: LightGBM/XGBoost need OpenMP on a Mac:  brew install libomp"
fi

echo "Running tests"
.venv/bin/python -m pytest -q

echo
echo "Setup complete."
[[ ${#skipped[@]} -eq 0 ]] || echo "Skipped: ${skipped[*]} (the project falls back automatically; see README)."
echo "Next:"
echo "  source .venv/bin/activate"
echo "  fraud demo        # full pipeline on synthetic data, ~2-5 minutes"
echo "  fraud serve       # then open http://localhost:8000"
