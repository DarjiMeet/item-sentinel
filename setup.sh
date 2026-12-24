#!/usr/bin/env bash
# One-shot setup on a fresh Linux machine: venv, PyTorch, model weights, dashboard build.
#
#   ./setup.sh          GPU (CUDA 12.4) build if an NVIDIA driver is present, else CPU
#   ./setup.sh --gpu    force the CUDA build
#   ./setup.sh --cpu    force the CPU-only build
#
# Re-running is safe: existing venv, weights and dashboard build are reused.
set -euo pipefail
cd "$(dirname "$0")"

mode=auto
case "${1:-}" in
  --gpu) mode=gpu ;;
  --cpu) mode=cpu ;;
  "") ;;
  *) echo "usage: $0 [--gpu|--cpu]" >&2; exit 2 ;;
esac
if [ "$mode" = auto ]; then
  if command -v nvidia-smi >/dev/null && nvidia-smi -L >/dev/null 2>&1; then mode=gpu; else mode=cpu; fi
fi

py=${PYTHON:-python3}
"$py" -c 'import sys; v = sys.version_info[:2]; sys.exit(0 if (3, 9) <= v <= (3, 12) else f"Python 3.9-3.12 required, found {v[0]}.{v[1]}")'

echo "== PyTorch build: $mode"
[ "$mode" = gpu ] && nvidia-smi --query-gpu=name,driver_version,compute_cap --format=csv,noheader || true

[ -x venv/bin/python ] || "$py" -m venv venv
venv/bin/pip install -q --upgrade pip
if [ "$mode" = gpu ]; then
  venv/bin/pip install -r backend/requirements-gpu.txt --extra-index-url https://download.pytorch.org/whl/cu124
else
  venv/bin/pip install -r backend/requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
fi

echo "== Model weights"
(cd backend && ../venv/bin/python scripts/download_models.py)

echo "== Dashboard"
if command -v npm >/dev/null; then
  (cd frontend && npm install --no-audit --no-fund && npm run build)
elif [ -f frontend/dist/index.html ]; then
  echo "npm not found; using the existing frontend/dist build"
else
  echo "WARNING: npm not found and no frontend/dist build; install Node.js 18+ and re-run" >&2
fi

echo "== Self-check"
(cd backend && ../venv/bin/python scripts/selfcheck.py -n 5)
device=$(cd backend && ../venv/bin/python -c 'from app.vision.device import resolve_device; print(resolve_device("auto"))' 2>/dev/null)
if [ "$mode" = gpu ] && [ "$device" = cpu ]; then
  echo "WARNING: CUDA PyTorch is installed but the GPU is not usable (needs compute capability 5.0+" >&2
  echo "         and NVIDIA driver 525+). The app will run on the CPU." >&2
fi

echo
echo "Done (inference device: $device). Start the app with:"
echo "  cd backend && ../venv/bin/uvicorn app.main:create_app --factory --port 8000 --timeout-graceful-shutdown 3 --ws-per-message-deflate false"
echo "then open http://localhost:8000"
