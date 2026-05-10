#!/bin/bash
# Run backend and frontend in parallel.
# Requires: backend/.env with ANTHROPIC_API_KEY and OPENAI_API_KEY.
set -e
cd "$(dirname "$0")"

if [ ! -f backend/.env ]; then
  echo "ERROR: backend/.env not found. Copy backend/.env.example to backend/.env and fill in the API keys."
  exit 1
fi

trap 'kill 0' SIGINT SIGTERM EXIT

(cd backend && .venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload) &
BACKEND_PID=$!

(cd web && npm run dev) &
WEB_PID=$!

echo
echo "  backend: http://127.0.0.1:8000  (pid $BACKEND_PID)"
echo "  web:     http://127.0.0.1:3000  (pid $WEB_PID)"
echo

wait
