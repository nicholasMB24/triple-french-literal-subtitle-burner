#!/bin/bash
# Double-click to start the Translation App and open it in your browser.
# Keep this window open while you use the app; close it to stop the app.
cd "$(dirname "$0")/.." || exit 1

OLD=$(lsof -ti tcp:8000 -sTCP:LISTEN 2>/dev/null)
if [ -n "$OLD" ]; then
  echo "An older copy of the app is already running on port 8000 - stopping it first..."
  kill $OLD 2>/dev/null; sleep 2
  OLD=$(lsof -ti tcp:8000 -sTCP:LISTEN 2>/dev/null)
  [ -n "$OLD" ] && { kill -9 $OLD 2>/dev/null; sleep 1; }
fi

(sleep 3 && open "http://127.0.0.1:8000") &
echo "Starting the Translation App at http://127.0.0.1:8000 ..."
echo "(Close this window to stop it.)"
venv/bin/python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
