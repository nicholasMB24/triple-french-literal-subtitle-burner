#!/bin/bash
# Double-click to install or update everything the app needs, then check that it works.
cd "$(dirname "$0")/.." || exit 1
echo "== Installing packages into the project's venv (this can take 5-15 minutes) =="
venv/bin/python -m pip install --upgrade pip
venv/bin/python -m pip install -r requirements.txt || { echo; echo "INSTALL FAILED - copy the text above and send it to Claude."; read -n 1 -s -r -p "Press any key to close"; exit 1; }
echo
echo "== Checking setup =="
venv/bin/python tests/check_setup.py
echo
read -n 1 -s -r -p "Finished. Press any key to close this window."
