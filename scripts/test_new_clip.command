#!/bin/bash
# Pick an episode, cut a dialogue-heavy 3 minutes, and run the full v6 test on it.
cd "$(dirname "$0")/.." || exit 1
venv/bin/python tests/sample_clip.py 2>&1 | tee tests/output/last_new_clip_log.txt
echo; read -n 1 -s -r -p "Finished. Press any key to close this window."
