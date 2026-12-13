#!/bin/bash
# Re-run a saved test clip. By default reuses its saved transcription (about a minute),
# to see the effect of changes to subtitles/translation. Answer "n" to transcribe it again
# (3-4 minutes) - e.g. to test speed or changes to the listening steps.
cd "$(dirname "$0")/.." || exit 1
clips=(tests/clips/*.mkv)
for i in "${!clips[@]}"; do echo "  $((i+1)). $(basename "${clips[$i]}")"; done
read -p "Clip number: " n
clip="${clips[$((n-1))]}"
[ -f "$clip" ] || { echo "No such clip."; read -n 1 -s; exit 1; }
read -p "Reuse its saved transcription? (Enter = yes, n = transcribe again): " r
if [ "$r" = "n" ] || [ "$r" = "N" ]; then reuse=""; else reuse="--reuse"; fi
venv/bin/python tests/run_v6.py --clip "$clip" $reuse 2>&1 | tee tests/output/last_retest_log.txt
echo; read -n 1 -s -r -p "Finished. Press any key to close this window."
