#!/bin/sh
# Runs every experiment in order. SPLAT_TOOLS is only needed for script 08 (see README).
set -e
python3 00_download_scenes.py
for s in Skull Guitar Biker Lizard Racoon; do
  python3 01_scenes_and_views.py $s
  python3 03_statistics.py $s
  python3 04_sensitivity.py $s
done
python3 02_order_free.py
python3 05_tags_and_damage.py
python3 06_ablation.py
python3 07_speed.py
if [ -n "$SPLAT_TOOLS" ]; then python3 08_tools.py; fi
python3 09_special.py
python3 10_chi_nonces.py
python3 11_npcr8.py
python3 12_figures.py
python3 13_tables.py
