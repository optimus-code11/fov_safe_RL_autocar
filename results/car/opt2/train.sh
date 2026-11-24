#!/bin/bash
# Opt2 (kestabilan): basis varian car_opt_a + CAPS (Mysore dkk. 2021) atau filter orde-1 perintah setir.
# Jalankan dari folder fov_safe_rl.  bash results/car/opt2/train.sh "<varian...>" "<seed...>"
#   screening: bash results/car/opt2/train.sh "t05s05 t05s2 t2s05 t2s2 f03 f05" "1 2"
#   5 seed varian terbaik: bash results/car/opt2/train.sh "<terbaik>" "3 4 5"
C="--preset car_opt --symmetric --total-steps 2000000 --threads 1 --no-fov-terminate --blind --lambda-mode pid --kp 0.1 --ki 0.02 --err-norm abs --e-ref 0.03 --psi-ref-deg 10 --w-dact 100 --w-alpha 1 --err-source det_clean --cost-limit 13.9 --save-every 25"
declare -A W=(
  [t05s05]="--caps-t 0.5 --caps-s 0.5"
  [t05s2]="--caps-t 0.5 --caps-s 2"
  [t2s05]="--caps-t 2 --caps-s 0.5"
  [t2s2]="--caps-t 2 --caps-s 2"
  [f03]="--act-filter-beta 0.3"
  [f05]="--act-filter-beta 0.5"
)
for v in $1; do
  for s in $2; do
    out=runs/car_opt2_${v}_s${s}
    [ -e "$out" ] && { echo "SKIP $out (sudah ada)"; continue; }
    mkdir -p $out
    python ppo_lagrangian.py $C ${W[$v]} --seed $s --out $out > $out/train.log 2>&1 &
  done
done
wait
