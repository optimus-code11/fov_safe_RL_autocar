#!/bin/bash
# Opt3: preset car_n3 (noise kondisi nyata R1/R2 + lock hilang >= 8 frame seperti Pi), CAPS spasial x w_dact, 3 seed per varian.
# Jalankan dari folder fov_safe_rl:  bash results/car/opt3/train.sh "<varian...>" "<seed...>"
#   semua: bash results/car/opt3/train.sh "cs1_wd100 cs1_wd200 cs2_wd100 cs2_wd200" "1 2 3"
# Argumen lain = perintah car_opt2_caps_s5 (preset car_opt -> car_n3, --cost-limit 13.9 -> 140.37).
# --cost-limit 140.37 = 0.95 x J_C Stanley k=1 di car_n3 (results/car/noise_dec/costs_car_n3.json, 300 episode).
# --caps-sigma per komponen obs v3 [he/(pi/4), alpha/30deg, cte/0.10, delta_sent, a_prev, v]: sd per frame log Stanley
#   R2 (jendela 0.5-9 s): dHE 2.97 deg, dalpha 1.50 deg, dCTE 1.21 cm; komponen internal (delta_sent, a_prev, v) 0.
# Run yang sudah ada TIDAK ditimpa (SKIP).
PY=${PY:-python}
C="--preset car_n3 --symmetric --total-steps 2000000 --threads 1 --no-fov-terminate --blind --lambda-mode pid --kp 0.1 --ki 0.02 --err-norm abs --e-ref 0.03 --psi-ref-deg 10 --w-alpha 1 --err-source det_clean --cost-limit 140.37 --caps-t 0.5 --caps-sigma 0.0661 0.0500 0.1215 0 0 0 --save-every 25"
declare -A W=(
  [cs1_wd100]="--caps-s 1.0 --w-dact 100"
  [cs1_wd200]="--caps-s 1.0 --w-dact 200"
  [cs2_wd100]="--caps-s 2.0 --w-dact 100"
  [cs2_wd200]="--caps-s 2.0 --w-dact 200"
)
for v in $1; do
  for s in $2; do
    out=runs/car_n3_${v}_s${s}
    [ -e "$out" ] && { echo "SKIP $out (sudah ada)"; continue; }
    mkdir -p $out
    $PY ppo_lagrangian.py $C ${W[$v]} --seed $s --out $out > $out/train.log 2>&1 &
  done
done
wait
