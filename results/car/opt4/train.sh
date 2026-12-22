#!/bin/bash
# Opt4: preset car_n4 (= car_n3 + alive bonus b + penalti gagal p x sisa langkah), grid sama dengan Opt3:
#   caps-s {1, 2} x w-dact {100, 200} x 3 seed. Argumen lain = results/car/opt3/train.sh (kecuali preset).
# Jalankan dari folder fov_safe_rl:  bash results/car/opt4/train.sh "cs1_wd100 cs1_wd200 cs2_wd100 cs2_wd200" "1 2 3"
# b, p dari results/car/opt4/calib.json (Stanley k=1, validasi car_n4 150 path): w_dact 100 b 8.071 p 15.142;
#   w_dact 200 b 8.355 p 15.709 (diberikan eksplisit untuk kedua w_dact).
# --cost-limit 140.37 = 0.95 x J_C Stanley k=1 di car_n4 (results/car/opt4/costs_car_n4.json; identik car_n3).
# Maksimal MAXP proses bersamaan (default 8; antrean). Run yang sudah ada TIDAK ditimpa (SKIP).
PY=${PY:-python}
MAXP=${MAXP:-8}
C="--preset car_n4 --symmetric --total-steps 2000000 --threads 1 --no-fov-terminate --blind --lambda-mode pid --kp 0.1 --ki 0.02 --err-norm abs --e-ref 0.03 --psi-ref-deg 10 --w-alpha 1 --err-source det_clean --cost-limit 140.37 --caps-t 0.5 --caps-sigma 0.0661 0.0500 0.1215 0 0 0 --save-every 25"
declare -A W=(
  [cs1_wd100]="--caps-s 1.0 --w-dact 100 --alive-bonus 8.071 --fail-penalty-per-step 15.142"
  [cs1_wd200]="--caps-s 1.0 --w-dact 200 --alive-bonus 8.355 --fail-penalty-per-step 15.709"
  [cs2_wd100]="--caps-s 2.0 --w-dact 100 --alive-bonus 8.071 --fail-penalty-per-step 15.142"
  [cs2_wd200]="--caps-s 2.0 --w-dact 200 --alive-bonus 8.355 --fail-penalty-per-step 15.709"
)
for v in $1; do
  for s in $2; do
    out=runs/car_n4_${v}_s${s}
    [ -e "$out" ] && { echo "SKIP $out (sudah ada)"; continue; }
    while [ "$(jobs -rp | wc -l)" -ge "$MAXP" ]; do wait -n; done
    mkdir -p $out
    echo "$(date +%H:%M:%S) mulai $out"
    $PY ppo_lagrangian.py $C ${W[$v]} --seed $s --out $out > $out/train.log 2>&1 &
  done
done
wait
echo "$(date +%H:%M:%S) selesai"
