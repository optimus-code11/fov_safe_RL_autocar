#!/bin/bash
# Tahap 4: varian a/b/c x 3 seed, paralel. Jalankan dari folder fov_safe_rl.
# Basis c3: symmetric, obs v3, w_dact 100, error absolut (e_ref 0.03, psi_ref 10), cost lock (PID kp 0.1 ki 0.02).
# Semua varian: err_source = det_clean, preset car_opt (50 % S-curve + 50 % path acak car_final).
# d_L = 0.95 x J_C Stanley k=1.0 = 13.9 ; d_he = 0.95 x J_he Stanley k=1.0 = 1.976 (c: 0.9 x = 1.778)  (costs_car_opt.json)
# Tanpa cost CTE kedua (e_max): CTE hanya di reward (lihat opt_summary.md).
C="--preset car_opt --symmetric --total-steps 2000000 --threads 1 --no-fov-terminate --blind --lambda-mode pid --kp 0.1 --ki 0.02 --err-norm abs --e-ref 0.03 --psi-ref-deg 10 --w-dact 100 --err-source det_clean --cost-limit 13.9 --save-every 25"
HE="--w-psi 0 --w-alpha 0 --he-cost-mode quad --he-cost-ref-deg 10 --kp-he 1 --ki-he 0.2"
declare -A W=(
  [a]="--w-alpha 1"
  [b]="$HE --cost-limit-he 1.976"
  [c]="$HE --cost-limit-he 1.778"
)
for v in a b c; do
  for s in 1 2 3; do
    out=runs/car_opt_${v}_s${s}
    [ -e "$out" ] && { echo "SKIP $out (sudah ada)"; continue; }
    mkdir -p $out
    python ppo_lagrangian.py $C ${W[$v]} --seed $s --out $out > $out/train.log 2>&1 &
  done
done
wait
