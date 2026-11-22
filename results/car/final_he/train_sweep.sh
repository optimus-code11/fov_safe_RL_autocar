#!/bin/bash
# Training ulang car_he: basis c3 (w_dact 100), sapuan (w_psi, w_alpha) x w_e, 3 seed. Jalankan dari folder fov_safe_rl.
# Batas cost dari results/car/final_he/costs_car_he.json (acuan Stanley k = 1.2, +15 %): d = 16.8, d_e = 150.3.
C="--preset car_he --symmetric --total-steps 2000000 --threads 1 --no-fov-terminate --blind --lambda-mode pid --kp 0.1 --ki 0.02 --e-max 0.04 --err-norm abs --e-ref 0.03 --psi-ref-deg 10 --w-dact 100 --cost-limit 16.8 --cost-limit-e 150.3 --save-every 25"
declare -A W=(
  [a1]="--w-psi 2 --w-alpha 2 --w-e 2"
  [a2]="--w-psi 3 --w-alpha 4 --w-e 2"
  [a3]="--w-psi 4 --w-alpha 6 --w-e 2"
  [b1]="--w-psi 2 --w-alpha 2 --w-e 1.5"
  [b2]="--w-psi 3 --w-alpha 4 --w-e 1.5"
  [b3]="--w-psi 4 --w-alpha 6 --w-e 1.5"
)
for v in a1 a2 a3 b1 b2 b3; do
  for s in 1 2 3; do
    out=runs/car_he_${v}_s${s}
    [ -e "$out" ] && { echo "SKIP $out (sudah ada)"; continue; }
    mkdir -p $out
    python ppo_lagrangian.py $C ${W[$v]} --seed $s --out $out > $out/train.log 2>&1 &
  done
done
wait
