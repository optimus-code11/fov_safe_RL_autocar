#!/bin/bash
# Tahap 2: 6 kombinasi x 3 seed, paralel. Jalankan dari folder fov_safe_rl.
C="--preset car_final --symmetric --total-steps 2000000 --threads 1 --no-fov-terminate --blind --lambda-mode pid --kp 0.1 --ki 0.02 --e-max 0.04 --err-norm abs --e-ref 0.03 --psi-ref-deg 10 --cost-limit 16.2 --cost-limit-e 24.7 --save-every 25"
declare -A W=(
  [c1]="--w-dact 30 --w-alpha 1"
  [c2]="--w-dact 30 --w-alpha 3"
  [c3]="--w-dact 100 --w-alpha 1"
  [c4]="--w-dact 100 --w-alpha 3"
  [c5]="--w-dact 30 --w-alpha 3 --w-psi 3"
  [c6]="--w-dact 30 --w-alpha 3 --w-e 3"
)
for v in c1 c2 c3 c4 c5 c6; do
  for s in 1 2 3; do
    out=runs/car_final_${v}_s${s}
    [ -e "$out" ] && { echo "SKIP $out (sudah ada)"; continue; }
    mkdir -p $out
    python ppo_lagrangian.py $C ${W[$v]} --seed $s --out $out > $out/train.log 2>&1 &
  done
done
wait
