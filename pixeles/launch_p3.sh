#!/usr/bin/env bash
cd "$(dirname "$0")/.."            # raíz del repo
launch() {
  name=$1; shift
  tmux new-window -t dqn -n "$name" "cd $PWD && conda run --no-capture-output -n dqlgpu python pixeles/pixel_vec.py train $name $* --steps 25000000 --replay 150000 --lr-end 1e-5; bash"
  tmux new-window -t dqn -n "ev_$name" "cd $PWD && until grep -q 'Fin: alcanzados' runs/$name.log 2>/dev/null; do sleep 300; done; conda run --no-capture-output -n dqlgpu python pixeles/pixel_vec.py eval $name --games 30; bash"
  echo "$(date +%H:%M) lanzado $name"
}
launch p3_lrd_s11 --seed 11
launch p3_lrd_s12 --seed 12
until [ "$(grep -l 'Fin: alcanzados' runs/pv_lrd_s*.log 2>/dev/null | wc -l)" -ge 3 ]; do
  echo "$(date +%H:%M) esperando a que terminen pv_lrd_s1-s3..."; sleep 300
done
launch p3_lrd_s13 --seed 13
launch p3_lrd_s14 --seed 14
