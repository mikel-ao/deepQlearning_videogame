"""
Encadena P3 sin nadie delante: espera a que estén las evaluaciones de P2, elige la ganadora con una regla fija
y lanza P3 (entrenamientos largos de la ganadora) en tmux, cada uno con su evaluación automática al terminar.

Regla: media de las evaluaciones de 30 partidas a partir de 2M pasos (cuando ya han aprendido), por grupo:
    DQN normal      = px_dqn_s1, px_dqn_s2, pv_dqn_s3, pv_dqn_s4
    lr decreciente  = pv_lrd_s1, pv_lrd_s2, pv_lrd_s3
Gana lr decreciente solo si supera a DQN en más de un 5 %; si no, DQN normal (más simple).

Uso (Ubuntu, en una ventana de tmux, entorno dqlgpu):
    python chain_p3.py                     # comprueba cada 10 min; P3 = 2 semillas x 25M pasos
    python chain_p3.py --dry-run           # solo dice qué haría con lo que hay ahora
La decisión queda escrita en runs/p3_decision.txt
"""
import argparse
import csv
import os
import subprocess
import time
from datetime import datetime

DQN = ["px_dqn_s1", "px_dqn_s2", "pv_dqn_s3", "pv_dqn_s4"]
LRD = ["pv_lrd_s1", "pv_lrd_s2", "pv_lrd_s3"]


def rows(run):
    path = os.path.join("runs", f"{run}_snapshot_eval_g30.csv")
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [(int(r["episodio"]), float(r["media"])) for r in csv.DictReader(f)]


def complete(run, n_snaps):
    return len(rows(run)) >= n_snaps


def group_mean(runs, from_k):
    vals = [m for r in runs for k, m in rows(r) if k >= from_k]
    return sum(vals) / len(vals) if vals else float("nan"), len(vals)


def log(msg):
    line = f"{datetime.now():%Y-%m-%d %H:%M:%S}: {msg}"
    print(line, flush=True)
    with open(os.path.join("runs", "p3_decision.txt"), "a") as f:
        f.write(line + "\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--snaps", type=int, default=40, help="snapshots esperados por entrenamiento (10M / 250k)")
    p.add_argument("--from-k", type=int, default=2000, help="usar snapshots desde estos miles de pasos")
    p.add_argument("--p3-steps", type=int, default=25_000_000)
    p.add_argument("--p3-seeds", type=int, nargs="+", default=[11, 12])
    p.add_argument("--margin", type=float, default=0.05)
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()

    while True:
        missing = [r for r in DQN + LRD if not complete(r, a.snaps)]
        if not missing or a.dry_run:
            break
        print(f"{datetime.now():%H:%M} esperando evaluaciones de: {', '.join(missing)}", flush=True)
        time.sleep(600)

    m_dqn, n_dqn = group_mean(DQN, a.from_k)
    m_lrd, n_lrd = group_mean(LRD, a.from_k)
    lrd_wins = m_lrd > m_dqn * (1 + a.margin)
    winner, extra = ("lr decreciente", "--lr-end 1e-5") if lrd_wins else ("DQN normal", "")
    log(f"DQN normal: media {m_dqn:.0f} ({n_dqn} snapshots) | lr decreciente: media {m_lrd:.0f} ({n_lrd} snapshots)"
        f" -> gana {winner}")
    if a.dry_run:
        log("(dry-run: no se lanza nada)")
        return

    cwd = os.getcwd()
    for s in a.p3_seeds:
        name = f"p3_{'lrd' if lrd_wins else 'dqn'}_s{s}"
        train = (f"cd '{cwd}' && conda run --no-capture-output -n dqlgpu python pixel_vec.py train {name} --seed {s}"
                 f" --steps {a.p3_steps} --replay 150000 {extra}; bash")
        ev = (f"cd '{cwd}' && until grep -q 'Fin: alcanzados' runs/{name}.log 2>/dev/null; do sleep 300; done;"
              f" conda run --no-capture-output -n dqlgpu python pixel_vec.py eval {name} --games 30; bash")
        subprocess.run(["tmux", "new-window", "-t", "dqn", "-n", name, train], check=True)
        subprocess.run(["tmux", "new-window", "-t", "dqn", "-n", f"ev_{name}", ev], check=True)
        log(f"Lanzado {name}: {a.p3_steps:,} pasos {extra}".strip())


if __name__ == "__main__":
    main()
