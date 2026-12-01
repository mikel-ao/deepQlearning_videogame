"""
Selección final del mejor modelo, sin la "maldición del ganador".

1. Selección: los --top mejores snapshots según sus evaluaciones de 30 partidas (runs/p*_snapshot_eval_g30.csv).
2. Confirmación: cada uno se vuelve a evaluar con --games partidas NUEVAS (otras semillas, que no se usaron
   para elegirlo). Gana el mejor en esta segunda evaluación, y esa es la cifra que se publica.

Uso (entorno dqlgpu, con la GPU libre o casi):
    python pixeles/final_select.py                   # top 5, 100 partidas nuevas cada uno
    python pixeles/final_select.py --top 8 --games 100
Resultado: runs/final_selection.csv y copia del ganador en models/best_pixels.pt
"""
import argparse
import csv
import glob
import os
import shutil
import time

import numpy as np
import torch

from pixel_vec import ROOT, RUNS, NatureCNN, play_parallel

p = argparse.ArgumentParser()
p.add_argument("--top", type=int, default=5)
p.add_argument("--games", type=int, default=100)
p.add_argument("--seed", type=int, default=50_000, help="semillas distintas de las de selección (1000)")
a = p.parse_args()

cands = []
for path in glob.glob(os.path.join(RUNS, "p*_snapshot_eval_g30.csv")):
    name = os.path.basename(path)[: -len("_snapshot_eval_g30.csv")]
    with open(path) as f:
        for r in csv.DictReader(f):
            snap = os.path.join(RUNS, f"{name}_snapshots", f"step_{int(r['episodio']) * 1000:08d}.pt")
            if os.path.exists(snap):
                cands.append((float(r["media"]), name, int(r["episodio"]), snap))
cands.sort(reverse=True)
cands = cands[: a.top]
if not cands:
    raise SystemExit("No hay evaluaciones runs/p*_snapshot_eval_g30.csv")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
net = NatureCNN(6).to(device)
print(f"Reevaluando los {len(cands)} mejores con {a.games} partidas nuevas (semillas desde {a.seed})\n")
print(f"{'modelo':<14} {'pasos':>7} {'selección':>10} {'confirmación':>13} {'± EE':>6} {'mediana':>8} {'min':>6} {'max':>7}")
rows = []
for sel, name, k, snap in cands:
    net.load_state_dict(torch.load(snap, map_location=device)); net.eval()
    t0 = time.time()
    s = play_parallel(net, a.games, a.seed, device)
    ee = s.std() / np.sqrt(len(s))
    rows.append((s.mean(), ee, np.median(s), s.min(), s.max(), sel, name, k, snap))
    print(f"{name:<14} {k:>6}k {sel:>10.0f} {s.mean():>13.0f} {ee:>6.0f} {np.median(s):>8.0f} {s.min():>6.0f} {s.max():>7.0f}"
          f"   ({time.time() - t0:.0f}s)", flush=True)

with open(os.path.join(RUNS, "final_selection.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["modelo", "miles_de_pasos", "media_seleccion_30", "media_confirmacion", "ee", "mediana", "min", "max",
                "partidas", "snapshot"])
    for m, ee, med, mn, mx, sel, name, k, snap in rows:
        w.writerow([name, k, round(sel, 1), round(m, 1), round(ee, 1), med, mn, mx, a.games, snap])

best = max(rows)
os.makedirs(os.path.join(ROOT, "models"), exist_ok=True)
shutil.copy(best[8], os.path.join(ROOT, "models", "best_pixels.pt"))
print(f"\nGanador: {best[6]} a {best[7]}k pasos -> {best[0]:.0f} ± {best[1]:.0f} (EE, {a.games} partidas nuevas),"
      f" mediana {best[2]:.0f}")
print(f"En la selección había hecho {best[5]:.0f}: la diferencia es la 'maldición del ganador'.")
print("Copiado a models/best_pixels.pt  |  tabla: runs/final_selection.csv")
