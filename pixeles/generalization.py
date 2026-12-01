"""
¿Ha aprendido a jugar a Demon Attack o solo la versión con la que entrenó?
Evalúa un modelo de píxeles, sin reentrenar, en los 4 modos x 2 dificultades del juego.

  modo 1: estándar (con el que entrenó)      modo 3: disparos trazadores (se desvían al mover el cañón)
  modo 5: avanzado (sin las oleadas fáciles)  modo 7: avanzado + trazadores
  dificultad 0: "B", básica (con la que entrenó)   dificultad 1: "A", demonios más agresivos

AVISO: en ale-py 0.12 los modos 3, 5 y 7 de Demon Attack no arrancan (game over en el primer fotograma,
0 puntos aunque se ignore el game over). Por eso, por defecto solo se prueban las 2 dificultades del modo 1.
Si se piden otros modos, el script detecta que no arrancan y lo indica en lugar de dar un 0 engañoso.

Uso (entorno dqlgpu):
    python pixeles/generalization.py                         # elige solo el mejor snapshot evaluado de runs/p*_snapshot_eval_g30.csv
    python pixeles/generalization.py --model runs/pv_lrd_s2_snapshots/step_10000000.pt --games 30
Resultados: runs/generalization_<modelo>.csv
"""
import argparse
import csv
import glob
import os
import time

import ale_py
import gymnasium as gym
import numpy as np
import torch

from pixel_vec import RUNS, NatureCNN

gym.register_envs(ale_py)


def best_model():
    best = (-1, None, None)
    for path in glob.glob(os.path.join(RUNS, "p*_snapshot_eval_g30.csv")):
        name = os.path.basename(path)[: -len("_snapshot_eval_g30.csv")]
        with open(path) as f:
            for r in csv.DictReader(f):
                m = float(r["media"])
                snap = os.path.join(RUNS, f"{name}_snapshots", f"step_{int(r['episodio']) * 1000:08d}.pt")
                if m > best[0] and os.path.exists(snap):
                    best = (m, snap, name)
    return best


def make(mode, difficulty):
    def f():
        env = gym.make("ALE/DemonAttack-v5", frameskip=1, repeat_action_probability=0.25,
                       mode=mode, difficulty=difficulty)
        env = gym.wrappers.AtariPreprocessing(env, noop_max=0, frame_skip=4, screen_size=84)
        return gym.wrappers.FrameStackObservation(env, 4)
    return f


def play(net, mode, difficulty, games, seed, device):
    env = gym.vector.SyncVectorEnv([make(mode, difficulty) for _ in range(games)])
    obs, _ = env.reset(seed=seed)
    score = np.zeros(games)
    alive = np.ones(games, dtype=bool)
    steps = 0
    while alive.any():
        steps += 1
        with torch.no_grad():
            a = net(torch.as_tensor(np.asarray(obs), device=device)).argmax(1).cpu().numpy()
        obs, r, te, tr, _ = env.step(a)
        score += r * alive
        alive &= ~(te | tr)
        if steps == 1 and not alive.any():
            env.close()
            return None                      # el modo no arranca en este ALE
    env.close()
    return score


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=None)
    p.add_argument("--games", type=int, default=30)
    p.add_argument("--seed", type=int, default=1000)
    p.add_argument("--modes", type=int, nargs="+", default=[1])
    p.add_argument("--difficulties", type=int, nargs="+", default=[0, 1])
    a = p.parse_args()

    if a.model is None:
        m, a.model, name = best_model()
        if a.model is None:
            raise SystemExit("No hay evaluaciones runs/p*_snapshot_eval_g30.csv: indica el modelo con --model")
        print(f"Mejor snapshot evaluado: {a.model} ({name}, media {m:.0f} en su evaluación)")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = NatureCNN(6).to(device)
    net.load_state_dict(torch.load(a.model, map_location=device)); net.eval()

    tag = os.path.splitext(os.path.basename(a.model))[0]
    run = os.path.basename(os.path.dirname(a.model)).replace("_snapshots", "")
    out = os.path.join(RUNS, f"generalization_{run}_{tag}.csv")
    with open(out, "w", newline="") as f:
        csv.writer(f).writerow(["modo", "dificultad", "media", "ee", "mediana", "min", "max", "partidas"])
    print(f"{'modo':>4} {'dif':>3} {'media':>9} {'± EE':>7} {'mediana':>8} {'min':>7} {'max':>7}   t")
    for mode in a.modes:
        for dif in a.difficulties:
            t0 = time.time()
            s = play(net, mode, dif, a.games, a.seed, device)
            if s is None:
                print(f"{mode:>4} {dif:>3}   no arranca en este ALE (game over en el primer paso)")
                continue
            ee = s.std() / np.sqrt(len(s))
            print(f"{mode:>4} {dif:>3} {s.mean():9.0f} {ee:7.0f} {np.median(s):8.0f} {s.min():7.0f} {s.max():7.0f}"
                  f"  {time.time() - t0:4.0f}s{'   <- condiciones de entrenamiento' if (mode, dif) == (1, 0) else ''}",
                  flush=True)
            with open(out, "a", newline="") as f:
                csv.writer(f).writerow([mode, dif, round(s.mean(), 1), round(ee, 1), np.median(s), s.min(), s.max(), a.games])
    print(f"Tabla: {out}")


if __name__ == "__main__":
    main()
