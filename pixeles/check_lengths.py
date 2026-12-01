"""
¿Las partidas acaban porque el agente pierde, o porque llegan al límite de tiempo de 27.000 pasos (~30 min de juego)?

Uso (entorno dqlgpu):
    python pixeles/check_lengths.py runs/pv_lrd_s2_snapshots/step_10000000.pt --games 30
"""
import argparse

import numpy as np
import torch

from pixel_vec import NatureCNN, make_vec

p = argparse.ArgumentParser()
p.add_argument("model")
p.add_argument("--games", type=int, default=30)
p.add_argument("--seed", type=int, default=1000)
a = p.parse_args()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
net = NatureCNN(6).to(device)
net.load_state_dict(torch.load(a.model, map_location=device)); net.eval()

env = make_vec(a.games, threads=8)
obs, _ = env.reset(seed=a.seed)
n = a.games
score, steps = np.zeros(n), np.zeros(n, dtype=int)
alive, trunc = np.ones(n, dtype=bool), np.zeros(n, dtype=bool)
while alive.any():
    with torch.no_grad():
        act = net(torch.as_tensor(obs, device=device)).argmax(1).cpu().numpy()
    obs, r, te, tr, _ = env.step(act)
    score += r * alive
    steps += alive
    end = (te | tr) & alive
    trunc |= tr & alive & ~te
    alive &= ~end

print(f"{'partida':>7} {'puntos':>8} {'pasos':>7}  final")
for i in np.argsort(-score):
    print(f"{i:7d} {score[i]:8.0f} {steps[i]:7d}  {'LÍMITE DE TIEMPO' if trunc[i] else 'perdió'}")
print(f"\nMedia {score.mean():.0f} | {trunc.sum()}/{n} partidas cortadas por el límite de 27.000 pasos")
if trunc.any() and (~trunc).any():
    print(f"Media de las que pierde: {score[~trunc].mean():.0f} | de las cortadas: {score[trunc].mean():.0f}")
