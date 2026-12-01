"""
DQN con píxeles, versión rápida: varios juegos en paralelo por proceso (vector env nativo de ALE, en C++).

Respecto a pixel_dqn.py:
  - N juegos a la vez (--envs, 8 por defecto): la red elige las N acciones en una sola pasada de GPU.
  - Replay sin duplicar el estado siguiente (~28 KB por transición en vez de ~56 KB).
  - Mismo preprocesado exacto (comprobado píxel a píxel), misma red, mismas opciones (--munchausen, --lr-end),
    misma proporción de aprendizaje (una actualización de 32 por cada 4 pasos de juego).
  - Evaluación en paralelo: las 30 partidas de un snapshot a la vez.

Uso (entorno dqlgpu):
    python pixeles/pixel_vec.py train pv_dqn_s1 --seed 1
    python pixeles/pixel_vec.py train pv_mdqn_s1 --seed 1 --munchausen
    python pixeles/pixel_vec.py train pv_lrd_s1 --seed 1 --lr-end 1e-5
    python pixeles/pixel_vec.py eval pv_dqn_s1 --games 30          # sirve también para los px_* de pixel_dqn.py
    python pixeles/pixel_dqn.py watch runs/pv_dqn_s1_snapshots/step_02000000.pt   # verlo jugar (mismo preprocesado)
"""
import argparse
import csv
import glob
import json
import os
import random
import time
from datetime import datetime

import numpy as np
import torch
from ale_py import AtariVectorEnv
from torch import nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))     # raíz del repo
RUNS = os.environ.get("DQN_RUNS_DIR", os.path.join(ROOT, "runs"))      # DQN_RUNS_DIR: otra carpeta (pruebas)


def make_vec(n, threads=4):
    # threads acotado: varios procesos con muchos hilos cada uno se pisarían en la CPU
    return AtariVectorEnv("demon_attack", n, repeat_action_probability=0.25, noop_max=0,
                          reward_clipping=False, use_fire_reset=False, num_threads=min(n, threads))


class NatureCNN(nn.Module):
    def __init__(self, n_actions):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(4, 32, 8, stride=4), nn.ReLU(),
            nn.Conv2d(32, 64, 4, stride=2), nn.ReLU(),
            nn.Conv2d(64, 64, 3, stride=1), nn.ReLU(),
            nn.Flatten(), nn.Linear(64 * 7 * 7, 512), nn.ReLU(),
            nn.Linear(512, n_actions))

    def forward(self, x):
        return self.net(x.float() / 255.0)


class Replay:
    """Cada transición guarda su estado; el siguiente estado es el estado de la siguiente transición del mismo juego."""

    def __init__(self, size, n_envs):
        self.obs = np.zeros((size, 4, 84, 84), dtype=np.uint8)
        self.act = np.zeros(size, dtype=np.int64)
        self.rew = np.zeros(size, dtype=np.float32)
        self.done = np.zeros(size, dtype=np.float32)
        self.nxt = np.full(size, -1, dtype=np.int64)
        self.ok = np.zeros(size, dtype=bool)                 # se puede muestrear (tiene siguiente o es terminal)
        self.pending = np.full(n_envs, -1, dtype=np.int64)   # última transición de cada juego, esperando su siguiente
        self.size, self.i, self.n = size, 0, 0

    def add(self, e, s, a, r, d, sampleable=True):
        k = self.i
        self.obs[k], self.act[k], self.rew[k], self.done[k] = s, a, r, d
        self.ok[k], self.nxt[k] = False, -1
        p = self.pending[e]
        if p >= 0:                                           # el estado de k es el siguiente de p
            self.nxt[p], self.ok[p] = k, True
        if d:
            self.ok[k], self.pending[e] = sampleable, -1     # terminal: no necesita siguiente
        else:
            self.pending[e] = k if sampleable else -1
        self.i = (self.i + 1) % self.size
        self.n = min(self.n + 1, self.size)

    def drop_pending(self, e):
        self.pending[e] = -1

    def sample(self, k):
        idx = np.random.randint(self.n, size=k * 3)
        idx = idx[self.ok[idx]][:k]
        while len(idx) < k:
            extra = np.random.randint(self.n, size=k)
            idx = np.concatenate([idx, extra[self.ok[extra]]])[:k]
        nx = np.where(self.nxt[idx] >= 0, self.nxt[idx], idx)
        return self.obs[idx], self.act[idx], self.rew[idx], self.obs[nx], self.done[idx]


def play_parallel(net, games, seed, device, epsilon=0.0):
    """games partidas a la vez (una por juego del vector); devuelve las puntuaciones."""
    env = make_vec(games, threads=8)
    obs, _ = env.reset(seed=seed)
    scores, finished, alive = np.zeros(games), np.zeros(games, dtype=bool), np.ones(games, dtype=bool)
    while not finished.all():
        with torch.no_grad():
            a = net(torch.as_tensor(obs, device=device)).argmax(1).cpu().numpy()
        if epsilon:
            rnd = np.random.rand(games) < epsilon
            a[rnd] = np.random.randint(6, size=rnd.sum())
        obs, r, te, tr, _ = env.step(a)
        scores += r * alive
        end = (te | tr) & alive
        finished |= end
        alive &= ~end
    env.close()
    return scores


def train(a):
    device = torch.device(a.device if a.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    os.makedirs(RUNS, exist_ok=True)
    log_file = os.path.join(RUNS, f"{a.name}.log")
    snap_dir = os.path.join(RUNS, f"{a.name}_snapshots")
    os.makedirs(snap_dir, exist_ok=True)

    def log(msg):
        line = f"{datetime.now():%Y-%m-%d %H:%M:%S}: {msg}"
        print(line, flush=True)
        with open(log_file, "a") as f:
            f.write(line + "\n")

    N = a.envs
    env = make_vec(N)
    q, q_t = NatureCNN(6).to(device), NatureCNN(6).to(device)
    q_t.load_state_dict(q.state_dict())
    opt = torch.optim.Adam(q.parameters(), lr=a.lr, eps=1.5e-4)
    loss_fn = nn.SmoothL1Loss()
    mem = Replay(a.replay, N)
    with open(os.path.join(RUNS, f"{a.name}_config.json"), "w") as f:
        json.dump(vars(a), f, indent=1)
    log(f"Inicio '{a.name}' en {device} | {json.dumps(vars(a))}")

    obs, info = env.reset(seed=a.seed)
    lives = info["lives"].copy()
    reset_next = np.zeros(N, dtype=bool)          # el siguiente paso de ese juego es el reinicio automático
    ep_r, ep_len = np.zeros(N), np.zeros(N, dtype=np.int64)
    rewards, episode, best = [], 0, -np.inf
    steps, updates, upd_debt, t0, last_sync = 0, 0, 0.0, time.time(), 0
    next_snap = a.snapshot_every

    while steps < a.steps:
        eps = max(a.eps_end, 1.0 - (1.0 - a.eps_end) * steps / a.eps_steps)
        with torch.no_grad():
            act = q(torch.as_tensor(obs, device=device)).argmax(1).cpu().numpy()
        rnd = np.random.rand(N) < eps
        act[rnd] = np.random.randint(6, size=rnd.sum())
        obs2, r, te, tr, info = env.step(act)
        new_lives = info["lives"]

        for e in range(N):
            if reset_next[e]:                     # paso de reinicio: no es una transición real
                reset_next[e] = False
                lives[e] = new_lives[e]
                continue
            lost = new_lives[e] < lives[e]
            lives[e] = new_lives[e]
            d = bool(te[e] or lost)               # perder vida = terminal para aprender
            mem.add(e, obs[e], act[e], float(np.sign(r[e])), float(d), sampleable=not (tr[e] and not d))
            if tr[e] and not d:
                mem.drop_pending(e)               # truncado: su siguiente estado no se guarda
            ep_r[e] += r[e]; ep_len[e] += 1; steps += 1
            if te[e] or tr[e]:
                reset_next[e] = True
                rewards.append(ep_r[e])
                sps = steps / max(time.time() - t0, 1e-9)
                log(f"ep {episode:5d} | r={ep_r[e]:6.0f} | media100={np.mean(rewards[-100:]):7.1f} | ε={eps:.3f}"
                    f" | pasos={steps} | {sps:,.0f} pasos/s | pared 0%")
                episode += 1
                ep_r[e], ep_len[e] = 0.0, 0
        obs = obs2

        if mem.n >= a.train_start:
            upd_debt += N / 4                     # 1 actualización por cada 4 pasos de juego
            if a.lr_end:
                for g in opt.param_groups:
                    g["lr"] = a.lr * (a.lr_end / a.lr) ** min(1.0, steps / a.steps)
            while upd_debt >= 1:
                upd_debt -= 1
                bs, ba, br, bs2, bd = mem.sample(32)
                bs = torch.as_tensor(bs, device=device); bs2 = torch.as_tensor(bs2, device=device)
                ba = torch.as_tensor(ba, device=device); br = torch.as_tensor(br, device=device)
                bd = torch.as_tensor(bd, device=device)
                with torch.no_grad():
                    qn = q_t(bs2)
                    if a.munchausen:
                        tau, alpha = 0.03, 0.9
                        lp_n = torch.log_softmax(qn / tau, 1)
                        v_n = (lp_n.exp() * (qn - tau * lp_n)).sum(1)
                        lp = torch.log_softmax(q_t(bs) / tau, 1).gather(1, ba.unsqueeze(1)).squeeze(1)
                        y = br + alpha * torch.clamp(tau * lp, min=-1.0, max=0.0) + 0.99 * (1 - bd) * v_n
                    else:
                        y = br + 0.99 * (1 - bd) * qn.max(1)[0]
                loss = loss_fn(q(bs).gather(1, ba.unsqueeze(1)).squeeze(1), y)
                opt.zero_grad(); loss.backward(); opt.step()
                updates += 1
        if steps - last_sync >= a.sync:
            q_t.load_state_dict(q.state_dict())
            last_sync = steps

        if steps >= next_snap:
            torch.save(q.state_dict(), os.path.join(snap_dir, f"step_{next_snap:08d}.pt"))
            sc = play_parallel(q, a.eval_games, 10_000 + next_snap, device)
            m = float(sc.mean())
            log(f"  EVAL ep {episode}: media{a.eval_games}={m:.1f} | min={sc.min():.0f} | max={sc.max():.0f}"
                f" | paso {next_snap}")
            if m > best:
                best = m
                torch.save(q.state_dict(), os.path.join(RUNS, f"{a.name}.pt"))
            next_snap += a.snapshot_every
    env.close()
    log("Fin: alcanzados los pasos")


def evaluate(a):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    snaps = sorted(glob.glob(os.path.join(RUNS, f"{a.name}_snapshots", "step_*.pt")))
    if a.every_k:
        snaps = [p for p in snaps if (int(os.path.basename(p)[5:13]) // 1000) % a.every_k == 0]
    net = NatureCNN(6).to(device)
    out = os.path.join(RUNS, f"{a.name}_snapshot_eval_g{a.games}.csv")
    done = set()
    if os.path.exists(out):
        with open(out) as f:
            done = {int(r["episodio"]) for r in csv.DictReader(f)}
    new_file = not os.path.exists(out)
    print(f"{len(snaps)} snapshots × {a.games} partidas en paralelo (columna 'episodio' = miles de pasos)")
    for p in snaps:
        k = int(os.path.basename(p)[5:13]) // 1000
        if k in done:
            continue
        net.load_state_dict(torch.load(p, map_location=device)); net.eval()
        t0 = time.time()
        sc = play_parallel(net, a.games, 1000, device)
        print(f"{k:7d}k | media {sc.mean():8.1f} | desv {sc.std():7.1f} | min {sc.min():6.0f} | mediana {np.median(sc):7.0f}"
              f" | max {sc.max():6.0f} | {time.time() - t0:4.0f}s", flush=True)
        with open(out, "a", newline="") as f:
            w = csv.writer(f)
            if new_file:
                w.writerow(["episodio", "media", "desv", "min", "mediana", "max", "pared", "pasos", "partidas"])
                new_file = False
            w.writerow([k, round(sc.mean(), 1), round(sc.std(), 1), sc.min(), np.median(sc), sc.max(), "", "", a.games])
    print(f"Tabla: {out}")


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("name")
    t.add_argument("--seed", type=int, default=1)
    t.add_argument("--envs", type=int, default=8, help="juegos en paralelo por proceso")
    t.add_argument("--steps", type=int, default=10_000_000)
    t.add_argument("--replay", type=int, default=250_000, help="~28 KB por transición: 250k ≈ 7 GB de RAM")
    t.add_argument("--train-start", type=int, default=50_000)
    t.add_argument("--eps-steps", type=int, default=1_000_000)
    t.add_argument("--eps-end", type=float, default=0.01)
    t.add_argument("--lr", type=float, default=1e-4)
    t.add_argument("--lr-end", type=float, default=None)
    t.add_argument("--sync", type=int, default=10_000)
    t.add_argument("--munchausen", action="store_true")
    t.add_argument("--snapshot-every", type=int, default=250_000)
    t.add_argument("--eval-games", type=int, default=10)
    t.add_argument("--device", default="auto")
    e = sub.add_parser("eval")
    e.add_argument("name")
    e.add_argument("--games", type=int, default=30)
    e.add_argument("--every-k", type=int, default=0, help="solo snapshots múltiplos de este nº de miles de pasos")
    a = p.parse_args()
    train(a) if a.cmd == "train" else evaluate(a)


if __name__ == "__main__":
    main()
