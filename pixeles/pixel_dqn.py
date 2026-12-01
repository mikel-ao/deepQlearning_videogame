"""
DQN con PÍXELES y red convolucional (como el paper de DQN, Mnih et al. 2015), para entrenar en la GPU.

Diferencias con agent.py (RAM): la entrada es la imagen, preprocesada como en el paper
(gris, 84x84, máximo de los 2 últimos fotogramas, 4 imágenes apiladas) y la red es la CNN "Nature".
Se mantiene lo que funcionó con la RAM: perder vida = terminal para el aprendizaje, recompensa recortada,
Huber, sticky actions de v5, y opcionalmente Munchausen y lr decreciente.

Uso (entorno con GPU, desde la carpeta del repo):
    python pixeles/pixel_dqn.py train px_dqn_s1 --seed 1
    python pixeles/pixel_dqn.py train px_mdqn_s1 --seed 1 --munchausen
    python pixeles/pixel_dqn.py eval px_mdqn_s1 --games 30                      # reevaluar todos los snapshots
    python pixeles/pixel_dqn.py watch runs/px_mdqn_s1_snapshots/step_02000000.pt  # verlo jugar (ventana)

El log tiene el mismo formato que agent.py, así que funciona con resumen.py:
    python ram/resumen.py "runs/px_*.log"
"""
import argparse
import csv
import glob
import json
import os
import random
import time
from collections import deque
from datetime import datetime

import ale_py
import gymnasium as gym
import numpy as np
import torch
from torch import nn

gym.register_envs(ale_py)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))     # raíz del repo
RUNS = os.environ.get("DQN_RUNS_DIR", os.path.join(ROOT, "runs"))      # DQN_RUNS_DIR: otra carpeta (pruebas)
PLAYER_X_RAM, WALL_VALUES = 22, (17, 200)


def make_env(seed=None, render_mode=None):
    env = gym.make("ALE/DemonAttack-v5", frameskip=1, repeat_action_probability=0.25, render_mode=render_mode)
    env = gym.wrappers.AtariPreprocessing(env, noop_max=0, frame_skip=4, screen_size=84, grayscale_obs=True)
    env = gym.wrappers.FrameStackObservation(env, stack_size=4)          # (4, 84, 84) uint8
    if seed is not None:
        env.action_space.seed(seed)
    return env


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
    """Memoria preasignada en uint8 (estado y siguiente): ~56 KB por transición."""

    def __init__(self, size):
        self.s = np.zeros((size, 4, 84, 84), dtype=np.uint8)
        self.s2 = np.zeros((size, 4, 84, 84), dtype=np.uint8)
        self.a = np.zeros(size, dtype=np.int64)
        self.r = np.zeros(size, dtype=np.float32)
        self.d = np.zeros(size, dtype=np.float32)
        self.size, self.i, self.n = size, 0, 0

    def add(self, s, a, r, s2, d):
        self.s[self.i], self.a[self.i], self.r[self.i], self.s2[self.i], self.d[self.i] = s, a, r, s2, d
        self.i = (self.i + 1) % self.size
        self.n = min(self.n + 1, self.size)

    def sample(self, k):
        idx = np.random.randint(self.n, size=k)
        return self.s[idx], self.a[idx], self.r[idx], self.s2[idx], self.d[idx]


def play_games(net, games, seed0, device, epsilon=0.0, render=False):
    """Partidas completas; devuelve puntuaciones y % de pasos pegado a una pared."""
    env = make_env(render_mode="human" if render else None)
    scores, steps, wall = [], 0, 0
    for g in range(games):
        s, _ = env.reset(seed=seed0 + g)
        done, score = False, 0.0
        while not done:
            if random.random() < epsilon:
                a = env.action_space.sample()
            else:
                with torch.no_grad():
                    a = net(torch.as_tensor(np.asarray(s), device=device).unsqueeze(0)).argmax(1).item()
            s, r, te, tr, _ = env.step(a)
            score += r
            steps += 1
            wall += env.unwrapped.ale.getRAM()[PLAYER_X_RAM] in WALL_VALUES
            done = te or tr
        scores.append(score)
        if render:
            print(f"Partida {g + 1}: {score:.0f} puntos")
    env.close()
    return np.array(scores), wall / max(steps, 1), steps / max(games, 1)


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

    env = make_env(seed=a.seed)
    n_actions = env.action_space.n
    q, q_t = NatureCNN(n_actions).to(device), NatureCNN(n_actions).to(device)
    q_t.load_state_dict(q.state_dict())
    opt = torch.optim.Adam(q.parameters(), lr=a.lr, eps=1.5e-4)
    loss_fn = nn.SmoothL1Loss()
    mem = Replay(a.replay)
    with open(os.path.join(RUNS, f"{a.name}_config.json"), "w") as f:
        json.dump(vars(a), f, indent=1)
    log(f"Inicio '{a.name}' en {device} | {json.dumps(vars(a))}")

    step, episode, rewards, best = 0, 0, [], -np.inf
    s, info = env.reset(seed=a.seed)
    s = np.asarray(s)
    lives, ep_r, ep_steps, ep_wall, t0 = info.get("lives"), 0.0, 0, 0, time.time()
    while step < a.steps:
        eps = max(a.eps_end, 1.0 - (1.0 - a.eps_end) * step / a.eps_steps)
        if random.random() < eps:
            act = env.action_space.sample()
        else:
            with torch.no_grad():
                act = q(torch.as_tensor(s, device=device).unsqueeze(0)).argmax(1).item()
        s2, r, te, tr, info = env.step(act)
        s2 = np.asarray(s2)
        ep_r += r; ep_steps += 1; step += 1
        ep_wall += env.unwrapped.ale.getRAM()[PLAYER_X_RAM] in WALL_VALUES
        lost = lives is not None and info.get("lives", lives) < lives
        lives = info.get("lives", lives)
        mem.add(s, act, float(np.sign(r)), s2, float(te or lost))     # perder vida = terminal para aprender
        s = s2

        if mem.n >= a.train_start and step % 4 == 0:
            if a.lr_end:
                for g in opt.param_groups:
                    g["lr"] = a.lr * (a.lr_end / a.lr) ** min(1.0, step / a.steps)
            bs, ba, br, bs2, bd = mem.sample(32)
            bs = torch.as_tensor(bs, device=device); bs2 = torch.as_tensor(bs2, device=device)
            ba = torch.as_tensor(ba, device=device); br = torch.as_tensor(br, device=device)
            bd = torch.as_tensor(bd, device=device)
            with torch.no_grad():
                qn = q_t(bs2)
                if a.munchausen:          # Munchausen-DQN (Vieillard et al., 2020)
                    tau, alpha = 0.03, 0.9
                    lp_n = torch.log_softmax(qn / tau, 1)
                    v_n = (lp_n.exp() * (qn - tau * lp_n)).sum(1)
                    lp = torch.log_softmax(q_t(bs) / tau, 1).gather(1, ba.unsqueeze(1)).squeeze(1)
                    y = br + alpha * torch.clamp(tau * lp, min=-1.0, max=0.0) + 0.99 * (1 - bd) * v_n
                else:
                    y = br + 0.99 * (1 - bd) * qn.max(1)[0]
            loss = loss_fn(q(bs).gather(1, ba.unsqueeze(1)).squeeze(1), y)
            opt.zero_grad(); loss.backward(); opt.step()
        if step % a.sync == 0:
            q_t.load_state_dict(q.state_dict())

        if step % a.snapshot_every == 0:
            torch.save(q.state_dict(), os.path.join(snap_dir, f"step_{step:08d}.pt"))
            sc, wall, _ = play_games(q, a.eval_games, 10_000 + step, device)
            m = float(sc.mean())
            log(f"  EVAL ep {episode}: media{a.eval_games}={m:.1f} | min={sc.min():.0f} | max={sc.max():.0f}"
                f" | paso {step} | pared {wall:.0%}")
            if m > best:
                best = m
                torch.save(q.state_dict(), os.path.join(RUNS, f"{a.name}.pt"))

        if te or tr:
            rewards.append(ep_r)
            avg = np.mean(rewards[-100:])
            sps = ep_steps / max(time.time() - t0, 1e-9)
            log(f"ep {episode:5d} | r={ep_r:6.0f} | media100={avg:7.1f} | ε={eps:.3f} | pasos={step}"
                f" | {sps:,.0f} pasos/s | pared {ep_wall / max(ep_steps, 1):.0%}")
            episode += 1
            s, info = env.reset()
            s = np.asarray(s)
            lives, ep_r, ep_steps, ep_wall, t0 = info.get("lives"), 0.0, 0, 0, time.time()
    log("Fin: alcanzados los pasos")


def evaluate(a):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    snaps = sorted(glob.glob(os.path.join(RUNS, f"{a.name}_snapshots", "step_*.pt")))
    n_actions = make_env().action_space.n
    net = NatureCNN(n_actions).to(device)
    out = os.path.join(RUNS, f"{a.name}_snapshot_eval_g{a.games}.csv")
    done = set()
    if os.path.exists(out):
        with open(out) as f:
            done = {int(r["episodio"]) for r in csv.DictReader(f)}
    new_file = not os.path.exists(out)
    print(f"{len(snaps)} snapshots × {a.games} partidas (columna 'episodio' = miles de pasos)")
    for p in snaps:
        k = int(os.path.basename(p)[5:13]) // 1000
        if k in done:
            continue
        net.load_state_dict(torch.load(p, map_location=device)); net.eval()
        t0 = time.time()
        sc, wall, steps = play_games(net, a.games, 1000, device)
        print(f"{k:7d}k | media {sc.mean():7.1f} | desv {sc.std():6.1f} | min {sc.min():5.0f} | mediana {np.median(sc):6.0f}"
              f" | max {sc.max():5.0f} | pared {wall:4.0%} | {steps:6.0f} pasos | {time.time() - t0:4.0f}s", flush=True)
        with open(out, "a", newline="") as f:
            w = csv.writer(f)
            if new_file:
                w.writerow(["episodio", "media", "desv", "min", "mediana", "max", "pared", "pasos", "partidas"])
                new_file = False
            w.writerow([k, round(sc.mean(), 1), round(sc.std(), 1), sc.min(), np.median(sc), sc.max(),
                        round(100 * wall, 1), round(steps, 1), a.games])
    print(f"Tabla: {out}")


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("name")
    t.add_argument("--seed", type=int, default=1)
    t.add_argument("--steps", type=int, default=10_000_000, help="pasos del agente (x4 fotogramas)")
    t.add_argument("--replay", type=int, default=150_000, help="~56 KB por transición: 150k ≈ 8,5 GB de RAM")
    t.add_argument("--train-start", type=int, default=50_000)
    t.add_argument("--eps-steps", type=int, default=1_000_000)
    t.add_argument("--eps-end", type=float, default=0.01)
    t.add_argument("--lr", type=float, default=1e-4)
    t.add_argument("--lr-end", type=float, default=None)
    t.add_argument("--sync", type=int, default=10_000)
    t.add_argument("--munchausen", action="store_true")
    t.add_argument("--snapshot-every", type=int, default=250_000)
    t.add_argument("--eval-games", type=int, default=5)
    t.add_argument("--device", default="auto")
    e = sub.add_parser("eval")
    e.add_argument("name")
    e.add_argument("--games", type=int, default=30)
    w = sub.add_parser("watch")
    w.add_argument("model")
    w.add_argument("--games", type=int, default=100)
    a = p.parse_args()
    if a.cmd == "train":
        train(a)
    elif a.cmd == "eval":
        evaluate(a)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        net = NatureCNN(make_env().action_space.n).to(device)
        net.load_state_dict(torch.load(a.model, map_location=device)); net.eval()
        play_games(net, a.games, 0, device, render=True)


if __name__ == "__main__":
    main()
