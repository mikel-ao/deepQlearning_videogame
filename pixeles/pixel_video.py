"""
Vídeo de una partida del agente de píxeles (por defecto, el mejor: models/best_pixels.pt).

Una partida buena dura ~30 minutos de juego, demasiado para redes sociales. Por eso se graba un tramo:
  --start   pasos de juego que se saltan antes de empezar a grabar (el agente juega, pero no se graba)
  --seconds duración del vídeo
  --speed   velocidad respecto al juego real (el agente decide 15 veces por segundo)

Ejemplos (entorno dqlgpu):
    python pixeles/pixel_video.py                                    # primeros 60 s de vídeo a velocidad x2
    python pixeles/pixel_video.py --start 9000 --seconds 60          # tramo de oleadas avanzadas (~10 min de partida)
    python pixeles/pixel_video.py --full --speed 8                   # partida entera, x8
    python pixeles/pixel_video.py --model runs/pv_lrd_s2_snapshots/step_10000000.pt --title "DQN píxeles · 10M pasos"
Salida: videos/pixeles_<seed>_<start>.mp4 (o --out)
"""
import argparse
import os

import imageio.v2 as imageio
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from pixel_dqn import make_env
from pixel_vec import ROOT, NatureCNN

SCALE, BAR = 4, 56


def font(size):
    for f in ("DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
              "/System/Library/Fonts/Supplemental/Arial Bold.ttf"):
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            pass
    return ImageFont.load_default()


def overlay(frame, title, score, speed, f_big, f_small):
    h, w, _ = frame.shape
    img = Image.fromarray(frame).resize((w * SCALE, h * SCALE), Image.NEAREST)
    canvas = Image.new("RGB", (img.width, img.height + BAR), (20, 12, 36))
    canvas.paste(img, (0, BAR))
    d = ImageDraw.Draw(canvas)
    d.text((14, 8), title, font=f_big, fill=(243, 238, 252))
    d.text((14, 34), f"x{speed:g}", font=f_small, fill=(169, 157, 196))
    txt = f"{score:,.0f}".replace(",", ".")
    d.text((canvas.width - 14 - d.textlength(txt, font=f_big), 14), txt, font=f_big, fill=(255, 116, 184))
    return np.asarray(canvas)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=os.path.join(ROOT, "models", "best_pixels.pt"))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--start", type=int, default=0, help="pasos de juego antes de empezar a grabar")
    p.add_argument("--seconds", type=float, default=60)
    p.add_argument("--speed", type=float, default=2, help="1 = tiempo real (15 decisiones/s)")
    p.add_argument("--full", action="store_true", help="grabar la partida entera (ignora --start y --seconds)")
    p.add_argument("--title", default="DQN · píxeles · Demon Attack")
    p.add_argument("--out", default=None)
    a = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = NatureCNN(6).to(device)
    net.load_state_dict(torch.load(a.model, map_location=device)); net.eval()

    fps = 30
    every = max(1, round(15 * a.speed / fps))       # cuántos pasos de juego por fotograma de vídeo
    n_frames = None if a.full else int(a.seconds * fps)
    start = 0 if a.full else a.start
    os.makedirs(os.path.join(ROOT, "videos"), exist_ok=True)
    out = a.out or os.path.join(ROOT, "videos", f"pixeles_s{a.seed}_{'completa' if a.full else start}.mp4")

    env = make_env(render_mode="rgb_array")
    s, _ = env.reset(seed=a.seed)
    f_big, f_small = font(26), font(16)
    score, step, frames, done = 0.0, 0, 0, False
    with imageio.get_writer(out, fps=fps, codec="libx264", quality=8, macro_block_size=1) as w:  # yuv420p por defecto
        while not done:
            with torch.no_grad():
                act = net(torch.as_tensor(np.asarray(s), device=device).unsqueeze(0)).argmax(1).item()
            s, r, te, tr, _ = env.step(act)
            score += r; step += 1
            done = te or tr
            if step >= start and (step - start) % every == 0:
                w.append_data(overlay(env.render(), a.title, score, a.speed, f_big, f_small))
                frames += 1
                if n_frames and frames >= n_frames:
                    break
            if step % 3000 == 0:
                print(f"  paso {step}, {score:,.0f} puntos".replace(",", "."), flush=True)
    env.close()
    end = "terminó la partida" if done else "se cortó el vídeo"
    print(f"Listo: {out} | {frames / fps:.0f} s de vídeo | pasos {start}–{step} | {score:,.0f} puntos ({end})".replace(",", "."))
    if start and step < start:
        print("Aviso: la partida terminó antes de --start; prueba con otra --seed o un --start menor.")


if __name__ == "__main__":
    main()
