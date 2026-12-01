import csv, os, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__))                 # informe/
R = os.path.join(os.path.dirname(HERE), "results") + os.sep       # results/ de la raíz del repo
FIG = os.path.join(HERE, "figuras")                               # salida: informe/figuras/
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150,
                     "pdf.fonttype": 42, "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.6})
C = {"DQN": "#6b7280", "Munchausen": "#0e7490", "LR dec. (10M)": "#c2410c", "LR dec. (25M)": "#9d174d",
     "RAM": "#94a3b8", "Humano": "#15803d", "Clon": "#a16207"}

def load(r):
    with open(R + f"{r}_snapshot_eval_g30.csv") as f:
        return np.array([[int(x["episodio"]), float(x["media"]), float(x["desv"]), float(x["min"]), float(x["mediana"]), float(x["max"])] for x in csv.DictReader(f)])

groups = {"DQN": ["px_dqn_s1", "px_dqn_s2", "pv_dqn_s3", "pv_dqn_s4"], "Munchausen": ["px_mdqn_s1", "px_mdqn_s2"],
          "LR dec. (10M)": ["pv_lrd_s1", "pv_lrd_s2", "pv_lrd_s3"], "LR dec. (25M)": ["p3_lrd_s11", "p3_lrd_s12", "p3_lrd_s13", "p3_lrd_s14"]}

# ---------- Fig 1: progresión
items = [("Aleatorio (Mnih et al., 2015)", 152, None, "#cbd5e1"),
         ("Clon de mis partidas (BC)", 731, 98, C["Clon"]),
         ("Mejor DQN con RAM", 1239, 143, C["RAM"]),
         ("Humano (12 partidas)", 1961, 277, C["Humano"]),
         ("Píxeles: DQN", 11179, None, C["DQN"]),
         ("Píxeles: Munchausen", 11422, None, C["Munchausen"]),
         ("Píxeles: LR dec. 10M (reevaluado)", 41722, 4762, C["LR dec. (10M)"]),
         ("Píxeles: LR dec. 25M (ganador)", 72736, 3358, C["LR dec. (25M)"])]
fig, ax = plt.subplots(figsize=(6.3, 3.0))
y = np.arange(len(items))[::-1]
for yi, (n, v, e, c) in zip(y, items):
    ax.barh(yi, v, color=c, height=0.62, xerr=e, error_kw=dict(lw=0.8, capsize=2, ecolor="#111"))
    ax.text(v * 1.18 + (e or 0) * 1.2, yi, f"{v:,.0f}".replace(",", "."), va="center", fontsize=8)
ax.set_yticks(y, [i[0] for i in items]); ax.set_xscale("log"); ax.set_xlim(80, 400000)
ax.set_xlabel("Puntuación media (escala logarítmica)"); ax.grid(axis="y", visible=False)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig1_progresion.pdf")); plt.close(fig)

# ---------- Fig 2: curvas de aprendizaje
fig, ax = plt.subplots(figsize=(6.3, 3.0))
for g, runs in groups.items():
    for r in runs:
        d = load(r); ax.plot(d[:, 0] / 1000, d[:, 1] / 1000, color=C[g], lw=0.6, alpha=0.3)
    grid = np.arange(1000, 25001 if "25M" in g else 10001, 1000 if "25M" in g else 250)
    m = np.mean([np.interp(grid, load(r)[:, 0], load(r)[:, 1], right=np.nan) for r in runs], axis=0)
    ax.plot(grid / 1000, m / 1000, color=C[g], lw=1.8, label=f"{g} ({len(runs)} semillas)")
ax.axvline(10, color="#999", lw=0.6, ls="--")
ax.set_xlabel("Millones de pasos de entrenamiento"); ax.set_ylabel("Media en 30 partidas (miles)")
ax.legend(frameon=False, fontsize=8, loc="upper left"); ax.set_xlim(0, 25.5); ax.set_ylim(0, None)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig2_curvas.pdf")); plt.close(fig)

# ---------- Fig 3: EDA rangos por modelo (media±desv, mediana, mín–máx)
def from_csv(r, k):
    d = load(r); row = d[d[:, 0] == k][0]; return row[1], row[2], row[3], row[4], row[5]
human = np.array([1160, 1985, 1990, 3170, 1600, 1220, 780, 2425, 1580, 2120, 1280, 4220])
models = [("RAM escondido (lr 2,5e-5)", (64.3, 5.6, 50, 60, 70), C["RAM"]),
          ("RAM Double DQN", (736.5, 384.6, 70, 680, 1660), C["RAM"]),
          ("Clon BC (disparo fijo)", (731.3, 97.9 * np.sqrt(30), 150, 425, 1920), C["Clon"]),
          ("RAM mejor DQN", (1239.0, 784.7, 150, 1180, 3315), C["RAM"]),
          ("Humano (12 partidas)", (human.mean(), human.std(), human.min(), np.median(human), human.max()), C["Humano"]),
          ("Píxeles DQN", from_csv("px_dqn_s1", 1500), C["DQN"]),
          ("Píxeles Munchausen", from_csv("px_mdqn_s2", 8750), C["Munchausen"]),
          ("Píxeles LR dec. 10M", from_csv("pv_lrd_s2", 10000), C["LR dec. (10M)"]),
          ("Píxeles LR dec. 25M (ganador)", (72736, 3358 * 10, 9960, 76952.5, 109135), C["LR dec. (25M)"])]
fig, ax = plt.subplots(figsize=(6.5, 3.8))
for i, (n, (m, s, mn, md, mx), c) in enumerate(models):
    ax.plot([i, i], [mn, mx], color=c, lw=1.2)
    ax.add_patch(plt.Rectangle((i - 0.22, max(m - s, mn)), 0.44, min(m + s, mx) - max(m - s, mn), color=c, alpha=0.35, lw=0))
    ax.plot(i, m, "o", color=c, ms=5); ax.plot(i, md, "D", mfc="white", mec=c, ms=4)
ax.set_yscale("log"); ax.set_xticks(range(len(models)), [m[0] for m in models], fontsize=6.4, rotation=35, ha="right")
ax.set_ylabel("Puntos por partida (log)")
ax.plot([], [], "o", color="#444", label="media"); ax.plot([], [], "D", mfc="white", mec="#444", label="mediana")
ax.plot([], [], color="#444", lw=1.2, label="mínimo–máximo"); ax.fill_between([], [], color="#444", alpha=0.35, label="media ± desv.")
ax.legend(frameon=False, fontsize=7, loc="upper left", ncol=2); ax.grid(axis="x", visible=False)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig3_eda_rangos.pdf")); plt.close(fig)

# ---------- Fig 4: distribución partida a partida
lrd10 = [98595, 98250, 85620, 83980, 79295, 70670, 65410, 63920, 59280, 51520, 50630, 49295, 42620, 40765, 35540,
         35215, 34585, 31770, 31680, 30355, 30185, 29440, 13005, 12950, 12430, 11355, 2915, 1120, 280, 110]
lrd10_t = [True, True] + [False] * 28
lrd25 = [109530, 109145, 107360, 106400, 105470, 105340, 104445, 103900, 102515, 94545, 91635, 90025, 70685, 68420,
         67650, 66410, 60160, 51370, 50205, 48885, 44715, 40530, 32170, 30035, 29815, 29060, 23040, 20400, 17690, 10870]
lrd25_t = [True] * 9 + [False] * 21
fig, axs = plt.subplots(1, 3, figsize=(6.5, 2.6), gridspec_kw=dict(width_ratios=[1, 1.4, 1.4]))
rng = np.random.default_rng(0)
for ax, (t, v, tr, c) in zip(axs, [("Humano (12)", human, [False] * 12, C["Humano"]),
                                  ("LR dec. 10M, final (30)", np.array(lrd10), lrd10_t, C["LR dec. (10M)"]),
                                  ("LR dec. 25M, s12 final (30)", np.array(lrd25), lrd25_t, C["LR dec. (25M)"])]):
    ax.boxplot(v / 1000, widths=0.5, showfliers=False, medianprops=dict(color="#111"), boxprops=dict(color="#555"),
               whiskerprops=dict(color="#555"), capprops=dict(color="#555"))
    x = 1 + rng.uniform(-0.18, 0.18, len(v))
    tr = np.array(tr)
    ax.scatter(x[~tr], v[~tr] / 1000, s=12, color=c, alpha=0.8, zorder=3, label="perdió")
    if tr.any():
        ax.scatter(x[tr], v[tr] / 1000, s=22, marker="^", color="#111", zorder=4, label="límite 30 min")
    ax.set_title(t, fontsize=8); ax.set_xticks([]); ax.set_ylim(0, None)
axs[0].set_ylabel("Puntos por partida (miles)")
h, l = axs[2].get_legend_handles_labels()
fig.legend(h, l, frameon=False, fontsize=7, loc="lower center", ncol=2)
fig.tight_layout(rect=(0, 0.07, 1, 1)); fig.savefig(os.path.join(FIG, "fig4_distribuciones.pdf")); plt.close(fig)

# ---------- Fig 5: dispersión frente a media (todos los snapshots de píxeles >= 2M)
fig, axs = plt.subplots(1, 2, figsize=(6.5, 2.8))
for g, runs in groups.items():
    d = np.vstack([load(r) for r in runs]); d = d[d[:, 0] >= 2000]
    axs[0].scatter(d[:, 1] / 1000, d[:, 2] / 1000, s=8, color=C[g], alpha=0.6, label=g)
    axs[1].scatter(d[:, 1] / 1000, d[:, 3] / 1000, s=8, color=C[g], alpha=0.6)
xx = np.linspace(0, 75, 10)
for k in (0.25, 0.5, 1.0):
    axs[0].plot(xx, k * xx, color="#999", lw=0.6, ls="--"); axs[0].text(72, k * 72, f"CV={k:g}", fontsize=6.5, color="#666", va="bottom", ha="right")
axs[0].set_xlabel("Media del snapshot (miles)"); axs[0].set_ylabel("Desviación típica (miles)")
axs[1].set_xlabel("Media del snapshot (miles)"); axs[1].set_ylabel("Peor de 30 partidas (miles)")
axs[0].legend(frameon=False, fontsize=6.5, loc="upper left")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig5_dispersion.pdf")); plt.close(fig)
print("ok")
