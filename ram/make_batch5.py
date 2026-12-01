"""
Tanda 5: confirmar Munchausen y lr decreciente, y combinarlos. 13 entrenamientos de 3.000 episodios.
Ejecutar UNA vez (añade bloques a hyperparameters.yml).

  b4_mdqn_s3..s6        Munchausen, 4 semillas nuevas (misma config que b4_mdqn_s1/s2 -> 6 semillas en total)
  b4_lrdec_s3..s4       lr decreciente, 2 semillas nuevas (-> 4 en total)
  b5_mdqn_lrdec_s1..s4  Munchausen + lr decreciente
  b5_mdqn_corner_s1..s3 Munchausen + castigo por esquinas (0,01 por paso a partir de 2 s en la pared)

Las semillas nuevas de b4_* copian el bloque de la tanda 4 cambiando solo la semilla, así que
compare_groups.py las junta con las anteriores (usar --seeds s1 s2 s3 s4 s5 s6).
"""
import os

import yaml


class NoAlias(yaml.SafeDumper):
    """Sin anclas (&id001): dos volcados con el mismo ancla rompen el YAML entero."""
    def ignore_aliases(self, data):
        return True


FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hyperparameters.yml")
d = yaml.safe_load(open(FILE))
mdqn, lrdec = dict(d["b4_mdqn_s1"]), dict(d["b4_lrdec_s1"])

new = {}
for s in (3, 4, 5, 6):
    new[f"b4_mdqn_s{s}"] = {**mdqn, "seed": s}
for s in (3, 4):
    new[f"b4_lrdec_s{s}"] = {**lrdec, "seed": s}
for s in (1, 2, 3, 4):
    new[f"b5_mdqn_lrdec_s{s}"] = {**mdqn, "seed": s, "lr_end": 0.00001}
for s in (1, 2, 3):
    new[f"b5_mdqn_corner_s{s}"] = {**mdqn, "seed": s, "corner_penalty": 0.01, "corner_patience": 30}

clash = set(new) & set(d)
assert not clash, f"ya existen: {sorted(clash)}"
with open(FILE, "a") as f:
    f.write("\n# ---- tanda 5: confirmar Munchausen y lr decreciente (generada con make_batch5.py) ----\n")
    yaml.dump(new, f, Dumper=NoAlias, sort_keys=False, allow_unicode=True)
print(" ".join(new))
