"""
03. Análisis exploratorio
-------------------------
Describe los hogares de Puno antes de modelar. Las tasas de pobreza se calculan con el
factor de expansión de la ENAHO (FACTOR07) para que representen a la población.

Entrada : data/processed/hogares_puno_2024.csv
Salida  : results/figuras/01_pobreza_por_provincia.png
          results/figuras/02_pobres_vs_no_pobres.png
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1] if "__file__" in globals() else Path.cwd()
FIG = ROOT / "results" / "figuras"
FIG.mkdir(parents=True, exist_ok=True)

h = pd.read_csv(ROOT / "data" / "processed" / "hogares_puno_2024.csv")


def tasa_ponderada(g):
    return np.average(g["pobre"], weights=g["factor_expansion"])


print(f"Hogares en la muestra : {len(h)}")
print(f"Pobreza (muestra)     : {h['pobre'].mean():.1%}")
print(f"Pobreza (ponderada)   : {tasa_ponderada(h):.1%}")
print("\nPobreza ponderada por área:")
print(h.groupby("rural").apply(tasa_ponderada, include_groups=False)
       .rename({0: "Urbana", 1: "Rural"}).map("{:.1%}".format))

# --- Figura 1: tasa de pobreza por provincia
prov = (h.groupby("provincia")
          .apply(lambda g: pd.Series({"tasa": tasa_ponderada(g), "n": len(g)}),
                 include_groups=False)
          .sort_values("tasa"))
fig, ax = plt.subplots(figsize=(8, 5.5))
ax.barh(prov.index, prov["tasa"] * 100, color="#3b6ea5")
for i, (t, n) in enumerate(zip(prov["tasa"], prov["n"])):
    ax.text(t * 100 + 0.8, i, f"{t:.0%}  (n={int(n)})", va="center", fontsize=9)
ax.set_xlabel("Hogares en pobreza monetaria (%)")
ax.set_title("Pobreza monetaria por provincia – Puno, ENAHO 2024")
ax.set_xlim(0, max(prov["tasa"] * 100) + 15)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(FIG / "01_pobreza_por_provincia.png", dpi=150)

# --- Figura 2: características de la vivienda en hogares pobres y no pobres
vars_bin = {"piso_tierra": "Piso de tierra", "pared_adobe": "Paredes de adobe/tapia",
            "pared_ladrillo": "Paredes de ladrillo", "techo_concreto": "Techo de concreto",
            "desague_red_publica": "Desagüe a red pública",
            "cocina_gas_o_electrica": "Cocina con gas o electricidad",
            "internet": "Internet", "rural": "Área rural"}
comp = h.groupby("pobre")[list(vars_bin)].mean().T * 100
comp.index = [vars_bin[v] for v in comp.index]
fig, ax = plt.subplots(figsize=(8, 5.5))
y = np.arange(len(comp))
ax.barh(y + 0.2, comp[0], height=0.4, label="No pobre", color="#7fb3d5")
ax.barh(y - 0.2, comp[1], height=0.4, label="Pobre", color="#c0392b")
ax.set_yticks(y, comp.index)
ax.set_xlabel("% de hogares")
ax.set_title("Hogares pobres y no pobres en Puno")
ax.legend(loc="lower right")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(FIG / "02_pobres_vs_no_pobres.png", dpi=150)

print("\nPromedios por grupo (0 = no pobre, 1 = pobre):")
print(h.groupby("pobre")[["miembros", "personas_por_habitacion", "habitaciones"]].mean().round(2))
print(f"\nFiguras guardadas en {FIG}")
