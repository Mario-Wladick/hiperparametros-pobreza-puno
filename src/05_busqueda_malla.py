"""
05. Búsqueda en malla (grid search)
-----------------------------------
Malla de 5 x 5 sobre los dos hiperparámetros que más controlan la complejidad del modelo:
  - learning_rate  : tamaño de cada paso del boosting (escala LOGARÍTMICA, de 0.001 a 1)
  - max_leaf_nodes : número máximo de hojas de cada árbol (2 = árbol muy simple)
25 combinaciones x 5 pliegues = 125 ajustes.

Salida : results/05_malla.json, results/figuras/03_mapa_malla.png
"""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent) if "__file__" in globals()
                else str(Path.cwd() / "src"))

import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import GridSearchCV
from utilidades import particion, modelo_base, CV, METRICA, FIG, guardar_resultado

X_ent, X_pru, y_ent, y_pru = particion()

malla = {
    "learning_rate": [0.001, 0.0056, 0.0316, 0.1778, 1.0],   # 10^-3 ... 10^0 (log)
    "max_leaf_nodes": [2, 4, 8, 16, 32],
}

inicio = time.perf_counter()
gs = GridSearchCV(modelo_base(), malla, cv=CV, scoring=METRICA, n_jobs=-1)
gs.fit(X_ent, y_ent)
segundos = time.perf_counter() - inicio

n_comb = len(gs.cv_results_["params"])
print(f"Combinaciones: {n_comb}  |  Ajustes: {n_comb * CV.get_n_splits()}  |  "
      f"Tiempo: {segundos:.1f} s")
print(f"Mejores hiperparámetros: {gs.best_params_}")
print(f"Mejor AUC por validación cruzada: {gs.best_score_:.3f}")

# --- Mapa del desempeño (como la Figura 1a de la lectura)
lr, hojas = malla["learning_rate"], malla["max_leaf_nodes"]
Z = gs.cv_results_["mean_test_score"].reshape(len(lr), len(hojas))
fig, ax = plt.subplots(figsize=(6.5, 5))
im = ax.imshow(Z.T, origin="lower", cmap="viridis", aspect="auto")
ax.set_xticks(range(len(lr)), [f"{v:g}" for v in lr])
ax.set_yticks(range(len(hojas)), hojas)
ax.set_xlabel("learning_rate (escala logarítmica)")
ax.set_ylabel("max_leaf_nodes")
for i in range(len(lr)):
    for j in range(len(hojas)):
        ax.text(i, j, f"{Z[i, j]:.3f}", ha="center", va="center", fontsize=8,
                color="white" if Z[i, j] < Z.max() - 0.03 else "black")
bi, bj = np.unravel_index(Z.argmax(), Z.shape)
ax.add_patch(plt.Rectangle((bi - 0.5, bj - 0.5), 1, 1, fill=False, ec="orange", lw=3))
fig.colorbar(im, ax=ax, label="AUC (validación cruzada, 5 pliegues)")
ax.set_title("Búsqueda en malla 5 × 5 – pobreza en Puno")
fig.tight_layout()
fig.savefig(FIG / "03_mapa_malla.png", dpi=150)

guardar_resultado("05_malla", {
    "metodo": "Malla 5 x 5", "mejores_parametros": gs.best_params_,
    "auc_cv": gs.best_score_, "combinaciones": n_comb,
    "ajustes": n_comb * CV.get_n_splits(), "segundos": segundos,
    "iteraciones_totales": n_comb * CV.get_n_splits() * 200,   # costo: árboles entrenados
    "auc_prueba": gs.score(X_pru, y_pru),
})
