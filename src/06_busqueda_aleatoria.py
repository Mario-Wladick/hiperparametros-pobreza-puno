"""
06. Búsqueda aleatoria (random search)
--------------------------------------
Mismo presupuesto que la malla (25 combinaciones x 5 pliegues = 125 ajustes), pero ahora
se exploran CUATRO hiperparámetros, porque el costo no crece con la dimensión:
  - learning_rate     ~ log-uniforme(0.001, 1)
  - max_leaf_nodes    ~ entero uniforme [2, 64]
  - min_samples_leaf  ~ entero uniforme [5, 80]   (hogares mínimos por hoja)
  - l2_regularization ~ log-uniforme(0.001, 10)   (penalización de los pesos)

Salida : results/06_aleatoria.json, results/figuras/04_malla_vs_aleatoria.png
"""
import sys, time, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent) if "__file__" in globals()
                else str(Path.cwd() / "src"))

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import loguniform, randint
from sklearn.model_selection import RandomizedSearchCV
from utilidades import (particion, modelo_base, CV, METRICA, SEMILLA, FIG, RES,
                        guardar_resultado, limpiar_parametros)

X_ent, X_pru, y_ent, y_pru = particion()

distribuciones = {
    "learning_rate": loguniform(1e-3, 1),
    "max_leaf_nodes": randint(2, 65),
    "min_samples_leaf": randint(5, 81),
    "l2_regularization": loguniform(1e-3, 10),
}

inicio = time.perf_counter()
rs = RandomizedSearchCV(modelo_base(), distribuciones, n_iter=25, cv=CV,
                        scoring=METRICA, random_state=SEMILLA, n_jobs=-1)
rs.fit(X_ent, y_ent)
segundos = time.perf_counter() - inicio

print(f"Combinaciones: 25  |  Ajustes: 125  |  Tiempo: {segundos:.1f} s")
print("Mejores hiperparámetros:",
      limpiar_parametros(rs.best_params_))
print(f"Mejor AUC por validación cruzada: {rs.best_score_:.3f}")

# Garantía de la búsqueda aleatoria: P(al menos 1 punto en el mejor 5 %) = 1 - 0.95^N
print(f"P(al menos un punto en el mejor 5 % del espacio) con N=25: {1 - 0.95**25:.3f}")

# --- Comparación visual con la malla: cuántos valores distintos de learning_rate se prueban
malla = json.load(open(RES / "05_malla.json", encoding="utf-8"))
lr_rand = np.array([p["learning_rate"] for p in rs.cv_results_["params"]])
hojas_rand = np.array([p["max_leaf_nodes"] for p in rs.cv_results_["params"]])
lr_malla = np.repeat([0.001, 0.0056, 0.0316, 0.1778, 1.0], 5)
hojas_malla = np.tile([2, 4, 8, 16, 32], 5)

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
for ax, lr, hj, titulo, best in [
        (axes[0], lr_malla, hojas_malla, "Malla 5 × 5: 5 valores de learning_rate",
         malla["mejores_parametros"]),
        (axes[1], lr_rand, hojas_rand, "Aleatoria (25 puntos): 25 valores distintos",
         rs.best_params_)]:
    ax.scatter(lr, hj, s=45, color="#3b6ea5")
    ax.scatter(best["learning_rate"], best["max_leaf_nodes"], s=200,
               facecolors="none", edgecolors="orange", linewidths=3)
    for v in np.unique(lr):
        ax.axvline(v, ymin=0, ymax=0.04, color="gray")
    ax.set_xscale("log")
    ax.set_xlabel("learning_rate (escala log)")
    ax.set_title(titulo, fontsize=10)
axes[0].set_ylabel("max_leaf_nodes")
fig.suptitle("Mismo presupuesto (25 combinaciones), distinta exploración")
fig.tight_layout()
fig.savefig(FIG / "04_malla_vs_aleatoria.png", dpi=150)

guardar_resultado("06_aleatoria", {
    "metodo": "Aleatoria (25)",
    "mejores_parametros": limpiar_parametros(rs.best_params_),
    "auc_cv": rs.best_score_, "combinaciones": 25, "ajustes": 125,
    "segundos": segundos, "iteraciones_totales": 125 * 200,
    "auc_prueba": rs.score(X_pru, y_pru),
})
