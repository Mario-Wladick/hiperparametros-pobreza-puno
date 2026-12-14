"""
07. Reducción sucesiva (successive halving) – método de multifidelidad
----------------------------------------------------------------------
Empieza con 32 combinaciones aleatorias entrenadas con POCO recurso (25 iteraciones de
boosting). En cada ronda se queda con la mejor mitad (factor = 2) y duplica el recurso:
    32 combinaciones x  25 iteraciones
    16 combinaciones x  50 iteraciones
     8 combinaciones x 100 iteraciones
     4 combinaciones x 200 iteraciones
     2 combinaciones x 400 iteraciones
Así se descartan pronto las configuraciones malas.

Salida : results/07_reduccion_sucesiva.json, results/figuras/05_reduccion_sucesiva.png
"""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent) if "__file__" in globals()
                else str(Path.cwd() / "src"))

import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import loguniform, randint
from sklearn.experimental import enable_halving_search_cv  # noqa: F401 (activa la clase)
from sklearn.model_selection import HalvingRandomSearchCV
from utilidades import (particion, modelo_base, CV, METRICA, SEMILLA, FIG,
                        guardar_resultado, limpiar_parametros)

X_ent, X_pru, y_ent, y_pru = particion()

distribuciones = {
    "learning_rate": loguniform(1e-3, 1),
    "max_leaf_nodes": randint(2, 65),
    "min_samples_leaf": randint(5, 81),
    "l2_regularization": loguniform(1e-3, 10),
}

inicio = time.perf_counter()
hs = HalvingRandomSearchCV(
    modelo_base(), distribuciones, n_candidates=32, factor=2,
    resource="max_iter", min_resources=25, max_resources=400,
    cv=CV, scoring=METRICA, random_state=SEMILLA, n_jobs=-1)
hs.fit(X_ent, y_ent)
segundos = time.perf_counter() - inicio

res = pd.DataFrame(hs.cv_results_)
rondas = res.groupby("iter").agg(combinaciones=("params", "size"),
                                 iteraciones=("n_resources", "first"),
                                 mejor_auc=("mean_test_score", "max"))
print(rondas)
ajustes = int(rondas["combinaciones"].sum() * CV.get_n_splits())
# Costo real: árboles entrenados (combinaciones x iteraciones x pliegues)
iteraciones_totales = int((rondas["combinaciones"] * rondas["iteraciones"]).sum()
                          * CV.get_n_splits())
print(f"\nAjustes totales: {ajustes}  |  Árboles entrenados: {iteraciones_totales}"
      f"  |  Tiempo: {segundos:.1f} s")
print("(La malla y la aleatoria entrenan 125 x 200 = 25 000 árboles)")
print("Mejores hiperparámetros:",
      limpiar_parametros(hs.best_params_))
print(f"Mejor AUC por validación cruzada: {hs.best_score_:.3f}")

# --- Figura: cómo se van eliminando las combinaciones
fig, ax = plt.subplots(figsize=(7, 4.5))
for _, r in res.iterrows():
    ax.scatter(r["n_resources"], r["mean_test_score"], color="#3b6ea5", alpha=0.6, s=25)
ax.plot(rondas["iteraciones"], rondas["mejor_auc"], "o-", color="orange",
        label="Mejor de cada ronda")
ax.set_xscale("log", base=2)
ax.set_xticks(rondas["iteraciones"], rondas["iteraciones"])
for _, r in rondas.iterrows():   # número de combinaciones que sobreviven en cada ronda
    ax.annotate(f"{int(r['combinaciones'])} comb.", (r["iteraciones"], 1.02),
                xycoords=("data", "axes fraction"), ha="center", fontweight="bold")
ax.set_xlabel("Recurso: iteraciones de boosting (max_iter)")
ax.set_ylabel("AUC (validación cruzada)")
ax.set_title("Reducción sucesiva: se queda con la mejor mitad en cada ronda", pad=28)
ax.legend(loc="lower right")
fig.tight_layout()
fig.savefig(FIG / "05_reduccion_sucesiva.png", dpi=150)

guardar_resultado("07_reduccion_sucesiva", {
    "metodo": "Reducción sucesiva",
    "mejores_parametros": limpiar_parametros(hs.best_params_),
    "auc_cv": hs.best_score_, "combinaciones": int(rondas["combinaciones"].sum()),
    "ajustes": ajustes, "segundos": segundos, "iteraciones_totales": iteraciones_totales, "auc_prueba": hs.score(X_pru, y_pru),
})
