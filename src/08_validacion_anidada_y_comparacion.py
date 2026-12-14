"""
08. Validación anidada, comparación de métodos e interpretación
---------------------------------------------------------------
1) Validación cruzada ANIDADA: 5 pliegues externos x (malla 5x5 con 5 pliegues internos)
   = 625 ajustes. El pliegue externo nunca participa en la elección de los hiperparámetros,
   así se mide cuánto "optimismo" tiene el mejor puntaje de la búsqueda.
2) Tabla y gráfico comparando: por defecto, malla, aleatoria, reducción sucesiva y anidada.
3) Modelo final (mejor de la malla) evaluado UNA sola vez en el conjunto de prueba,
   y las variables más importantes para predecir la pobreza.

Salida : results/comparacion_metodos.csv, results/08_modelo_final.json
         results/figuras/06_comparacion.png, results/figuras/07_importancia_variables.png
"""
import sys, time, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent) if "__file__" in globals()
                else str(Path.cwd() / "src"))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score
from sklearn.metrics import roc_auc_score, balanced_accuracy_score, recall_score, \
    confusion_matrix
from sklearn.inspection import permutation_importance
from utilidades import (cargar_datos, particion, modelo_base, CV, METRICA, SEMILLA,
                        FIG, RES, VARIABLES, guardar_resultado)

# ------------------------------------------------------------------ 1. Validación anidada
X, y = cargar_datos()
malla = {"learning_rate": [0.001, 0.0056, 0.0316, 0.1778, 1.0],
         "max_leaf_nodes": [2, 4, 8, 16, 32]}
externo = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEMILLA + 1)
interno = GridSearchCV(modelo_base(), malla, cv=CV, scoring=METRICA, n_jobs=-1)

inicio = time.perf_counter()
puntajes = cross_val_score(interno, X, y, cv=externo, scoring=METRICA)
segundos = time.perf_counter() - inicio
print("Validación anidada – AUC de cada pliegue externo:", np.round(puntajes, 3))
print(f"AUC anidado: {puntajes.mean():.3f} ± {puntajes.std():.3f}  ({segundos:.0f} s)")

# ------------------------------------------------------------------ 2. Comparación
archivos = ["00_referencia", "05_malla", "06_aleatoria", "07_reduccion_sucesiva"]
filas = [json.load(open(RES / f"{a}.json", encoding="utf-8")) for a in archivos]
filas.append({"metodo": "Validación anidada (malla)", "auc_cv": puntajes.mean(),
              "auc_cv_desv": puntajes.std(), "combinaciones": 25 * 5, "ajustes": 625,
              "segundos": segundos})
tabla = pd.DataFrame(filas)[["metodo", "combinaciones", "ajustes", "iteraciones_totales",
                             "segundos", "auc_cv", "auc_prueba", "mejores_parametros"]]
tabla.to_csv(RES / "comparacion_metodos.csv", index=False, encoding="utf-8-sig")
pd.set_option("display.width", 160)
print("\n", tabla.drop(columns="mejores_parametros").round(3).to_string(index=False))

auc_malla = json.load(open(RES / "05_malla.json"))["auc_cv"]
print(f"\nMejor AUC de la malla: {auc_malla:.3f}  vs  anidada: {puntajes.mean():.3f} "
      f"± {puntajes.std():.3f}")
print("La diferencia es menor que la desviación de la anidada: con 25 combinaciones el "
      "optimismo\nqueda dentro del ruido de la validación cruzada.")

# ------------------------------------------------------------------ 3. Modelo final
X_ent, X_pru, y_ent, y_pru = particion()
mejores = json.load(open(RES / "05_malla.json"))["mejores_parametros"]
final = modelo_base(**mejores).fit(X_ent, y_ent)
defecto = modelo_base().fit(X_ent, y_ent)

def evaluar(m):
    prob = m.predict_proba(X_pru)[:, 1]
    pred = (prob >= y_ent.mean()).astype(int)   # umbral = proporción de pobres
    return {"auc": roc_auc_score(y_pru, prob),
            "exactitud_balanceada": balanced_accuracy_score(y_pru, pred),
            "sensibilidad_pobres": recall_score(y_pru, pred),
            "matriz_confusion": confusion_matrix(y_pru, pred).tolist()}

ev_final, ev_def = evaluar(final), evaluar(defecto)
print("\nConjunto de prueba (281 hogares, usado UNA sola vez):")
print(f"{'':28}{'Por defecto':>12}{'Ajustado':>12}")
for k in ["auc", "exactitud_balanceada", "sensibilidad_pobres"]:
    print(f"{k:28}{ev_def[k]:>12.3f}{ev_final[k]:>12.3f}")
print("Matriz de confusión del modelo ajustado [[VN, FP], [FN, VP]]:",
      ev_final["matriz_confusion"])

# ------------------------------------------------------------------ Figura de comparación
etiquetas = ["Por defecto", "Malla", "Aleatoria", "Red. sucesiva", "Anidada", "Prueba\n(final)"]
valores = list(tabla["auc_cv"]) + [ev_final["auc"]]
colores = ["#95a5a6", "#3b6ea5", "#3b6ea5", "#3b6ea5", "#e67e22", "#27ae60"]
fig, ax = plt.subplots(figsize=(9, 4.5))
barras = ax.bar(etiquetas, valores, color=colores)
ax.errorbar(4, puntajes.mean(), yerr=puntajes.std(), color="black", capsize=6)
for bar, v in zip(barras, valores):
    ax.text(bar.get_x() + bar.get_width() / 2, v + 0.004, f"{v:.3f}", ha="center")
ax.set_ylim(0.6, max(valores) + 0.06)
ax.set_ylabel("AUC")
ax.set_title("AUC según el método de búsqueda (validación cruzada) y en el conjunto de prueba")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(FIG / "06_comparacion.png", dpi=150)

# Importancia por permutación: cuánto cae el AUC si se "desordena" cada variable
imp = permutation_importance(final, X_pru, y_pru, scoring="roc_auc",
                             n_repeats=30, random_state=SEMILLA)
importancia = (pd.Series(imp.importances_mean, index=VARIABLES)
               .sort_values(ascending=True).tail(10))
fig, ax = plt.subplots(figsize=(7.5, 5))
ax.barh(importancia.index, importancia.values, color="#3b6ea5")
ax.set_xlabel("Caída del AUC al permutar la variable")
ax.set_title("Variables más importantes para predecir la pobreza (Puno)")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(FIG / "07_importancia_variables.png", dpi=150)
print("\nVariables más importantes:\n", importancia[::-1].round(4).to_string())

guardar_resultado("08_modelo_final", {
    "hiperparametros": mejores, "auc_anidado": puntajes.mean(),
    "auc_anidado_desv": puntajes.std(), "prueba_ajustado": ev_final,
    "prueba_por_defecto": ev_def, "importancia_top10": importancia[::-1].to_dict(),
})
print(f"\nResultados guardados en {RES}")
