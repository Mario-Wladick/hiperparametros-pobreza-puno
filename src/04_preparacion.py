"""
04. Preparación: partición y modelo de referencia
-------------------------------------------------
Divide los hogares en entrenamiento (75 %) y prueba (25 %) y entrena el modelo con los
hiperparámetros POR DEFECTO. Ese es el punto de partida que la búsqueda debe mejorar.

Salida : results/00_referencia.json
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent) if "__file__" in globals()
                else str(Path.cwd() / "src"))

from sklearn.model_selection import cross_val_score
from utilidades import particion, modelo_base, CV, METRICA, guardar_resultado

X_ent, X_pru, y_ent, y_pru = particion()
print(f"Entrenamiento: {len(X_ent)} hogares ({y_ent.mean():.1%} pobres)")
print(f"Prueba       : {len(X_pru)} hogares ({y_pru.mean():.1%} pobres)")
print(f"Variables    : {X_ent.shape[1]}")

# Hiperparámetros por defecto: learning_rate=0.1, max_leaf_nodes=31, min_samples_leaf=20, l2=0
modelo = modelo_base()
puntajes = cross_val_score(modelo, X_ent, y_ent, cv=CV, scoring=METRICA)
print(f"\nModelo por defecto – AUC por validación cruzada: "
      f"{puntajes.mean():.3f} ± {puntajes.std():.3f}")

guardar_resultado("00_referencia", {
    "metodo": "Por defecto (sin búsqueda)",
    "mejores_parametros": {"learning_rate": 0.1, "max_leaf_nodes": 31,
                           "min_samples_leaf": 20, "l2_regularization": 0.0},
    "auc_cv": puntajes.mean(), "combinaciones": 1, "ajustes": 5,
})
