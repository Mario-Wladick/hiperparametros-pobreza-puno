"""
Funciones y configuración compartidas por los scripts de modelado (04 al 08).
Así todos usan exactamente la misma partición, el mismo modelo y la misma validación cruzada.
"""
from pathlib import Path
import json
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.ensemble import HistGradientBoostingClassifier

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
RES = ROOT / "results"
FIG = RES / "figuras"
FIG.mkdir(parents=True, exist_ok=True)

SEMILLA = 2024          # semilla fija: la búsqueda es reproducible
METRICA = "roc_auc"     # las clases están desbalanceadas (35 % pobres): no se usa exactitud

VARIABLES = ["miembros", "perceptores", "prop_perceptores", "rural", "altitud",
             "habitaciones", "personas_por_habitacion", "pared_ladrillo", "pared_adobe",
             "piso_tierra", "techo_concreto", "casa_independiente", "vivienda_propia",
             "agua_red_publica", "desague_red_publica", "sin_servicio_higienico",
             "electricidad", "cocina_gas_o_electrica", "celular", "internet", "tv_cable"]

# Validación cruzada estratificada de 5 pliegues (misma proporción de pobres en cada pliegue)
CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEMILLA)


def cargar_datos():
    """Devuelve X, y completos (todos los hogares de Puno)."""
    h = pd.read_csv(PROC / "hogares_puno_2024.csv")
    return h[VARIABLES], h["pobre"]


def particion():
    """75 % entrenamiento / 25 % prueba, estratificado. El conjunto de prueba
    no se toca durante la búsqueda: solo se usa una vez, al final."""
    X, y = cargar_datos()
    return train_test_split(X, y, test_size=0.25, stratify=y, random_state=SEMILLA)


def modelo_base(**kwargs):
    """Gradient boosting basado en histogramas (scikit-learn).
    No necesita escalado, así que no hace falta un pipeline de preprocesamiento."""
    params = dict(max_iter=200, early_stopping=False, random_state=SEMILLA)
    params.update(kwargs)
    return HistGradientBoostingClassifier(**params)


def limpiar_parametros(params):
    """Convierte los valores de numpy a números normales (enteros si corresponde)."""
    return {k: int(v) if float(v).is_integer() and k != "learning_rate" else round(float(v), 4)
            for k, v in params.items()}


def guardar_resultado(nombre, datos):
    """Guarda los resultados de cada método en results/<nombre>.json"""
    with open(RES / f"{nombre}.json", "w", encoding="utf-8") as f:
        json.dump(datos, f, indent=2, ensure_ascii=False, default=float)
