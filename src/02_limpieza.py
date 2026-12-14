"""
02. Limpieza y construcción de variables
----------------------------------------
Convierte los códigos de la ENAHO en variables con sentido (sí/no, conteos, razones)
y crea la variable objetivo: hogar pobre (1) o no pobre (0).

IMPORTANTE: no se usan las variables de ingreso ni de gasto de la Sumaria, porque la pobreza
monetaria se calcula con el gasto del hogar. Usarlas sería "darle la respuesta" al modelo.

Entrada : data/processed/puno_unido_2024.csv
Salida  : data/processed/hogares_puno_2024.csv
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1] if "__file__" in globals() else Path.cwd()
PROC = ROOT / "data" / "processed"

d = pd.read_csv(PROC / "puno_unido_2024.csv")

# Códigos en blanco o de "valor perdido" pasan a NaN
for c in ["P104", "P105A", "P113A"]:
    d[c] = pd.to_numeric(d[c], errors="coerce")
d.loc[d["P104"] == 99, "P104"] = np.nan

PROVINCIAS = {1: "Puno", 2: "Azángaro", 3: "Carabaya", 4: "Chucuito", 5: "El Collao",
              6: "Huancané", 7: "Lampa", 8: "Melgar", 9: "Moho",
              10: "San Antonio de Putina", 11: "San Román", 12: "Sandia", 13: "Yunguyo"}

h = pd.DataFrame()
# --- Variable objetivo (POBREZA: 1 pobre extremo, 2 pobre no extremo, 3 no pobre)
h["pobre"] = (d["POBREZA"] <= 2).astype(int)

# --- Composición del hogar
h["miembros"] = d["MIEPERHO"]
h["perceptores"] = d["PERCEPHO"]
h["prop_perceptores"] = d["PERCEPHO"] / d["MIEPERHO"]

# --- Ubicación
h["rural"] = (d["ESTRATO"] >= 6).astype(int)           # estratos 6-8 = área rural
h["altitud"] = d["ALTITUD"]

# --- Vivienda
h["habitaciones"] = d["P104"]
h["personas_por_habitacion"] = d["MIEPERHO"] / d["P104"].clip(lower=1)
h["pared_ladrillo"] = (d["P102"] == 1).astype(int)     # ladrillo o bloque de cemento
h["pared_adobe"] = (d["P102"].isin([3, 4])).astype(int)  # adobe o tapia
h["piso_tierra"] = (d["P103"] == 6).astype(int)
h["techo_concreto"] = (d["P103A"] == 1).astype(int)
h["casa_independiente"] = (d["P101"] == 1).astype(int)
h["vivienda_propia"] = (d["P105A"].isin([2, 3, 4])).astype(int)

# --- Servicios básicos
h["agua_red_publica"] = (d["P110"].isin([1, 2])).astype(int)
h["desague_red_publica"] = (d["P111A"].isin([1, 2])).astype(int)
h["sin_servicio_higienico"] = (d["P111A"] == 9).astype(int)   # campo abierto
h["electricidad"] = (d["P1121"] == 1).astype(int)
h["cocina_gas_o_electrica"] = (d["P113A"].isin([1, 2, 3])).astype(int)

# --- Comunicaciones
h["celular"] = d["P1142"].astype(int)
h["internet"] = d["P1144"].astype(int)
h["tv_cable"] = d["P1143"].astype(int)

# --- Datos de apoyo (no entran al modelo)
h["provincia"] = ((d["UBIGEO"] // 100) % 100).map(PROVINCIAS)
h["factor_expansion"] = d["FACTOR07"]

antes = len(h)
h = h.dropna()
print(f"Hogares: {antes} -> {len(h)} después de quitar registros incompletos")
print(f"Hogares pobres: {h['pobre'].sum()} ({h['pobre'].mean():.1%})")

h.to_csv(PROC / "hogares_puno_2024.csv", index=False)
print(f"Guardado en {PROC / 'hogares_puno_2024.csv'}")
