"""
01. Obtención de los datos
--------------------------
Lee los dos módulos de la ENAHO 2024 descargados del portal de microdatos del INEI,
se queda con los hogares del departamento de Puno y une ambos módulos por hogar.

Entrada : data/raw/Sumaria-2024.csv        (Módulo 34: Sumaria, variables calculadas)
          data/raw/Enaho01-2024-100.csv    (Módulo 1: características de la vivienda y del hogar)
Salida  : data/processed/puno_unido_2024.csv
"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1] if "__file__" in globals() else Path.cwd()
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
PROC.mkdir(parents=True, exist_ok=True)

# Los archivos del INEI vienen en codificación latin-1 (por la Ñ de "AÑO")
sumaria = pd.read_csv(RAW / "Sumaria-2024.csv", encoding="latin1", low_memory=False)
vivienda = pd.read_csv(RAW / "Enaho01-2024-100.csv", encoding="latin1", low_memory=False)
print(f"Sumaria (Perú)  : {sumaria.shape[0]:>6} hogares, {sumaria.shape[1]} columnas")
print(f"Vivienda (Perú) : {vivienda.shape[0]:>6} registros, {vivienda.shape[1]} columnas")

# El UBIGEO tiene 6 dígitos (DDPPdd); Puno es el departamento 21
sumaria = sumaria[sumaria["UBIGEO"] // 10000 == 21]
vivienda = vivienda[vivienda["UBIGEO"] // 10000 == 21]

# Variables que se usarán de cada módulo
cols_sumaria = ["CONGLOME", "VIVIENDA", "HOGAR", "UBIGEO", "ESTRATO",
                "MIEPERHO", "PERCEPHO", "POBREZA", "FACTOR07"]
cols_vivienda = ["CONGLOME", "VIVIENDA", "HOGAR",
                 "P101", "P102", "P103", "P103A", "P104", "P105A", "P110", "P111A",
                 "P1121", "P113A", "P1142", "P1143", "P1144", "ALTITUD"]

# Unión por la llave del hogar (conglomerado + vivienda + hogar)
llave = ["CONGLOME", "VIVIENDA", "HOGAR"]
puno = sumaria[cols_sumaria].merge(vivienda[cols_vivienda], on=llave, how="inner")

print(f"\nHogares de Puno con Sumaria y Módulo 1: {len(puno)}")
puno.to_csv(PROC / "puno_unido_2024.csv", index=False)
print(f"Guardado en {PROC / 'puno_unido_2024.csv'}")
