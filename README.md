# Búsqueda de hiperparámetros: predicción de la pobreza monetaria en hogares de Puno (ENAHO)

**Curso:** Ciencia de Datos · 2026-II · FINESI – UNA Puno
**Tema 2:** Búsqueda de hiperparámetros
**Autor:** Mario Wilfredo Ramírez Puma

## Problema

¿Se puede predecir si un hogar de la región Puno es **pobre o no pobre** a partir de sus características
(tamaño del hogar, área urbana o rural, educación del jefe de hogar, servicios de la vivienda, etc.)?

Se entrena un modelo de clasificación y se comparan distintos métodos para elegir sus hiperparámetros:

- Búsqueda en malla (grid search)
- Búsqueda aleatoria (random search)
- Reducción sucesiva (successive halving)
- Validación cruzada anidada, para estimar el desempeño sin optimismo

## Datos

- **Fuente:** Encuesta Nacional de Hogares (ENAHO) – INEI, Módulo Sumaria (variables calculadas).
- **Descarga:** portal de microdatos del INEI: https://proyectos.inei.gob.pe/microdatos/
- **Filtro:** hogares del departamento de Puno (los dos primeros dígitos del ubigeo son `21`).
- **Variable objetivo:** `pobreza` → pobre (pobre extremo + pobre no extremo) vs. no pobre.

Los archivos descargados se guardan en `data/raw/` y los datos limpios en `data/processed/`.

## Estructura del repositorio

```
hiperparametros-pobreza-puno/
├── data/
│   ├── raw/            # datos originales de la ENAHO
│   └── processed/      # datos limpios de Puno
├── src/                # scripts de Python, en orden de ejecución
├── results/
│   └── figuras/        # gráficos y tablas de resultados
├── requirements.txt
└── README.md
```

## Cómo reproducir

1. Clonar el repositorio:
   ```bash
   git clone https://github.com/USUARIO/hiperparametros-pobreza-puno.git
   cd hiperparametros-pobreza-puno
   ```
2. Crear un entorno virtual e instalar las librerías:
   ```bash
   python -m venv .venv
   # Windows: .venv\Scripts\activate    |  Linux/Mac: source .venv/bin/activate
   pip install -r requirements.txt
   ```
3. Descargar el módulo Sumaria de la ENAHO y colocarlo en `data/raw/`.
4. Ejecutar los scripts de `src/` en orden numérico (se completan en los siguientes commits).

## Herramientas

Python · Positron · pandas · scikit-learn · matplotlib

## Proceso de ciencia de datos (commits)

| # | Etapa |
|---|-------|
| 1 | Estructura del proyecto y README |
| 2 | Obtención de los datos (ENAHO) |
| 3 | Limpieza y filtrado de hogares de Puno |
| 4 | Análisis exploratorio |
| 5 | Preparación de variables y división entrenamiento/prueba |
| 6 | Búsqueda en malla |
| 7 | Búsqueda aleatoria y reducción sucesiva |
| 8 | Validación anidada, comparación e interpretación |
