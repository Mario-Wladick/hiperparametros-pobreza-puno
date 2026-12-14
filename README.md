# Búsqueda de hiperparámetros: predicción de la pobreza monetaria en hogares de Puno (ENAHO 2024)

**Curso:** Ciencia de Datos · 2026-II · FINESI – UNA Puno
**Tema 2:** Búsqueda de hiperparámetros
**Autor:** Mario Wilfredo Ramírez Puma

## Problema

¿Se puede predecir si un hogar de la región Puno es **pobre o no pobre** solo con las características
de su vivienda, sus servicios y su composición (sin preguntarle cuánto gana ni cuánto gasta)?

Un modelo así sirve, por ejemplo, para focalizar programas sociales cuando no se tiene información
de ingresos. Se usa un modelo de **gradient boosting** (`HistGradientBoostingClassifier`) y se
comparan distintos métodos para elegir sus hiperparámetros:

| Método | Qué hace |
|--------|----------|
| Búsqueda en malla | Prueba todas las combinaciones de una lista (5 × 5) |
| Búsqueda aleatoria | Muestra 25 combinaciones al azar de 4 hiperparámetros |
| Reducción sucesiva | Empieza con 32 combinaciones con poco recurso y se queda con la mejor mitad |
| Validación anidada | Estima el desempeño real del procedimiento, sin el optimismo del máximo |

## Datos

- **Fuente:** Encuesta Nacional de Hogares (ENAHO) 2024 – INEI, portal de microdatos
  (https://proyectos.inei.gob.pe/microdatos/), *ENAHO Metodología ACTUALIZADA → Condiciones de Vida
  y Pobreza → 2024 → Anual (Ene-Dic)*.
  - Módulo 34: Sumarias (variables calculadas) → `data/raw/Sumaria-2024.csv`
  - Módulo 1: Características de la vivienda y del hogar → `data/raw/Enaho01-2024-100.csv`
- **Filtro:** departamento de Puno (los dos primeros dígitos del UBIGEO son `21`): **1 123 hogares**.
- **Variable objetivo:** `pobre` = 1 si `POBREZA` es pobre extremo o pobre no extremo (34,8 % de los hogares).
- **Variables explicativas (21):** miembros del hogar, perceptores de ingreso, área rural, altitud,
  habitaciones, hacinamiento, material de paredes, piso y techo, tenencia de la vivienda, agua, desagüe,
  electricidad, combustible para cocinar, celular, internet y TV por cable.
- **No se usan** las variables de ingreso ni de gasto, porque la pobreza monetaria se calcula con el gasto:
  usarlas sería darle la respuesta al modelo.

## Resultados

| Método | Combinaciones | Ajustes | AUC (validación cruzada) | AUC (prueba) |
|--------|:---:|:---:|:---:|:---:|
| Por defecto (sin búsqueda) | 1 | 5 | 0,675 | 0,672 |
| Malla 5 × 5 | 25 | 125 | **0,738** | **0,711** |
| Aleatoria (25) | 25 | 125 | 0,733 | 0,707 |
| Reducción sucesiva | 62 | 310 (20 000 árboles vs. 25 000) | 0,725 | 0,689 |
| Validación anidada (malla) | 25 por pliegue | 625 | 0,741 ± 0,020 | – |

- Buscar hiperparámetros **mejora el AUC de 0,675 a 0,738**. Con los valores por defecto el modelo
  se sobreajusta; los mejores modelos son **muy simples** (árboles de 2 o 3 hojas).
- El mejor valor de `max_leaf_nodes` (2) está en el **borde** de la malla, pero 2 es el mínimo posible,
  así que no se puede ampliar más.
- Con el mismo presupuesto, la búsqueda aleatoria explora 4 hiperparámetros y 25 valores distintos de
  `learning_rate`, y llega a un resultado muy parecido.
- El AUC en el conjunto de prueba (0,711) es **menor** que el mejor puntaje de la búsqueda (0,738):
  ese es el optimismo de quedarse con el máximo.
- Las variables más importantes son: **cocinar con gas o electricidad**, **techo de concreto**,
  **número de miembros**, **personas por habitación** y **piso de tierra**.

Las figuras están en `results/figuras/` y la tabla completa en `results/comparacion_metodos.csv`.

## Estructura del repositorio

```
hiperparametros-pobreza-puno/
├── data/
│   ├── raw/            # módulos originales de la ENAHO 2024
│   └── processed/      # hogares de Puno unidos y limpios
├── src/
│   ├── 01_obtener_datos.py                    # lectura, filtro de Puno y unión de módulos
│   ├── 02_limpieza.py                         # variables y objetivo
│   ├── 03_exploratorio.py                     # análisis exploratorio
│   ├── 04_preparacion.py                      # partición 75/25 y modelo por defecto
│   ├── 05_busqueda_malla.py                   # grid search
│   ├── 06_busqueda_aleatoria.py               # random search
│   ├── 07_reduccion_sucesiva.py               # successive halving
│   ├── 08_validacion_anidada_y_comparacion.py # nested CV, comparación e importancia
│   └── utilidades.py                          # configuración común (semilla, CV, modelo)
├── results/            # resultados (.json, .csv) y figuras
├── requirements.txt
└── README.md
```

## Cómo reproducir

1. Clonar el repositorio:
   ```bash
   git clone https://github.com/Mario-Wladick/hiperparametros-pobreza-puno.git
   cd hiperparametros-pobreza-puno
   ```
2. Crear un entorno virtual e instalar las librerías (Python 3.10 o superior):
   ```bash
   python -m venv .venv
   # Windows: .venv\Scripts\activate    |  Linux/Mac: source .venv/bin/activate
   pip install -r requirements.txt
   ```
3. Ejecutar los scripts en orden (en Positron: abrir cada archivo y usar *Run Python File*):
   ```bash
   python src/01_obtener_datos.py
   python src/02_limpieza.py
   python src/03_exploratorio.py
   python src/04_preparacion.py
   python src/05_busqueda_malla.py
   python src/06_busqueda_aleatoria.py
   python src/07_reduccion_sucesiva.py
   python src/08_validacion_anidada_y_comparacion.py
   ```
   Todo el proceso tarda alrededor de 2 minutos. La semilla está fija (`SEMILLA = 2024`), así que
   los resultados se repiten.

## Herramientas

Python · Positron · pandas · scikit-learn · scipy · matplotlib

## Referencias

- Bergstra, J., y Bengio, Y. (2012). Random search for hyper-parameter optimization. *JMLR*, 13, 281–305.
- Bischl, B. et al. (2023). Hyperparameter optimization: Foundations, algorithms, best practices, and
  open challenges. *WIREs Data Mining and Knowledge Discovery*, 13(2), e1484.
- Li, L. et al. (2018). Hyperband: A novel bandit-based approach to hyperparameter optimization. *JMLR*, 18(185).
- INEI (2025). Encuesta Nacional de Hogares 2024 – Condiciones de Vida y Pobreza.
