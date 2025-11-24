# Reducción de Dimensionalidad — Comprar vs Alquilar
He aplicado PCA (Análisis de Componentes Principales) para condensar 9 variables financieras/personales en un subespacio de menor dimensión, con el objetivo de facilitar visualización y análisis posteriores.

**Dataset:** `comprar_alquilar.csv`  
**Muestras:** 202 personas | 9 variables

## Resultados principales
- Algoritmo: **PCA** con `StandardScaler`
- Componentes necesarios para > 80% de varianza: **5**
- Varianza explicada con 5 componentes: **82.3%**
- Varianza explicada con 2 componentes: **47.1%**

**Conclusión clave:**  Escalar las variables es esencial aquí. Sin escalamiento, PCA queda dominado por variables con magnitud muy alta (p. ej. precio de vivienda). Tras escalar, los componentes resultan más equilibrados e interpretables.

## Archivos
- `comprar_alquilar.csv` — dataset original
- `Algoritmo de reducción comprar_alquilar.csv.ipynb` — notebook con el flujo completo: carga, preprocesamiento, PCA y visualizaciones
- `best_pca_model.pkl` — PCA entrenado (5 componentes)
- `scaler.pkl` — `StandardScaler` entrenado (necesario para transformar nuevas muestras)

## Uso rápido
```python
import joblib
import pandas as pd

# Cargar modelo y escalador
pca = joblib.load('best_pca_model.pkl')
scaler = joblib.load('scaler.pkl')

# Ejemplo: nueva persona (mismo orden que el dataset)
nueva_persona = [[6000, 1000, 0, 600, 50000, 400000, 0, 2, 2]]
nueva_persona_scaled = scaler.transform(nueva_persona)
datos_reducidos = pca.transform(nueva_persona_scaled)

print('Datos reducidos a 5 dimensiones:')
print(datos_reducidos)
