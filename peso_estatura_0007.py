# =====================================================
# EJEMPLO 1: Predicción de PESO a partir de ESTATURA
# Aprendizaje Supervisado - Regresión Lineal
# =====================================================
print("Alexandro Aguilar NC 0007")
# 1️⃣ IMPORTAR LIBRERÍAS
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

# 2️⃣ CREAR LOS DATOS (simulamos 20 personas)
# Estaturas en metros (entre 1.50 y 1.90)
np.random.seed(42)  # Para que los resultados sean siempre iguales
estaturas = np.random.uniform(1.50, 1.90, 20)

# Pesos generados con una fórmula + ruido realista
# Fórmula base: peso ≈ 60 + 40*(estatura - 1.5)
pesos = 60 + 40 * (estaturas - 1.5) + np.random.normal(0, 3, 20)

# Crear tabla (DataFrame)
datos = pd.DataFrame({
    'Estatura_m': estaturas,
    'Peso_kg': pesos
})

print(" Primeros 5 datos:")
print(datos.head())

# 3️⃣ SEPARAR EN "ENTRENAMIENTO" Y "PRUEBA"
# X = entrada (estatura), y = salida (peso)
X = datos[['Estatura_m']]   # debe ser matriz (con doble corchete)
y = datos['Peso_kg']        # vector

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
# test_size=0.2 → 80% para entrenar, 20% para probar

# 4️⃣ ENTRENAR EL MODELO
modelo = LinearRegression()
modelo.fit(X_train, y_train)   # ¡Aquí el modelo "aprende"!

# 5️⃣ HACER PREDICCIONES
predicciones = modelo.predict(X_test)

# 6️⃣ EVALUAR EL MODELO
mse = mean_squared_error(y_test, predicciones)
r2 = r2_score(y_test, predicciones)

print(f"\n Error cuadrático medio (MSE): {mse:.2f}")
print(f" R² (qué tan bien ajusta, 1 es perfecto): {r2:.3f}")
print(f" Fórmula aprendida: Peso = {modelo.intercept_:.2f} + {modelo.coef_[0]:.2f} * Estatura")

# 7️⃣ PREDECIR UN CASO NUEVO
nueva_estatura = pd.DataFrame({'Estatura_m': [1.75]})  # persona de 1.75 m
peso_predicho = modelo.predict(nueva_estatura)
print(f"\n Para una persona de 1.75 m, el peso predicho es: {peso_predicho[0]:.2f} kg")

# 8️⃣ VISUALIZAR RESULTADOS
plt.figure(figsize=(10, 6))
sns.set_theme(style="whitegrid")

# Puntos de entrenamiento (azul) y prueba (rojo)
sns.scatterplot(x=X_train['Estatura_m'], y=y_train,
                color='blue', s=80, label='Entrenamiento')
sns.scatterplot(x=X_test['Estatura_m'], y=y_test,
                color='red', s=80, label='Prueba', marker='X')

# Línea de regresión
x_linea = pd.DataFrame({'Estatura_m': np.linspace(1.5, 1.9, 100)})
y_linea = modelo.predict(x_linea)
plt.plot(x_linea, y_linea, color='green', linewidth=2, label='Línea del modelo')

# Punto de la predicción nueva
plt.scatter(1.75, peso_predicho, color='orange',
            s=150, marker='*', zorder=5, label='Nueva predicción')

plt.title(' Predicción de Peso a partir de Estatura 0007', fontsize=14, fontweight='bold')
plt.xlabel('Estatura (m)')
plt.ylabel('Peso (kg)')
plt.legend()
plt.tight_layout()
plt.show()
print("Alexandro Aguilar NC 0007")
