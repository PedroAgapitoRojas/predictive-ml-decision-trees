import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree
from sklearn.linear_model import LinearRegression
from sklearn.metrics import confusion_matrix, r2_score
from fifo_queue import SistemaProcesamientoFIFO

# --- CONFIGURACIÓN DE RUTAS ABSOLUTAS AUTOMÁTICAS ---
# Detecta la ubicación de este script (src/) y retrocede a la raíz del proyecto
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPORTS_DIR = os.path.join(BASE_DIR, 'reports')
DATA_PATH = os.path.join(BASE_DIR, 'data', 'solicitudes_credito.csv')

# Asegurar que la carpeta 'reports' exista en la raíz del proyecto
os.makedirs(REPORTS_DIR, exist_ok=True)

print("====================================================")
print("📊 FASE 1: TRATAMIENTO DE DATOS FALTANTES (PANDAS)")
print("====================================================")
# Carga de datos con ruta absoluta segura
df = pd.read_csv(DATA_PATH)

df['ingreso_mensual'] = df['ingreso_mensual'].fillna(df['ingreso_mensual'].median())
df['monto_gasto_tarjeta'] = df['monto_gasto_tarjeta'].fillna(df['monto_gasto_tarjeta'].median())
print("✅ Valores nulos imputados con éxito.")
print(df.head(), "\n")

print("====================================================")
print("🔄 FASE 2: SIMULACIÓN DE OPERACIONES EN COLA (FIFO)")
print("====================================================")
cola_banco = SistemaProcesamientoFIFO()

for _, fila in df.iterrows():
    cola_banco.encolar_cliente(fila.to_dict())

print(f"\nTotal en cola de espera: {cola_banco.total_en_espera()}")
print("\n--- Atendiendo las 3 primeras solicitudes del día ---")
for _ in range(3):
    cola_banco.desencolar_cliente()
print("====================================================\n")

print("====================================================")
print("🌳 FASE 3: CLASIFICACIÓN CON ÁRBOL DE DECISIÓN")
print("====================================================")
X_c = df[['edad', 'ingreso_mensual', 'historial_crediticio']]
y_c = df['pago_prestamo']

X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(X_c, y_c, test_size=0.20, random_state=42)

clf = DecisionTreeClassifier(max_depth=3, random_state=42)
clf.fit(X_train_c, y_train_c)
y_pred_c = clf.predict(X_test_c)

print("📌 REGLAS LÓGICAS EXTRAÍDAS DEL ÁRBOL (CÁLCULO DE ENTROPÍA):")
reglas = export_text(clf, feature_names=['edad', 'ingreso_mensual', 'historial_crediticio'])
print(reglas)

# --- GENERAR Y GUARDAR CAPTURA DEL ÁRBOL DE DECISIÓN ---
plt.figure(figsize=(12, 8))
plot_tree(clf, feature_names=['edad', 'ingreso_mensual', 'historial_crediticio'], class_names=['No Paga', 'Paga'], filled=True, rounded=True)
plt.title("Estructura del Árbol de Decisión - BBVA Trainee")

# Ruta absoluta para el archivo del árbol
ruta_guardado_arbol = os.path.join(REPORTS_DIR, 'arbol_decision.png')
plt.savefig(ruta_guardado_arbol, bbox_inches='tight')
plt.close()
print(f"📸 Captura del Árbol de Decisión guardada con éxito en: {ruta_guardado_arbol}")

# --- GENERAR Y GUARDAR CAPTURA DE LA MATRIZ DE CONFUSIÓN ---
cm = confusion_matrix(y_test_c, y_pred_c)
plt.figure(figsize=(6, 4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Predicho No Paga', 'Predicho Paga'], yticklabels=['Real No Paga', 'Real Paga'])
plt.title("Matriz de Confusión - Evaluación de Riesgo")
plt.ylabel('Verdaderos')
plt.xlabel('Predichos')

# Ruta absoluta para el archivo de la matriz
ruta_guardado_matriz = os.path.join(REPORTS_DIR, 'matriz_confusion.png')
plt.savefig(ruta_guardado_matriz, bbox_inches='tight')
plt.close()
print(f"📸 Captura de la Matriz de Confusión guardada con éxito en: {ruta_guardado_matriz}\n")

print("====================================================")
print("📈 FASE 4: REGRESIÓN LINEAL Y COEFICIENTE R²")
print("====================================================")
X_r = df[['edad', 'ingreso_mensual']]
y_r = df['monto_gasto_tarjeta']

X_train_r, X_test_r, y_train_r, y_test_r = train_test_split(X_r, y_r, test_size=0.20, random_state=42)

reg = LinearRegression()
reg.fit(X_train_r, y_train_r)
y_pred_r = reg.predict(X_test_r)

r2 = r2_score(y_test_r, y_pred_r)
print(f"🎯 Coeficiente de Determinación R² (R Cuadrado): {r2:.4f}")
print("====================================================")
