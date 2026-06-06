# 🤖 Pipeline Predictivo Financiero con Simulación Lógica PEPS/FIFO

Este proyecto implementa una solución integral de Ingeniería de Datos y Machine Learning aplicada al entorno financiero y de evaluación de riesgos del negocio bancario. Combina el tratamiento estadístico de datos, la gestión estructural de flujos y algoritmos predictivos robustos.

## 📁 Estructura del Proyecto
```text
predictive-ml-decision-trees/
│
├── data/
│   └── solicitudes_credito.csv     # Dataset con 100 registros y nulos estratégicos
│
├── reports/                        # Reportes y evidencias gráficas automatizadas
│   ├── arbol_decision.png
│   └── matriz_confusion.png
│
├── src/
│   ├── fifo_queue.py               # Módulo estructural de la cola de atención
│   └── train_model.py              # Script principal del pipeline predictivo
│
└── README.md                       # Documentación técnica del repositorio
```

## 🛠️ Componentes y Arquitectura del Sistema
1. **Tratamiento de Datos Faltantes (Pandas & NumPy):** Identificación, análisis exploratorio y corrección automatizada de registros nulos en variables financieras mediante imputación por tendencia central (mediana aritmética).
2. **Estructura de Datos Lógica (FIFO / PEPS):** Simulación exacta del flujo de atención de solicitudes crediticias por estricto orden de llegada mediante el uso de colas dobles optimizadas (`collections.deque`).
3. **Flujo de Modelado (Split 80/20):** Segmentación metodológica estricta para garantizar una fase sólida de entrenamiento (Train) y un entorno aislado de validación predictiva (Test).

## 🧮 Fundamentos Matemáticos y Estadísticos Aplicados
Los modelos no solo se ejecutan a nivel de código, sino que se respaldan en pilares analíticos certificados:
* **Árboles de Decisión (Teoría de la Información):** El algoritmo evalúa el desorden de las variables mediante métricas de entropía para realizar los cortes lógicos óptimos en cada nodo de riesgo.
* **Regresión Lineal (Álgebra Lineal):** Uso de matrices para la estimación de coeficientes bajo el método de mínimos cuadrados ordinarios, minimizando el Error Cuadrático Medio de los consumos predictivos.
* **Métricas de Evaluación Avanzada:** Validación de modelos a través del análisis de la **Matriz de Confusión** (precisión de clasificación) y del coeficiente de determinación **R² (R Cuadrado)** para medir la variabilidad explicada.

## 📊 Evidencias Gráficas y Reportes Generados
El pipeline renderiza y exporta automáticamente a la carpeta `/reports` los resultados visuales del entrenamiento para su auditoría técnica:

### 1. Estructura del Árbol de Decisión
Reglas lógicas deducidas para la aprobación o denegación de créditos:
![Árbol de Decisión](reports/arbol_decision.png)

### 2. Matriz de Confusión
Evaluación analítica del balance entre Verdaderos Positivos y control de Falsos Positivos:
![Matriz de Confusión](reports/matriz_confusion.png)

## 🚀 Requisitos e Instalación
Para ejecutar este pipeline localmente dentro de tu entorno virtual de Python, instala las dependencias ejecutando:
```bash
pip install numpy pandas scikit-learn matplotlib seaborn
```
Y ejecuta el script principal desde la raíz:
```bash
python src/train_model.py
```
