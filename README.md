# MLOps: segmentacion de clientes

Proyecto educativo inspirado en el laboratorio de Mall Customers. Construye segmentos con KMeans, entrena clasificadores supervisados para predecir esos segmentos, registra experimentos en MLflow, expone predicciones con FastAPI y presenta una interfaz Streamlit. Prometheus y Grafana recopilan y visualizan metricas de la API.

Integrantes: Luis Gerardo Restrepo, Dilmer Gutierrez y Sergio Luis Pantoja Lasso. Consulta [CONTRIBUTORS.md](CONTRIBUTORS.md).

Informe del laboratorio: [informe_laboratorio_mlops.pdf](informe_laboratorio_mlops.pdf).

> Los numeros asignados por KMeans son etiquetas arbitrarias: pueden cambiar entre ejecuciones y no significan por si solos "premium" u otra categoria comercial.

## Requisitos

- Python 3.11 o superior
- Docker Desktop con Docker Compose

## Preparacion (PowerShell)

Desde la carpeta del proyecto:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
$env:PYTHONIOENCODING = "utf-8"
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Descarga el archivo Mall Customers CSV de [MachineLearningNotebooks](https://github.com/atilsamancioglu/MachineLearningNotebooks/blob/master/27-mall_customers.csv) y guardalo como `data/raw/Mall_Customers.csv`. El directorio `data/raw` se crea al descargar el archivo.

## Flujo de trabajo

Abre terminales separadas, manteniendo el entorno virtual activado en cada una.

1. Inicia el servidor de MLflow:

   ```powershell
   mlflow server --host 127.0.0.1 --port 5000
   ```

2. Procesa los datos y crea los segmentos:

   ```powershell
   python -m src.data
   python -m src.clustering
   ```

   Se generan los CSV procesados, resumen por segmento y figuras de PCA, codo y silhouette.

3. Entrena y registra los tres clasificadores en MLflow:

   ```powershell
   python -m src.train
   ```

   Abre http://127.0.0.1:5000 para revisar las ejecuciones y sus metricas.

4. Registra el mejor modelo bajo el alias `champion` y pruebalo:

   ```powershell
   python -m src.register_model
   python -m src.predict
   ```

5. Inicia la API:

   ```powershell
   uvicorn api.main:app --reload --host 127.0.0.1 --port 8000
   ```

   Documentacion interactiva: http://127.0.0.1:8000/docs. Verificacion: http://127.0.0.1:8000/health.

6. Inicia Streamlit en otra terminal:

   ```powershell
   streamlit run app/streamlit_app.py
   ```

   Abre http://localhost:8501.

7. Inicia Prometheus y Grafana (la API debe seguir ejecutandose):

   ```powershell
   $env:GRAFANA_ADMIN_PASSWORD = "elige-una-clave-local"
   docker compose up -d
   ```

   Prometheus: http://localhost:9090. Grafana: http://localhost:3000, usuario `admin` y la clave definida arriba. Prometheus queda provisionado como fuente de datos. Consulta `mall_customer_predictions_total`, `rate(mall_customer_predictions_total[1m])`, `mall_customer_prediction_latency_seconds_bucket` y `mall_customer_segment_predictions_total`.

Las predicciones quedan registradas en `data/monitoring/api_predictions_log.csv`. La API carga el alias del modelo al iniciar; si MLflow o el alias no estan disponibles, el servicio falla al arrancar en vez de aceptar predicciones sin modelo.

## Pruebas

```powershell
pytest
```

## Estructura

```text
api/       API FastAPI y metricas Prometheus
app/       Interfaz Streamlit
data/      CSV de entrada, datos derivados y log de predicciones
docker/    Configuracion de Prometheus y provision de Grafana
reports/   Figuras y metricas de entrenamiento
src/       Preprocesamiento, clustering, entrenamiento y registro
tests/     Pruebas unitarias
```
