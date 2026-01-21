# Portfolio Challenge - Análisis de Riesgo-Retorno

## 📋 Descripción

Script para analizar las características de riesgo-retorno de 50 activos financieros del Portfolio Challenge.

## 🚀 Instalación

Instala las dependencias necesarias:

```bash
pip install pandas numpy matplotlib seaborn openpyxl
```

O usa el archivo requirements.txt:

```bash
pip install -r requirements.txt
```

## 📊 Uso

Ejecuta el script desde la carpeta `portfolio_challenge`:

```bash
cd ~/Desktop/portfolio_challenge
python analisis_riesgo_retorno.py
```

## 📈 Outputs Generados

El script genera los siguientes archivos:

### Datos
- **estadisticas_activos.csv**: Todas las estadísticas en formato CSV
- **estadisticas_activos.xlsx**: Excel con múltiples hojas:
  - Todas_Estadisticas: Tabla completa
  - Top_20_Sharpe: Top 20 activos por Sharpe Ratio
  - Resumen: Métricas generales

### Visualizaciones
- **riesgo_retorno_scatter.png**: Gráfico de dispersión riesgo vs retorno
- **sharpe_ratio_histogram.png**: Distribución de Sharpe Ratios
- **top_20_sharpe.png**: Ranking de top 20 activos
- **correlacion_top20.png**: Matriz de correlación de mejores activos
- **distribucion_retornos_top5.png**: Histogramas de retornos del top 5

## 📊 Métricas Calculadas

Para cada activo se calcula:

- **Retorno medio diario y anualizado** (252 días/año)
- **Volatilidad diaria y anualizada**
- **Sharpe Ratio** (asumiendo tasa libre de riesgo = 0)
- **Skewness** (asimetría de la distribución)
- **Kurtosis** (curtosis - colas de la distribución)
- **VaR 95%** (Value at Risk al 95%)
- **CVaR 95%** (Conditional VaR - pérdida esperada en el peor 5%)
- **Retornos mínimo y máximo**
- **Porcentaje de días positivos**

## 🎯 Siguiente Paso

Una vez analizado el riesgo-retorno de cada activo, el siguiente paso será:
- Calcular la matriz de covarianzas completa
- Implementar optimización de portfolio (maximizar Sharpe Ratio)
- Aplicar restricciones del challenge

## 📝 Notas

- Los retornos asumen periodicidad diaria
- Anualización usa 252 días de trading
- Sharpe Ratio calculado con tasa libre de riesgo = 0
