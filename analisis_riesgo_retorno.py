"""
Análisis de Características Riesgo-Retorno de Activos
Portfolio Challenge
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Configuración
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

class AnalizadorActivos:
    """Clase para analizar características de riesgo-retorno de activos"""
    
    def __init__(self, filepath):
        """
        Inicializa el analizador con los datos
        
        Args:
            filepath: ruta al archivo CSV con los retornos
        """
        self.df = pd.read_csv(filepath)
        self.n_activos = len(self.df.columns)
        self.n_periodos = len(self.df)
        self.resultados = None
        
        print(f"📊 Datos cargados: {self.n_periodos} periodos, {self.n_activos} activos")
    
    def calcular_estadisticas(self):
        """Calcula estadísticas de riesgo-retorno para cada activo"""
        
        resultados = []
        
        for columna in self.df.columns:
            retornos = self.df[columna]
            
            # Estadísticas básicas
            media = retornos.mean()
            volatilidad = retornos.std()
            
            # Retorno anualizado (asumiendo datos diarios, 252 días/año)
            retorno_anual = media * 252
            
            # Volatilidad anualizada
            vol_anual = volatilidad * np.sqrt(252)
            
            # Sharpe Ratio (asumiendo tasa libre de riesgo = 0)
            sharpe = retorno_anual / vol_anual if vol_anual != 0 else 0
            
            # Estadísticas adicionales
            skewness = retornos.skew()
            kurtosis = retornos.kurtosis()
            min_retorno = retornos.min()
            max_retorno = retornos.max()
            
            # VaR al 95% (Value at Risk)
            var_95 = retornos.quantile(0.05)
            
            # CVaR (Conditional Value at Risk) - promedio de pérdidas peores que VaR
            cvar_95 = retornos[retornos <= var_95].mean()
            
            # Máxima racha de retornos positivos/negativos
            rachas_positivas = (retornos > 0).astype(int)
            rachas_negativas = (retornos < 0).astype(int)
            
            resultados.append({
                'Activo': columna,
                'Retorno_Medio_Diario': media,
                'Volatilidad_Diaria': volatilidad,
                'Retorno_Anual': retorno_anual,
                'Volatilidad_Anual': vol_anual,
                'Sharpe_Ratio': sharpe,
                'Skewness': skewness,
                'Kurtosis': kurtosis,
                'Min_Retorno': min_retorno,
                'Max_Retorno': max_retorno,
                'VaR_95': var_95,
                'CVaR_95': cvar_95,
                'N_Dias_Positivos': (retornos > 0).sum(),
                'N_Dias_Negativos': (retornos < 0).sum(),
                'Pct_Dias_Positivos': (retornos > 0).mean() * 100
            })
        
        self.resultados = pd.DataFrame(resultados)
        return self.resultados
    
    def mostrar_resumen(self):
        """Muestra resumen de las estadísticas calculadas"""
        
        if self.resultados is None:
            print("⚠️  Primero debes calcular las estadísticas")
            return
        
        print("\n" + "="*80)
        print("📈 RESUMEN DE CARACTERÍSTICAS RIESGO-RETORNO")
        print("="*80)
        
        print(f"\n🎯 TOP 10 ACTIVOS POR SHARPE RATIO:")
        top_sharpe = self.resultados.nlargest(10, 'Sharpe_Ratio')[
            ['Activo', 'Retorno_Anual', 'Volatilidad_Anual', 'Sharpe_Ratio']
        ]
        print(top_sharpe.to_string(index=False))
        
        print(f"\n📊 ESTADÍSTICAS GENERALES:")
        print(f"  - Retorno anual promedio: {self.resultados['Retorno_Anual'].mean():.2%}")
        print(f"  - Volatilidad anual promedio: {self.resultados['Volatilidad_Anual'].mean():.2%}")
        print(f"  - Sharpe Ratio promedio: {self.resultados['Sharpe_Ratio'].mean():.3f}")
        print(f"  - Sharpe Ratio máximo: {self.resultados['Sharpe_Ratio'].max():.3f}")
        print(f"  - Sharpe Ratio mínimo: {self.resultados['Sharpe_Ratio'].min():.3f}")
        
        print(f"\n⚠️  ACTIVOS MÁS RIESGOSOS (mayor volatilidad):")
        top_vol = self.resultados.nlargest(5, 'Volatilidad_Anual')[
            ['Activo', 'Volatilidad_Anual', 'Retorno_Anual']
        ]
        print(top_vol.to_string(index=False))
        
        print(f"\n🛡️  ACTIVOS MENOS RIESGOSOS (menor volatilidad):")
        low_vol = self.resultados.nsmallest(5, 'Volatilidad_Anual')[
            ['Activo', 'Volatilidad_Anual', 'Retorno_Anual']
        ]
        print(low_vol.to_string(index=False))
    
    def crear_visualizaciones(self, output_dir='.'):
        """Crea visualizaciones de las características de riesgo-retorno"""
        
        if self.resultados is None:
            print("⚠️  Primero debes calcular las estadísticas")
            return
        
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)
        
        # 1. Gráfico Riesgo-Retorno (scatter plot)
        fig, ax = plt.subplots(figsize=(12, 8))
        
        scatter = ax.scatter(
            self.resultados['Volatilidad_Anual'] * 100,
            self.resultados['Retorno_Anual'] * 100,
            c=self.resultados['Sharpe_Ratio'],
            s=100,
            alpha=0.6,
            cmap='RdYlGn',
            edgecolors='black',
            linewidth=0.5
        )
        
        # Añadir etiquetas a los mejores activos
        top_5 = self.resultados.nlargest(5, 'Sharpe_Ratio')
        for idx, row in top_5.iterrows():
            ax.annotate(
                row['Activo'],
                (row['Volatilidad_Anual'] * 100, row['Retorno_Anual'] * 100),
                fontsize=8,
                alpha=0.7
            )
        
        ax.set_xlabel('Volatilidad Anualizada (%)', fontsize=12)
        ax.set_ylabel('Retorno Anualizado (%)', fontsize=12)
        ax.set_title('Perfil Riesgo-Retorno de Activos\n(Color = Sharpe Ratio)', 
                     fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3)
        
        cbar = plt.colorbar(scatter, ax=ax)
        cbar.set_label('Sharpe Ratio', fontsize=10)
        
        plt.tight_layout()
        plt.savefig(output_path / 'riesgo_retorno_scatter.png', dpi=300, bbox_inches='tight')
        print(f"✅ Guardado: riesgo_retorno_scatter.png")
        plt.close()
        
        # 2. Histograma de Sharpe Ratios
        fig, ax = plt.subplots(figsize=(10, 6))
        
        ax.hist(self.resultados['Sharpe_Ratio'], bins=30, edgecolor='black', alpha=0.7)
        ax.axvline(self.resultados['Sharpe_Ratio'].mean(), 
                   color='red', linestyle='--', linewidth=2, label='Media')
        ax.axvline(self.resultados['Sharpe_Ratio'].median(), 
                   color='green', linestyle='--', linewidth=2, label='Mediana')
        
        ax.set_xlabel('Sharpe Ratio', fontsize=12)
        ax.set_ylabel('Frecuencia', fontsize=12)
        ax.set_title('Distribución de Sharpe Ratios', fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(output_path / 'sharpe_ratio_histogram.png', dpi=300, bbox_inches='tight')
        print(f"✅ Guardado: sharpe_ratio_histogram.png")
        plt.close()
        
        # 3. Top 20 activos por Sharpe
        fig, ax = plt.subplots(figsize=(12, 8))
        
        top_20 = self.resultados.nlargest(20, 'Sharpe_Ratio')
        colors = ['green' if x > 0 else 'red' for x in top_20['Sharpe_Ratio']]
        
        ax.barh(range(len(top_20)), top_20['Sharpe_Ratio'], color=colors, alpha=0.7)
        ax.set_yticks(range(len(top_20)))
        ax.set_yticklabels(top_20['Activo'])
        ax.set_xlabel('Sharpe Ratio', fontsize=12)
        ax.set_title('Top 20 Activos por Sharpe Ratio', fontsize=14, fontweight='bold')
        ax.axvline(0, color='black', linestyle='-', linewidth=0.5)
        ax.grid(True, alpha=0.3, axis='x')
        
        plt.tight_layout()
        plt.savefig(output_path / 'top_20_sharpe.png', dpi=300, bbox_inches='tight')
        print(f"✅ Guardado: top_20_sharpe.png")
        plt.close()
        
        # 4. Heatmap de correlación (top 20 activos)
        fig, ax = plt.subplots(figsize=(14, 12))
        
        top_activos = top_20['Activo'].tolist()
        corr_matrix = self.df[top_activos].corr()
        
        sns.heatmap(corr_matrix, annot=False, cmap='coolwarm', center=0,
                    square=True, linewidths=0.5, cbar_kws={"shrink": 0.8})
        
        ax.set_title('Matriz de Correlación - Top 20 Activos por Sharpe', 
                     fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        plt.savefig(output_path / 'correlacion_top20.png', dpi=300, bbox_inches='tight')
        print(f"✅ Guardado: correlacion_top20.png")
        plt.close()
        
        # 5. Distribución de retornos (ejemplo con top 5)
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        axes = axes.flatten()
        
        top_5 = self.resultados.nlargest(5, 'Sharpe_Ratio')
        
        for idx, (_, row) in enumerate(top_5.iterrows()):
            activo = row['Activo']
            retornos = self.df[activo]
            
            axes[idx].hist(retornos * 100, bins=50, edgecolor='black', alpha=0.7)
            axes[idx].axvline(retornos.mean() * 100, color='red', 
                             linestyle='--', linewidth=2, label='Media')
            axes[idx].set_xlabel('Retorno (%)', fontsize=10)
            axes[idx].set_ylabel('Frecuencia', fontsize=10)
            axes[idx].set_title(f'{activo} (Sharpe: {row["Sharpe_Ratio"]:.3f})', 
                               fontsize=11, fontweight='bold')
            axes[idx].legend()
            axes[idx].grid(True, alpha=0.3)
        
        # Ocultar el último subplot si no se usa
        axes[-1].axis('off')
        
        plt.tight_layout()
        plt.savefig(output_path / 'distribucion_retornos_top5.png', dpi=300, bbox_inches='tight')
        print(f"✅ Guardado: distribucion_retornos_top5.png")
        plt.close()
    
    def guardar_resultados(self, output_dir='.'):
        """Guarda los resultados en CSV y Excel"""
        
        if self.resultados is None:
            print("⚠️  Primero debes calcular las estadísticas")
            return
        
        output_path = Path(output_dir)
        
        # Guardar en CSV
        csv_file = output_path / 'estadisticas_activos.csv'
        self.resultados.to_csv(csv_file, index=False)
        print(f"✅ Guardado: estadisticas_activos.csv")
        
        # Guardar en Excel con formato
        excel_file = output_path / 'estadisticas_activos.xlsx'
        with pd.ExcelWriter(excel_file, engine='openpyxl') as writer:
            # Hoja principal con todas las estadísticas
            self.resultados.to_excel(writer, sheet_name='Todas_Estadisticas', index=False)
            
            # Hoja con top activos
            top_20 = self.resultados.nlargest(20, 'Sharpe_Ratio')
            top_20.to_excel(writer, sheet_name='Top_20_Sharpe', index=False)
            
            # Hoja con resumen
            resumen = pd.DataFrame({
                'Métrica': [
                    'Número de Activos',
                    'Número de Periodos',
                    'Retorno Anual Promedio',
                    'Volatilidad Anual Promedio',
                    'Sharpe Ratio Promedio',
                    'Sharpe Ratio Máximo',
                    'Sharpe Ratio Mínimo'
                ],
                'Valor': [
                    self.n_activos,
                    self.n_periodos,
                    f"{self.resultados['Retorno_Anual'].mean():.2%}",
                    f"{self.resultados['Volatilidad_Anual'].mean():.2%}",
                    f"{self.resultados['Sharpe_Ratio'].mean():.3f}",
                    f"{self.resultados['Sharpe_Ratio'].max():.3f}",
                    f"{self.resultados['Sharpe_Ratio'].min():.3f}"
                ]
            })
            resumen.to_excel(writer, sheet_name='Resumen', index=False)
        
        print(f"✅ Guardado: estadisticas_activos.xlsx")


def main():
    """Función principal"""
    
    print("\n" + "="*80)
    print("🚀 ANÁLISIS DE RIESGO-RETORNO - PORTFOLIO CHALLENGE")
    print("="*80 + "\n")
    
    # Ruta al archivo de datos
    data_file = 'prod_long_sharpe_u50_20260116_v5_train_dataset.csv'
    
    # Crear analizador
    analizador = AnalizadorActivos(data_file)
    
    # Calcular estadísticas
    print("\n📊 Calculando estadísticas de riesgo-retorno...")
    resultados = analizador.calcular_estadisticas()
    
    # Mostrar resumen
    analizador.mostrar_resumen()
    
    # Crear visualizaciones
    print("\n📈 Generando visualizaciones...")
    analizador.crear_visualizaciones()
    
    # Guardar resultados
    print("\n💾 Guardando resultados...")
    analizador.guardar_resultados()
    
    print("\n" + "="*80)
    print("✅ ANÁLISIS COMPLETADO")
    print("="*80)
    print("\nArchivos generados:")
    print("  📄 estadisticas_activos.csv")
    print("  📊 estadisticas_activos.xlsx")
    print("  📈 riesgo_retorno_scatter.png")
    print("  📉 sharpe_ratio_histogram.png")
    print("  🏆 top_20_sharpe.png")
    print("  🔥 correlacion_top20.png")
    print("  📊 distribucion_retornos_top5.png")
    print("\n")


if __name__ == "__main__":
    main()
