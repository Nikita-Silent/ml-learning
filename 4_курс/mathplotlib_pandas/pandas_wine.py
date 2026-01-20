"""
Полный анализ данных о качестве белого вина
Интерактивное меню для выбора разделов анализа
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import shapiro
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from scipy.cluster.hierarchy import dendrogram, linkage
import warnings
warnings.filterwarnings('ignore')

# Настройка стиля
for style in ['seaborn-v0_8-darkgrid', 'seaborn-darkgrid', 'default']:
    try:
        plt.style.use(style)
        break
    except:
        continue
sns.set_palette("husl")

# Глобальные переменные
df_clean = None
numeric_cols = None

def print_section(title):
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)

def save_plot(filename, title=""):
    if title:
        plt.suptitle(title, fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    print(f" Сохранено: {filename}")
    plt.close()

# ============================================================================
# ФУНКЦИИ АНАЛИЗА
# ============================================================================

def load_data():
    """Загрузка и подготовка данных"""
    global df_clean, numeric_cols
    
    print_section("1. ПОДГОТОВКА ДАННЫХ")
    
    df = pd.read_csv('winequality-white.csv', sep=';')
    print(f"Размер: {df.shape}, Колонки: {len(df.columns)}")
    
    missing = df.isnull().sum().sum()
    duplicates = df.duplicated().sum()
    print(f"Пропуски: {missing}, Дубликаты: {duplicates}")
    
    if duplicates > 0:
        df = df.drop_duplicates()
    df_clean = df.copy()
    numeric_cols = df_clean.select_dtypes(include=[np.number]).columns
    print(f" Финальный размер: {df_clean.shape}")
    return df_clean is not None

def frequency_analysis():
    """Частотный анализ, ранжирование и диаграммы"""
    if df_clean is None:
        print("Ошибка: данные не загружены. Сначала выполните пункт 1.")
        return
    
    print_section("2. ЧАСТОТНЫЙ АНАЛИЗ, РАНЖИРОВАНИЕ И ДИАГРАММЫ")
    
    freq_quality = df_clean['quality'].value_counts().sort_index()
    print(f"\nЧастоты качества:\n{freq_quality}")
    print(f"\nОтносительные частоты:\n{df_clean['quality'].value_counts(normalize=True).sort_index()}")
    
    df_ranked = df_clean.sort_values('quality', ascending=False)
    print(f"\nТоп-5: {df_ranked[['quality', 'alcohol']].head().values.tolist()}")
    print(f"Худшие-5: {df_ranked[['quality', 'alcohol']].tail().values.tolist()}")
    
    # Все диаграммы
    fig, axes = plt.subplots(3, 3, figsize=(20, 16))
    
    # Линейная
    axes[0,0].plot(df_clean['alcohol'].sort_values().values, linewidth=1, alpha=0.7, label='Уровень алкоголя')
    axes[0,0].set_title('Линейная диаграмма: Распределение алкоголя\n(показывает отсортированные значения)', fontweight='bold')
    axes[0,0].set_xlabel('Номер наблюдения (отсортировано)'); axes[0,0].set_ylabel('Алкоголь (%)')
    axes[0,0].legend()
    axes[0,0].grid(True, alpha=0.3)
    
    # Столбиковая
    freq_quality.plot(kind='bar', ax=axes[0,1], color='steelblue')
    axes[0,1].set_title('Столбиковая диаграмма: Частота качества\n(высота столбца = количество вин данного качества)', fontweight='bold')
    axes[0,1].set_xlabel('Качество вина (балл)'); axes[0,1].set_ylabel('Количество наблюдений')
    axes[0,1].grid(True, alpha=0.3, axis='y')
    
    # Круговая
    freq_quality.plot(kind='pie', ax=axes[0,2], autopct='%1.1f%%', startangle=90, 
                      labels=[f'Качество {q}' for q in freq_quality.index])
    axes[0,2].set_title('Круговая: Распределение качества вина\n(показывает долю каждого уровня качества)', fontweight='bold')
    axes[0,2].set_ylabel('')
    
    # Радиальная
    ax4 = plt.subplot(3, 3, 4, projection='polar')
    categories = ['fixed acidity', 'volatile acidity', 'citric acid', 'residual sugar', 'chlorides', 'alcohol']
    values = [df_clean[c].mean() for c in categories]
    values_norm = [(v - min(values)) / (max(values) - min(values)) * 10 if max(values) != min(values) else 5 for v in values]
    angles = np.linspace(0, 2 * np.pi, len(categories), endpoint=False).tolist()
    values_norm += values_norm[:1]; angles += angles[:1]
    ax4.plot(angles, values_norm, 'o-', linewidth=2, label='Нормализованные средние значения')
    ax4.fill(angles, values_norm, alpha=0.25)
    ax4.set_xticks(angles[:-1]); ax4.set_xticklabels([c.replace(' ', '\n') for c in categories])
    ax4.set_title('Радиальная: Средние значения признаков\n(нормализованные для сравнения)', fontweight='bold', pad=20)
    ax4.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1))
    ax4.grid(True)
    
    # Heatmap
    corr_data = df_clean.corr()
    sns.heatmap(corr_data, annot=False, cmap='coolwarm', center=0, square=True, 
                ax=axes[1,1], cbar_kws={'shrink': 0.8, 'label': 'Коэффициент корреляции'})
    axes[1,1].set_title('Карта-схема: Матрица корреляций Пирсона\n(красный = положительная, синий = отрицательная)', fontweight='bold')
    axes[1,1].set_xlabel('Переменные'); axes[1,1].set_ylabel('Переменные')
    
    # Комбинированная
    ax6_twin = axes[1,2].twinx()
    freq_quality.plot(kind='bar', ax=axes[1,2], color='steelblue', alpha=0.7, label='Частота качества')
    mean_alcohol = df_clean.groupby('quality')['alcohol'].mean()
    mean_alcohol.plot(kind='line', ax=ax6_twin, color='red', marker='o', linewidth=2, markersize=8, label='Средний алкоголь')
    axes[1,2].set_xlabel('Качество вина (балл)'); axes[1,2].set_ylabel('Количество наблюдений', color='steelblue')
    ax6_twin.set_ylabel('Средний уровень алкоголя (%)', color='red')
    axes[1,2].set_title('Комбинированная: Частота качества и средний алкоголь\n(столбцы = частота, линия = средний алкоголь)', fontweight='bold')
    axes[1,2].legend(loc='upper left', fontsize=9)
    ax6_twin.legend(loc='upper right', fontsize=9)
    axes[1,2].grid(True, alpha=0.3, axis='y')
    
    # Гистограмма
    df_clean['alcohol'].hist(bins=30, ax=axes[2,0], color='skyblue', edgecolor='black', alpha=0.7, label='Распределение')
    mean_alc = df_clean['alcohol'].mean()
    axes[2,0].axvline(mean_alc, color='red', linestyle='--', linewidth=2, label=f'Среднее (μ={mean_alc:.2f}%)')
    axes[2,0].set_title('Гистограмма: Распределение алкоголя\n(показывает частоту различных уровней алкоголя)', fontweight='bold')
    axes[2,0].set_xlabel('Алкоголь (%)'); axes[2,0].set_ylabel('Количество наблюдений')
    axes[2,0].legend(); axes[2,0].grid(True, alpha=0.3, axis='y')
    
    # Box plot
    df_clean.boxplot(column=['alcohol', 'volatile acidity', 'citric acid'], ax=axes[2,1])
    axes[2,1].set_title('Box plot: Распределение признаков\n(показывает медиану, квартили и выбросы)', fontweight='bold')
    axes[2,1].set_xlabel('Признаки'); axes[2,1].set_ylabel('Значение')
    axes[2,1].tick_params(axis='x', rotation=45)
    axes[2,1].grid(True, alpha=0.3, axis='y')
    
    # Scatter
    axes[2,2].scatter(df_clean['alcohol'], df_clean['quality'], alpha=0.5, s=20, c='purple', label='Наблюдения')
    axes[2,2].set_title('Scatter: Зависимость качества от алкоголя\n(каждая точка = одно вино)', fontweight='bold')
    axes[2,2].set_xlabel('Алкоголь (%)'); axes[2,2].set_ylabel('Качество (балл)')
    axes[2,2].legend()
    axes[2,2].grid(True, alpha=0.3)
    
    save_plot('pd_wine_diagrams.png', 'Визуализация данных: различные типы диаграмм')

def statistical_characteristics():
    """Статистические характеристики"""
    if df_clean is None:
        print("Ошибка: данные не загружены. Сначала выполните пункт 1.")
        return
    
    print_section("3. СТАТИСТИЧЕСКИЕ ХАРАКТЕРИСТИКИ")
    
    stats_summary = pd.DataFrame({
        'Среднее': df_clean[numeric_cols].mean(),
        'СКО': df_clean[numeric_cols].std()
    })
    print(f"\n{stats_summary.round(4)}")
    
    # Визуализация распределений
    fig, axes = plt.subplots(3, 4, figsize=(20, 15))
    for idx, col in enumerate(numeric_cols[:12]):
        ax = axes.flatten()[idx]
        df_clean[col].hist(bins=30, ax=ax, color='steelblue', edgecolor='black', alpha=0.7)
        mean_val, std_val = df_clean[col].mean(), df_clean[col].std()
        ax.axvline(mean_val, color='red', linestyle='--', linewidth=2, label=f'μ={mean_val:.2f}')
        ax.axvline(mean_val + std_val, color='orange', linestyle='--', linewidth=1, alpha=0.7)
        ax.axvline(mean_val - std_val, color='orange', linestyle='--', linewidth=1, alpha=0.7)
        ax.set_title(f'{col}\n(μ={mean_val:.2f}, σ={std_val:.2f})', fontsize=10)
        ax.set_xlabel('Значение'); ax.set_ylabel('Частота')
        ax.legend(fontsize=8); ax.grid(True, alpha=0.3, axis='y')
    
    save_plot('pd_wine_distributions.png', 'Распределения всех переменных с отображением среднего и СКО')
    
    # Проверка нормальности
    print("\nПроверка нормальности (тест Шапиро-Уилка, n=1000):")
    for col in numeric_cols:
        sample = df_clean[col].sample(min(1000, len(df_clean)), random_state=42)
        stat, p = shapiro(sample)
        print(f"{col:25s}: p={p:.4f}, {'Нормальное' if p > 0.05 else 'Не нормальное'}")

def descriptive_statistics():
    """Описательная статистика"""
    if df_clean is None:
        print("Ошибка: данные не загружены. Сначала выполните пункт 1.")
        return
    
    print_section("4. ОПИСАТЕЛЬНАЯ СТАТИСТИКА")
    
    q1, q3 = df_clean[numeric_cols].quantile(0.25), df_clean[numeric_cols].quantile(0.75)
    descriptive_stats = pd.DataFrame({
        'Размах вариации': df_clean[numeric_cols].max() - df_clean[numeric_cols].min(),
        'Медиана': df_clean[numeric_cols].median(),
        'IQR': q3 - q1,
        'Среднее': df_clean[numeric_cols].mean(),
        'СКО': df_clean[numeric_cols].std()
    })
    descriptive_stats['Доверительный интервал (μ-3σ, μ+3σ)'] = [
        f"({m - 3*s:.4f}, {m + 3*s:.4f})" 
        for m, s in zip(descriptive_stats['Среднее'], descriptive_stats['СКО'])
    ]
    print(f"\n{descriptive_stats.round(4)}")
    
    # Визуализация
    fig, ax = plt.subplots(figsize=(14, 8))
    descriptive_stats[['Размах вариации', 'Медиана', 'IQR', 'СКО']].plot(kind='bar', ax=ax, width=0.8)
    ax.set_title('Описательная статистика', fontsize=14, fontweight='bold')
    ax.set_xlabel('Переменная'); ax.set_ylabel('Значение')
    ax.legend(loc='upper left'); ax.tick_params(axis='x', rotation=45)
    ax.grid(True, alpha=0.3, axis='y')
    save_plot('pd_wine_descriptive_stats.png')

def correlation_matrix():
    """Матрица корреляции Пирсона"""
    if df_clean is None:
        print("Ошибка: данные не загружены. Сначала выполните пункт 1.")
        return
    
    print_section("5. МАТРИЦА КОРРЕЛЯЦИИ ПИРСОНА")
    
    corr_matrix = df_clean[numeric_cols].corr(method='pearson')
    print(f"\n{corr_matrix.round(4)}")
    
    # Визуализация
    fig, ax = plt.subplots(figsize=(12, 10))
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    sns.heatmap(corr_matrix, mask=mask, annot=True, fmt='.2f', cmap='coolwarm', 
                center=0, square=True, linewidths=0.5, cbar_kws={"shrink": 0.8, "label": "Коэффициент корреляции"}, ax=ax)
    ax.set_title('Матрица корреляции Пирсона\n(красный = положительная корреляция, синий = отрицательная)', 
                 fontsize=14, fontweight='bold')
    ax.set_xlabel('Переменные'); ax.set_ylabel('Переменные')
    save_plot('pd_wine_correlation_matrix.png')
    
    # Наиболее коррелированные пары
    corr_pairs = []
    for i in range(len(corr_matrix.columns)):
        for j in range(i+1, len(corr_matrix.columns)):
            corr_pairs.append({
                'Var1': corr_matrix.columns[i],
                'Var2': corr_matrix.columns[j],
                'Корреляция': corr_matrix.iloc[i, j]
            })
    corr_df = pd.DataFrame(corr_pairs)
    corr_df['|Корр|'] = corr_df['Корреляция'].abs()
    print(f"\nТоп-5 коррелированных пар:\n{corr_df.nlargest(5, '|Корр|')[['Var1', 'Var2', 'Корреляция']].to_string(index=False)}")

def linear_regression():
    """Линейная модель регрессии"""
    if df_clean is None:
        print("Ошибка: данные не загружены. Сначала выполните пункт 1.")
        return
    
    print_section("6. ЛИНЕЙНАЯ МОДЕЛЬ РЕГРЕССИИ")
    
    X_lin, y_lin = df_clean[['alcohol']].values, df_clean['quality'].values
    lin_model = LinearRegression().fit(X_lin, y_lin)
    y_pred_lin = lin_model.predict(X_lin)
    r2_lin = r2_score(y_lin, y_pred_lin)
    
    print(f"\nquality = {lin_model.coef_[0]:.4f}*alcohol + {lin_model.intercept_:.4f}")
    print(f"R² = {r2_lin:.4f}")
    
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.scatter(X_lin, y_lin, alpha=0.5, s=20, label='Данные')
    ax.plot(X_lin, y_pred_lin, 'r-', linewidth=2, label=f'Линейная (R²={r2_lin:.4f})')
    ax.set_xlabel('Алкоголь (%)'); ax.set_ylabel('Качество')
    ax.set_title('Линейная модель: Качество = f(Алкоголь)', fontsize=14, fontweight='bold')
    ax.legend(); ax.grid(True, alpha=0.3)
    save_plot('pd_wine_linear_regression.png')

def polynomial_regression():
    """Квадратичная и кубическая модели регрессии"""
    if df_clean is None:
        print("Ошибка: данные не загружены. Сначала выполните пункт 1.")
        return
    
    print_section("7. КВАДРАТИЧНАЯ И КУБИЧЕСКАЯ МОДЕЛИ РЕГРЕССИИ")
    
    X_poly, y_poly = df_clean[['alcohol']].values.flatten(), df_clean['quality'].values
    
    # Квадратичная
    X_quad = np.column_stack([X_poly, X_poly**2])
    quad_model = LinearRegression().fit(X_quad, y_poly)
    y_pred_quad = quad_model.predict(X_quad)
    r2_quad = r2_score(y_poly, y_pred_quad)
    print(f"\nКвадратичная: quality = {quad_model.coef_[0]:.4f}*x + {quad_model.coef_[1]:.4f}*x² + {quad_model.intercept_:.4f}")
    print(f"R² = {r2_quad:.4f}")
    
    # Кубическая
    X_cubic = np.column_stack([X_poly, X_poly**2, X_poly**3])
    cubic_model = LinearRegression().fit(X_cubic, y_poly)
    y_pred_cubic = cubic_model.predict(X_cubic)
    r2_cubic = r2_score(y_poly, y_pred_cubic)
    print(f"\nКубическая: quality = {cubic_model.coef_[0]:.4f}*x + {cubic_model.coef_[1]:.4f}*x² + {cubic_model.coef_[2]:.4f}*x³ + {cubic_model.intercept_:.4f}")
    print(f"R² = {r2_cubic:.4f}")
    
    # Проверка остатков
    residuals_quad, residuals_cubic = y_poly - y_pred_quad, y_poly - y_pred_cubic
    stat_quad, p_quad = shapiro(residuals_quad[:1000])
    stat_cubic, p_cubic = shapiro(residuals_cubic[:1000])
    print(f"\nНормальность остатков (тест Шапиро-Уилка):")
    print(f"Квадратичная: p={p_quad:.4f}, {'Нормальные' if p_quad > 0.05 else 'Не нормальные'}")
    print(f"Кубическая: p={p_cubic:.4f}, {'Нормальные' if p_cubic > 0.05 else 'Не нормальные'}")
    
    # Визуализация
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    sorted_idx = np.argsort(X_poly)
    
    axes[0,0].scatter(X_poly, y_poly, alpha=0.5, s=20, label='Данные')
    axes[0,0].plot(X_poly[sorted_idx], y_pred_quad[sorted_idx], 'r-', linewidth=2, label=f'Квадратичная (R²={r2_quad:.4f})')
    axes[0,0].set_xlabel('Алкоголь (%)'); axes[0,0].set_ylabel('Качество')
    axes[0,0].set_title('Квадратичная модель', fontweight='bold')
    axes[0,0].legend(); axes[0,0].grid(True, alpha=0.3)
    
    axes[0,1].scatter(y_pred_quad, residuals_quad, alpha=0.5, s=20, label='Остатки')
    axes[0,1].axhline(y=0, color='r', linestyle='--', linewidth=2, label='Нулевая линия')
    axes[0,1].set_xlabel('Предсказанные значения качества'); axes[0,1].set_ylabel('Остатки (факт - предсказание)')
    axes[0,1].set_title(f'Остатки квадратичной модели\n(тест нормальности: p={p_quad:.4f})', fontweight='bold')
    axes[0,1].legend(fontsize=9)
    axes[0,1].grid(True, alpha=0.3)
    
    axes[1,0].scatter(X_poly, y_poly, alpha=0.5, s=20, label='Данные')
    axes[1,0].plot(X_poly[sorted_idx], y_pred_cubic[sorted_idx], 'g-', linewidth=2, label=f'Кубическая (R²={r2_cubic:.4f})')
    axes[1,0].set_xlabel('Алкоголь (%)'); axes[1,0].set_ylabel('Качество')
    axes[1,0].set_title('Кубическая модель', fontweight='bold')
    axes[1,0].legend(); axes[1,0].grid(True, alpha=0.3)
    
    axes[1,1].scatter(y_pred_cubic, residuals_cubic, alpha=0.5, s=20, label='Остатки')
    axes[1,1].axhline(y=0, color='r', linestyle='--', linewidth=2, label='Нулевая линия')
    axes[1,1].set_xlabel('Предсказанные значения качества'); axes[1,1].set_ylabel('Остатки (факт - предсказание)')
    axes[1,1].set_title(f'Остатки кубической модели\n(тест нормальности: p={p_cubic:.4f})', fontweight='bold')
    axes[1,1].legend(fontsize=9)
    axes[1,1].grid(True, alpha=0.3)
    
    save_plot('pd_wine_polynomial_regression.png', 'Полиномиальные модели и анализ остатков')
    
    # Гистограммы остатков
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].hist(residuals_quad, bins=30, color='steelblue', edgecolor='black', alpha=0.7)
    axes[0].set_title(f'Распределение остатков квадратичной модели\n(тест нормальности: p={p_quad:.4f})', fontweight='bold')
    axes[0].set_xlabel('Остатки (фактическое - предсказанное качество)'); axes[0].set_ylabel('Частота')
    axes[0].grid(True, alpha=0.3, axis='y')
    
    axes[1].hist(residuals_cubic, bins=30, color='green', edgecolor='black', alpha=0.7)
    axes[1].set_title(f'Распределение остатков кубической модели\n(тест нормальности: p={p_cubic:.4f})', fontweight='bold')
    axes[1].set_xlabel('Остатки (фактическое - предсказанное качество)'); axes[1].set_ylabel('Частота')
    axes[1].grid(True, alpha=0.3, axis='y')
    
    save_plot('pd_wine_residuals_histograms.png')

def clustering():
    """Кластеризация"""
    if df_clean is None:
        print("Ошибка: данные не загружены. Сначала выполните пункт 1.")
        return
    
    print_section("8. КЛАСТЕРИЗАЦИЯ")
    
    features = ['alcohol', 'volatile acidity', 'citric acid', 'residual sugar', 'sulphates', 'quality']
    X_cluster = df_clean[features].values
    scaler_cluster = StandardScaler()
    X_cluster_scaled = scaler_cluster.fit_transform(X_cluster)
    
    # Иерархическая
    linkage_matrix = linkage(X_cluster_scaled[:500], method='ward')
    fig, ax = plt.subplots(figsize=(14, 8))
    dendrogram(linkage_matrix, ax=ax, leaf_rotation=90, leaf_font_size=8)
    ax.set_title('Дендрограмма иерархической кластеризации (метод Ward)\n(показывает процесс объединения кластеров)', 
                 fontsize=14, fontweight='bold')
    ax.set_xlabel('Наблюдения (вина)'); ax.set_ylabel('Расстояние между кластерами')
    save_plot('pd_wine_dendrogram.png')
    
    labels_hier = AgglomerativeClustering(n_clusters=3, linkage='ward').fit_predict(X_cluster_scaled)
    labels_kmeans = KMeans(n_clusters=3, random_state=42, n_init=10).fit_predict(X_cluster_scaled)
    
    print(f"\nКластеры (иерархическая):\n{pd.Series(labels_hier).value_counts().sort_index()}")
    print(f"\nКластеры (K-means):\n{pd.Series(labels_kmeans).value_counts().sort_index()}")
    
    # Визуализация
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    scatter1 = axes[0].scatter(X_cluster[:, 0], X_cluster[:, 5], c=labels_hier, cmap='viridis', alpha=0.6, s=30)
    axes[0].set_xlabel('Алкоголь (%)'); axes[0].set_ylabel('Качество (балл)')
    axes[0].set_title('Иерархическая кластеризация (3 кластера)\n(цвета показывают принадлежность к кластеру)', fontweight='bold')
    axes[0].grid(True, alpha=0.3)
    plt.colorbar(scatter1, ax=axes[0], label='Номер кластера')
    
    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10).fit(X_cluster_scaled)
    scatter2 = axes[1].scatter(X_cluster[:, 0], X_cluster[:, 5], c=labels_kmeans, cmap='plasma', alpha=0.6, s=30, label='Наблюдения')
    centers = scaler_cluster.inverse_transform(kmeans.cluster_centers_)
    axes[1].scatter(centers[:, 0], centers[:, 5], c='red', marker='x', s=200, linewidths=3, label='Центроиды кластеров')
    axes[1].set_xlabel('Алкоголь (%)'); axes[1].set_ylabel('Качество (балл)')
    axes[1].set_title('K-means кластеризация (3 кластера)\n(красные крестики = центры кластеров)', fontweight='bold')
    axes[1].legend(loc='best'); axes[1].grid(True, alpha=0.3)
    plt.colorbar(scatter2, ax=axes[1], label='Номер кластера')
    
    save_plot('pd_wine_clustering.png', 'Сравнение методов кластеризации')
    
    # Характеристики кластеров
    df_clustered = df_clean.copy()
    df_clustered['cluster'] = labels_kmeans
    print(f"\nХарактеристики кластеров (K-means):\n{df_clustered.groupby('cluster')[features].mean().round(4)}")

# ============================================================================
# ИНТЕРАКТИВНОЕ МЕНЮ
# ============================================================================

def show_menu():
    """Отображение меню"""
    print("\n" + "=" * 80)
    print("АНАЛИЗ ДАННЫХ О КАЧЕСТВЕ БЕЛОГО ВИНА")
    print("=" * 80)
    print("\nВыберите раздел для анализа:")
    print("  1. Подготовка данных (загрузка и очистка)")
    print("  2. Частотный анализ, ранжирование и диаграммы")
    print("  3. Статистические характеристики (среднее, СКО, распределения)")
    print("  4. Описательная статистика (размах, медиана, IQR, доверительный интервал)")
    print("  5. Матрица корреляции Пирсона")
    print("  6. Линейная модель регрессии")
    print("  7. Квадратичная и кубическая модели регрессии")
    print("  8. Кластеризация (иерархическая и K-means)")
    print("  9. Выполнить все разделы")
    print("  0. Выход")
    print("=" * 80)

def main():
    """Главная функция с интерактивным меню"""
    while True:
        show_menu()
        choice = input("\nВведите номер раздела (0-9): ").strip()
        
        if choice == '0':
            print("\nВыход из программы.")
            break
        elif choice == '1':
            load_data()
        elif choice == '2':
            frequency_analysis()
        elif choice == '3':
            statistical_characteristics()
        elif choice == '4':
            descriptive_statistics()
        elif choice == '5':
            correlation_matrix()
        elif choice == '6':
            linear_regression()
        elif choice == '7':
            polynomial_regression()
        elif choice == '8':
            clustering()
        elif choice == '9':
            print("\nВыполнение всех разделов...")
            if load_data():
                frequency_analysis()
                statistical_characteristics()
                descriptive_statistics()
                correlation_matrix()
                linear_regression()
                polynomial_regression()
                clustering()
                print("\n" + "=" * 80)
                print("ВСЕ РАЗДЕЛЫ ВЫПОЛНЕНЫ!")
                print("=" * 80)
                print("\nСозданные файлы:")
                files = [
                    'pd_wine_diagrams.png', 'pd_wine_distributions.png',
                    'pd_wine_descriptive_stats.png', 'pd_wine_correlation_matrix.png',
                    'pd_wine_linear_regression.png', 'pd_wine_polynomial_regression.png',
                    'pd_wine_residuals_histograms.png', 'pd_wine_dendrogram.png',
                    'pd_wine_clustering.png'
                ]
                for f in files:
                    print(f"  - {f}")
        else:
            print("\n Error! Пожалуйста, введите число от 0 до 9.")
        
        if choice != '0':
            input("\nНажмите Enter для продолжения...")

if __name__ == "__main__":
    main()
