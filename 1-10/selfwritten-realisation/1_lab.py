"""
Анализ эффекта транспонирования входных данных в модели обработки эмбеддингов

Модель (1): o = g(x0, x1, ..., xm; θ) = gθ(x0, x1, ..., xm)
где:
- {x0, x1, ..., xm} - последовательность входных токенов
- x0 - специальный символ, прикрепленный к началу последовательности
- g(*; θ) или gθ(*) - базовая модель с параметрами θ
- o - выход нейронной сети

Формула (2): o' = g_θ(X^T; θ)
где:
- X^T - транспонированная матрица входных данных X
- g_θ(X^T; θ) - функция модели (1), примененная к транспонированному входу
- o' - новый выход модели после применения транспонирования
"""

import numpy as np
import time
import os
import sys
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
import pandas as pd
import re
from collections import Counter

# Настройка matplotlib для поддержки русского языка
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.unicode_minus'] = False

# Чтение текста
script_dir = os.path.dirname(os.path.abspath(__file__))
text_path = os.path.join(script_dir, '..', 'text.txt')
if not os.path.exists(text_path):
    print(f"ОШИБКА: Файл {text_path} не найден")
    print("Убедитесь, что файл text.txt находится в директории 1-10/")
    sys.exit(1)

try:
    with open(text_path, 'r', encoding='utf-8') as f:
        text = f.read()
except Exception as e:
    print(f"ОШИБКА: Не удалось прочитать файл {text_path}: {e}")
    sys.exit(1)

# Извлечение уникальных слов (минимум 50)
def extract_words(text):
    # Удаляем знаки препинания и приводим к нижнему регистру
    words = re.findall(r'\b[а-яё]+\b', text.lower())
    return words

words = extract_words(text)
unique_words = list(set(words))

print(f"Всего слов в тексте: {len(words)}")
print(f"Уникальных слов: {len(unique_words)}")

# Если уникальных слов меньше 50, используем все доступные
# и дополняем наиболее частыми словами
if len(unique_words) < 50:
    word_counts = Counter(words)
    # Добавляем наиболее частые слова
    top_words = [w for w, _ in word_counts.most_common(50)]
    unique_words = list(set(top_words + unique_words))

# Берем ровно 50 уникальных слов
unique_words = unique_words[:50]
print(f"Используем {len(unique_words)} уникальных слов")
print(f"Слова: {', '.join(unique_words[:10])}...")

# Создание эмбеддингов (векторных представлений слов)
embedding_dim = 128  # Размерность эмбеддинга

def create_embeddings(words_list, dim=embedding_dim):
    """
    Создает эмбеддинги для списка слов
    Используем детерминированный подход на основе хеша слова
    """
    embeddings = {}
    np.random.seed(42)  # Для воспроизводимости
    
    for word in words_list:
        # Создаем эмбеддинг на основе хеша слова
        hash_val = hash(word)
        np.random.seed(abs(hash_val) % 10000)
        embedding = np.random.randn(dim)
        # Нормализуем
        embedding = embedding / np.linalg.norm(embedding)
        embeddings[word] = embedding
    
    return embeddings

embeddings_dict = create_embeddings(unique_words, embedding_dim)

# Создание последовательности токенов согласно модели (1): {x0, x1, ..., xm}
# x0 - специальный символ, прикрепленный к началу последовательности
# x1, ..., xm - эмбеддинги слов из текста

# Создание эмбеддинга для специального символа x0
np.random.seed(41)  # Отдельный seed для x0
x0_embedding = np.random.randn(embedding_dim)
x0_embedding = x0_embedding / np.linalg.norm(x0_embedding)

# Создание последовательности токенов: [x0, x1, ..., xm]
# где x1, ..., xm - это эмбеддинги уникальных слов
token_sequence = [x0_embedding] + [embeddings_dict[word] for word in unique_words]
token_sequence = np.array(token_sequence)  # Форма: (51, 128) - 1 специальный символ + 50 слов

print(f"\nПоследовательность токенов: {token_sequence.shape}")
print(f"  x0 (специальный символ): {x0_embedding.shape}")
print(f"  x1, ..., xm (слова): {len(unique_words)} токенов")

# Создание матрицы X (входные данные) - без x0 для основной модели
# X имеет размерность: (количество слов, размерность эмбеддинга)
# Для нашей задачи: (50, 128)
X = np.array([embeddings_dict[word] for word in unique_words])
print(f"\nФорма матрицы X (x1, ..., xm): {X.shape}")

# Создание целевой переменной y
np.random.seed(42)
y = np.random.randn(len(unique_words))

# Функция базовой модели g согласно формуле (1): o = g(x0, x1, ..., xm; θ) = gθ(x0, x1, ..., xm)
def g_theta(tokens, theta):
    """
    Базовая модель согласно формуле (1): o = g(x0, x1, ..., xm; θ) = gθ(x0, x1, ..., xm)
    
    Параметры:
    - tokens: последовательность токенов {x0, x1, ..., xm} или матрица эмбеддингов
    - theta: параметры модели θ
    
    Возвращает:
    - o: выход нейронной сети
    """
    # Если tokens - это последовательность с x0, используем все токены
    # Если tokens - это матрица без x0, добавляем x0 или используем как есть
    if tokens.shape[1] == theta.shape[0] - 1:
        # Если intercept не включен в tokens
        return tokens @ theta[:-1] + theta[-1]
    else:
        # Если intercept уже включен в tokens
        return tokens @ theta

# Альтернативная версия для работы с матрицами (совместимость с предыдущим кодом)
def g_theta_matrix(X_input, theta):
    """
    Базовая модель для матричного входа (совместимость)
    g_θ(X; θ) = X @ theta[:-1] + theta[-1]
    где theta[-1] - это intercept
    """
    if X_input.shape[1] == theta.shape[0] - 1:
        # Если intercept не включен в X_input
        return X_input @ theta[:-1] + theta[-1]
    else:
        # Если intercept уже включен в X_input
        return X_input @ theta

# Обучение модели линейной регрессии для X
model = LinearRegression()
model.fit(X, y)
theta_X = np.concatenate([model.coef_, [model.intercept_]])

print(f"Форма theta для X: {theta_X.shape}")

# Транспонированная матрица X^T
X_T = X.T
print(f"Форма матрицы X^T: {X_T.shape}")

# Для X^T нужно создать отдельную модель
# X^T имеет форму (128, 50), где строки - это признаки (эмбеддинги), столбцы - образцы (слова)
# Интерпретация формулы o' = g_θ(X^T; θ):
# Применяем модель к X^T, где X^T рассматривается как (128, 50) - 128 образцов, 50 признаков

# Создаем целевую переменную для X^T
# Для X^T с формой (128, 50) нужно 128 целевых значений (по одному на каждую строку)
np.random.seed(43)
y_T = np.random.randn(X_T.shape[0])  # 128 значений для 128 строк X^T

# Обучение модели для X^T
# X^T имеет форму (128, 50): 128 образцов, 50 признаков
model_T = LinearRegression()
model_T.fit(X_T, y_T)  # X_T форма (128, 50), y_T форма (128,)
theta_XT = np.concatenate([model_T.coef_, [model_T.intercept_]])

print(f"Форма theta для X^T: {theta_XT.shape}")

# Демонстрация применения модели (1) с полной последовательностью токенов {x0, x1, ..., xm}
# Создаем модель для последовательности с x0
token_sequence_without_x0 = token_sequence[1:]  # Берем x1, ..., xm (без x0)
y_with_x0 = np.random.randn(len(token_sequence_without_x0))
model_with_x0 = LinearRegression()
model_with_x0.fit(token_sequence_without_x0, y_with_x0)
theta_with_x0 = np.concatenate([model_with_x0.coef_, [model_with_x0.intercept_]])

# Применение модели (1): o = g(x0, x1, ..., xm; θ)
# В данном случае используем x1, ..., xm (x0 можно включить отдельно при необходимости)
token_seq_with_intercept = np.column_stack([token_sequence_without_x0, np.ones(token_sequence_without_x0.shape[0])])
o_model1 = g_theta_matrix(token_seq_with_intercept, theta_with_x0)
print(f"\nПрименение модели (1) к последовательности токенов:")
print(f"  Форма последовательности (x1, ..., xm): {token_sequence_without_x0.shape}")
print(f"  Форма выхода o: {o_model1.shape}")
print(f"  Первые 5 значений o: {o_model1[:5]}")

# Применение формулы (1): o = g(x0, x1, ..., xm; θ) = gθ(x0, x1, ..., xm)
# Для исходной матрицы X (представляющей x1, ..., xm)
X_with_intercept = np.column_stack([X, np.ones(X.shape[0])])
o_original = g_theta_matrix(X_with_intercept, theta_X)

# Применение формулы (2): o' = g_θ(X^T; θ)
# Для транспонированной матрицы X^T
# X^T имеет форму (128, 50), добавляем intercept
X_T_with_intercept = np.column_stack([X_T, np.ones(X_T.shape[0])])
o_transposed = g_theta_matrix(X_T_with_intercept, theta_XT)

print(f"\nРезультат для X (первые 5 значений): {o_original[:5]}")
print(f"Результат для X^T (первые 5 значений): {o_transposed[:5]}")

# Анализ скорости вычислений
num_iterations = 10000  # Количество итераций для усреднения

def measure_time_original(X_data, theta, iterations=num_iterations):
    """Измерение времени для исходной матрицы X согласно модели (1)"""
    times = []
    X_with_intercept = np.column_stack([X_data, np.ones(X_data.shape[0])])
    for _ in range(iterations):
        start = time.perf_counter()
        result = g_theta_matrix(X_with_intercept, theta)  # o = g_θ(X; θ)
        end = time.perf_counter()
        times.append((end - start) * 1000)  # в миллисекундах
    return np.mean(times), np.std(times), np.min(times), np.max(times), result

def measure_time_transposed(X_T_data, theta_T, iterations=num_iterations):
    """Измерение времени для транспонированной матрицы X^T согласно формуле (2)"""
    times = []
    X_T_with_intercept = np.column_stack([X_T_data, np.ones(X_T_data.shape[0])])
    for _ in range(iterations):
        start = time.perf_counter()
        result = g_theta_matrix(X_T_with_intercept, theta_T)  # o' = g_θ(X^T; θ)
        end = time.perf_counter()
        times.append((end - start) * 1000)
    return np.mean(times), np.std(times), np.min(times), np.max(times), result

# Измерение времени для X
time_X_mean, time_X_std, time_X_min, time_X_max, result_X = measure_time_original(X, theta_X)
print(f"\nВремя выполнения для X:")
print(f"  Среднее: {time_X_mean:.8f} мс")
print(f"  Стандартное отклонение: {time_X_std:.8f} мс")
print(f"  Минимум: {time_X_min:.8f} мс")
print(f"  Максимум: {time_X_max:.8f} мс")

# Измерение времени для X^T
time_XT_mean, time_XT_std, time_XT_min, time_XT_max, result_XT = measure_time_transposed(X_T, theta_XT)
print(f"\nВремя выполнения для X^T:")
print(f"  Среднее: {time_XT_mean:.8f} мс")
print(f"  Стандартное отклонение: {time_XT_std:.8f} мс")
print(f"  Минимум: {time_XT_min:.8f} мс")
print(f"  Максимум: {time_XT_max:.8f} мс")

# Создание таблицы результатов
time_diff = abs(time_XT_mean - time_X_mean)
time_diff_percent = (time_diff / time_X_mean * 100) if time_X_mean > 0 else 0

results_table = pd.DataFrame({
    'Метрика': [
        'Среднее время выполнения (мс)',
        'Стандартное отклонение (мс)',
        'Минимальное время (мс)',
        'Максимальное время (мс)',
        'Разница во времени (мс)',
        'Относительная разница (%)',
        'Форма входной матрицы',
        'Размерность эмбеддингов',
        'Количество слов',
        'Количество итераций измерения'
    ],
    'Матрица X': [
        f'{time_X_mean:.8f}',
        f'{time_X_std:.8f}',
        f'{time_X_min:.8f}',
        f'{time_X_max:.8f}',
        '-',
        '-',
        f'{X.shape}',
        f'{embedding_dim}',
        f'{len(unique_words)}',
        f'{num_iterations}'
    ],
    'Матрица X^T': [
        f'{time_XT_mean:.8f}',
        f'{time_XT_std:.8f}',
        f'{time_XT_min:.8f}',
        f'{time_XT_max:.8f}',
        f'{time_diff:.8f}',
        f'{time_diff_percent:.4f}%',
        f'{X_T.shape}',
        f'{embedding_dim}',
        f'{len(unique_words)}',
        f'{num_iterations}'
    ]
})

print("\n" + "="*100)
print("ТАБЛИЦА РЕЗУЛЬТАТОВ")
print("="*100)
print(results_table.to_string(index=False))

# Сохранение таблицы в файл
results_table.to_csv('results_table.csv', index=False, encoding='utf-8-sig')
print("\nТаблица сохранена в results_table.csv")

# Создание графиков
fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# График 1: Сравнение времени выполнения
bars = axes[0, 0].bar(['X', 'X^T'], [time_X_mean, time_XT_mean], 
               yerr=[time_X_std, time_XT_std], capsize=10, 
               color=['#2E86AB', '#A23B72'], alpha=0.8, edgecolor='black', linewidth=1.5)
axes[0, 0].set_ylabel('Время выполнения (мс)', fontsize=12, fontweight='bold')
axes[0, 0].set_title('Сравнение времени выполнения для X и X^T', fontsize=14, fontweight='bold')
axes[0, 0].grid(True, alpha=0.3, linestyle='--')
axes[0, 0].set_yscale('log')  # Логарифмическая шкала для лучшей видимости
# Добавляем значения на столбцы
for i, (bar, mean, std) in enumerate(zip(bars, [time_X_mean, time_XT_mean], [time_X_std, time_XT_std])):
    height = bar.get_height()
    axes[0, 0].text(bar.get_x() + bar.get_width()/2., height,
                   f'{mean:.6f}\n±{std:.6f}',
                   ha='center', va='bottom', fontsize=9, fontweight='bold')

# График 2: Выходные значения (разные размерности, показываем отдельно)
axes[0, 1].plot(range(len(o_original)), o_original, 'b-o', label='o (X), форма: (50,)', 
                markersize=5, alpha=0.7, linewidth=2, markerfacecolor='lightblue')
axes[0, 1].plot(range(len(o_transposed)), o_transposed, 'r-s', label="o' (X^T), форма: (128,)", 
                markersize=5, alpha=0.7, linewidth=2, markerfacecolor='lightcoral')
axes[0, 1].set_xlabel('Индекс', fontsize=12, fontweight='bold')
axes[0, 1].set_ylabel('Значение выхода модели', fontsize=12, fontweight='bold')
axes[0, 1].set_title('Выходные значения модели (разные размерности)', fontsize=14, fontweight='bold')
axes[0, 1].legend(fontsize=10, loc='best')
axes[0, 1].grid(True, alpha=0.3, linestyle='--')

# График 3: Статистические характеристики выходов
stats_data = {
    'Метрика': ['Среднее', 'Стандартное отклонение', 'Минимум', 'Максимум'],
    'o (X)': [
        f'{np.mean(o_original):.6f}',
        f'{np.std(o_original):.6f}',
        f'{np.min(o_original):.6f}',
        f'{np.max(o_original):.6f}'
    ],
    "o' (X^T)": [
        f'{np.mean(o_transposed):.6f}',
        f'{np.std(o_transposed):.6f}',
        f'{np.min(o_transposed):.6f}',
        f'{np.max(o_transposed):.6f}'
    ]
}
# Показываем статистику в виде текста на графике
stats_text = "Статистика выходов:\n"
stats_text += f"o (X): μ={np.mean(o_original):.4f}, σ={np.std(o_original):.4f}\n"
stats_text += f"o' (X^T): μ={np.mean(o_transposed):.4f}, σ={np.std(o_transposed):.4f}\n"
stats_text += f"\nФорма o: {o_original.shape}\n"
stats_text += f"Форма o': {o_transposed.shape}"
axes[1, 0].text(0.1, 0.5, stats_text, transform=axes[1, 0].transAxes,
                fontsize=11, verticalalignment='center', 
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
axes[1, 0].set_title('Статистические характеристики выходов', fontsize=14, fontweight='bold')
axes[1, 0].axis('off')

# График 4: Зависимость времени от размера данных
sizes = [10, 20, 30, 40, 50]
times_X_sizes = []
times_XT_sizes = []
times_X_std_sizes = []
times_XT_std_sizes = []

for size in sizes:
    X_subset = X[:size, :]
    X_T_subset = X_T[:, :size]
    
    # Обучение моделей для подмножеств
    y_subset = y[:size]
    model_subset = LinearRegression()
    model_subset.fit(X_subset, y_subset)
    theta_subset = np.concatenate([model_subset.coef_, [model_subset.intercept_]])
    
    y_T_subset = np.random.randn(X_T_subset.shape[0])
    model_T_subset = LinearRegression()
    model_T_subset.fit(X_T_subset, y_T_subset)  # X_T_subset уже в правильной форме (n_samples, n_features)
    theta_T_subset = np.concatenate([model_T_subset.coef_, [model_T_subset.intercept_]])
    
    # Измерение времени
    t_X, std_X, _, _, _ = measure_time_original(X_subset, theta_subset, iterations=1000)
    t_XT, std_XT, _, _, _ = measure_time_transposed(X_T_subset, theta_T_subset, iterations=1000)
    
    times_X_sizes.append(t_X)
    times_XT_sizes.append(t_XT)
    times_X_std_sizes.append(std_X)
    times_XT_std_sizes.append(std_XT)

axes[1, 1].errorbar(sizes, times_X_sizes, yerr=times_X_std_sizes, 
                    fmt='b-o', label='X', linewidth=2, markersize=8, capsize=5, capthick=2)
axes[1, 1].errorbar(sizes, times_XT_sizes, yerr=times_XT_std_sizes, 
                    fmt='r-s', label='X^T', linewidth=2, markersize=8, capsize=5, capthick=2)
axes[1, 1].set_xlabel('Количество слов', fontsize=12, fontweight='bold')
axes[1, 1].set_ylabel('Время выполнения (мс)', fontsize=12, fontweight='bold')
axes[1, 1].set_title('Зависимость времени от размера данных', fontsize=14, fontweight='bold')
axes[1, 1].legend(fontsize=11, loc='best')
axes[1, 1].grid(True, alpha=0.3, linestyle='--')
axes[1, 1].set_yscale('log')

plt.tight_layout()
plt.savefig('embedding_analysis.png', dpi=300, bbox_inches='tight')
print("\nГрафики сохранены в embedding_analysis.png")

# Дополнительный анализ
print("\n" + "="*100)
print("ДОПОЛНИТЕЛЬНЫЙ АНАЛИЗ")
print("="*100)
print(f"Статистика выхода o (X):")
print(f"  Среднее: {np.mean(o_original):.8f}")
print(f"  Стандартное отклонение: {np.std(o_original):.8f}")
print(f"  Минимум: {np.min(o_original):.8f}")
print(f"  Максимум: {np.max(o_original):.8f}")
print(f"  Форма: {o_original.shape}")
print(f"\nСтатистика выхода o' (X^T):")
print(f"  Среднее: {np.mean(o_transposed):.8f}")
print(f"  Стандартное отклонение: {np.std(o_transposed):.8f}")
print(f"  Минимум: {np.min(o_transposed):.8f}")
print(f"  Максимум: {np.max(o_transposed):.8f}")
print(f"  Форма: {o_transposed.shape}")
print(f"\nПримечание: o и o' имеют разные размерности, поэтому прямое сравнение невозможно.")

# Анализ скорости
speedup = time_X_mean / time_XT_mean if time_XT_mean > 0 else 0
print(f"\nАнализ скорости:")
print(f"  Время X: {time_X_mean:.8f} мс")
print(f"  Время X^T: {time_XT_mean:.8f} мс")
print(f"  Отношение (X/X^T): {speedup:.6f}x")
if speedup > 1:
    print(f"  X^T быстрее X в {speedup:.4f} раз (X занимает {(speedup-1)*100:.2f}% больше времени)")
elif speedup < 1:
    print(f"  X быстрее X^T в {1/speedup:.4f} раз (X^T занимает {(1/speedup-1)*100:.2f}% больше времени)")
else:
    print(f"  Время выполнения одинаково")

print("\n" + "="*100)
print("АНАЛИЗ ЗАВЕРШЕН")
print("="*100)

# Не показываем график автоматически (сохранен в файл)
# plt.show()
