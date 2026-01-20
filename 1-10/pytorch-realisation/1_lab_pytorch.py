"""
Анализ эффекта транспонирования входных данных в модели обработки эмбеддингов
Реализация на PyTorch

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

import torch
import torch.nn as nn
import torch.optim as optim
import time
import os
import sys
import matplotlib.pyplot as plt
import pandas as pd
import re
from collections import Counter
import numpy as np

# Настройка для воспроизводимости
torch.manual_seed(42)
np.random.seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed(42)
    device = torch.device('cuda')
else:
    device = torch.device('cpu')

# Настройка matplotlib для поддержки русского языка
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.unicode_minus'] = False

print("="*100)
print("ЛАБОРАТОРНАЯ РАБОТА 1: АНАЛИЗ ЭФФЕКТА ТРАНСПОНИРОВАНИЯ (PYTORCH)")
print(f"Устройство: {device}")
print("="*100)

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
def extract_words(text: str) -> list:
    """Извлечение слов из текста"""
    words = re.findall(r'\b[а-яё]+\b', text.lower())
    return words

words = extract_words(text)
unique_words = list(set(words))

print(f"\nВсего слов в тексте: {len(words)}")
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

def create_embeddings(words_list: list, dim: int = embedding_dim) -> dict:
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

# Преобразование в PyTorch тензоры
X_tensor = torch.FloatTensor(X).to(device)
y_tensor = torch.FloatTensor(y).to(device)

# ============================================================================
# ФУНКЦИИ ДЛЯ СОХРАНЕНИЯ И ЗАГРУЗКИ МОДЕЛЕЙ
# ============================================================================

def save_models_lab1(model_X: nn.Module, model_XT: nn.Module, model_with_x0: nn.Module,
                     theta_X: np.ndarray, theta_XT: np.ndarray, theta_with_x0: np.ndarray,
                     X: np.ndarray, X_T: np.ndarray, token_sequence: np.ndarray,
                     models_dir: str = None) -> None:
    """Сохранение всех обученных моделей и данных для lab 1"""
    if models_dir is None:
        models_dir = os.path.join(script_dir, 'models', 'lab1')
    os.makedirs(models_dir, exist_ok=True)
    
    torch.save(model_X.state_dict(), os.path.join(models_dir, 'model_X.pth'))
    torch.save(model_XT.state_dict(), os.path.join(models_dir, 'model_XT.pth'))
    torch.save(model_with_x0.state_dict(), os.path.join(models_dir, 'model_with_x0.pth'))
    
    data_dict = {
        'theta_X': theta_X,
        'theta_XT': theta_XT,
        'theta_with_x0': theta_with_x0,
        'X': X,
        'X_T': X_T,
        'token_sequence': token_sequence,
        'input_dim_X': X.shape[1],
        'input_dim_XT': X_T.shape[1],
        'input_dim_with_x0': token_sequence.shape[1] if len(token_sequence.shape) > 1 else token_sequence.shape[0]
    }
    torch.save(data_dict, os.path.join(models_dir, 'auxiliary_data.pth'))
    print(f"   Модели сохранены в {models_dir}")

def load_models_lab1(models_dir: str = None) -> tuple:
    """Загрузка всех обученных моделей и данных для lab 1"""
    if models_dir is None:
        models_dir = os.path.join(script_dir, 'models', 'lab1')
    
    data_path = os.path.join(models_dir, 'auxiliary_data.pth')
    if not os.path.exists(data_path):
        return None, None, None, None, None, None, None, None, None
    
    data_dict = torch.load(data_path, map_location=device, weights_only=False)
    
    model_X = LinearRegressionModel(data_dict['input_dim_X']).to(device)
    model_X.load_state_dict(torch.load(os.path.join(models_dir, 'model_X.pth'), map_location=device, weights_only=False))
    model_X.eval()
    
    model_XT = LinearRegressionModel(data_dict['input_dim_XT']).to(device)
    model_XT.load_state_dict(torch.load(os.path.join(models_dir, 'model_XT.pth'), map_location=device, weights_only=False))
    model_XT.eval()
    
    model_with_x0 = LinearRegressionModel(data_dict['input_dim_with_x0']).to(device)
    model_with_x0.load_state_dict(torch.load(os.path.join(models_dir, 'model_with_x0.pth'), map_location=device, weights_only=False))
    model_with_x0.eval()
    
    print(f"   Модели загружены из {models_dir}")
    return (model_X, model_XT, model_with_x0,
            data_dict['theta_X'], data_dict['theta_XT'], data_dict['theta_with_x0'],
            data_dict['X'], data_dict['X_T'], data_dict['token_sequence'])

def models_exist_lab1(models_dir: str = None) -> bool:
    """Проверка существования сохраненных моделей для lab 1"""
    if models_dir is None:
        models_dir = os.path.join(script_dir, 'models', 'lab1')
    
    required_files = ['model_X.pth', 'model_XT.pth', 'model_with_x0.pth', 'auxiliary_data.pth']
    return all(os.path.exists(os.path.join(models_dir, f)) for f in required_files)

# Определение модели линейной регрессии на PyTorch
class LinearRegressionModel(nn.Module):
    """
    Модель линейной регрессии на PyTorch
    y = X @ weights + bias
    """
    def __init__(self, input_dim: int):
        super(LinearRegressionModel, self).__init__()
        self.linear = nn.Linear(input_dim, 1, bias=True)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Прямой проход модели
        x: входные данные (batch_size, input_dim)
        Возвращает: выход (batch_size, 1)
        """
        return self.linear(x).squeeze(-1)

# Функция обучения модели
def train_model(X_data: torch.Tensor, y_data: torch.Tensor, 
                learning_rate: float = 0.01, 
                max_epochs: int = 1000,
                random_seed: int = 42) -> tuple:
    """
    Обучение модели линейной регрессии с использованием градиентного спуска
    
    Параметры:
    - X_data: входные данные (n_samples, n_features)
    - y_data: целевые значения (n_samples,)
    - learning_rate: скорость обучения
    - max_epochs: максимальное количество эпох
    - random_seed: seed для воспроизводимости
    
    Возвращает:
    - model: обученная модель
    - theta: параметры модели (weights, bias)
    """
    torch.manual_seed(random_seed)
    
    input_dim = X_data.shape[1]
    model = LinearRegressionModel(input_dim).to(device)
    
    # Функция потерь и оптимизатор
    criterion = nn.MSELoss()
    optimizer = optim.SGD(model.parameters(), lr=learning_rate)
    
    # Обучение
    model.train()
    for epoch in range(max_epochs):
        # Прямой проход
        y_pred = model(X_data)
        loss = criterion(y_pred, y_data)
        
        # Обратный проход
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        # Проверка сходимости (каждые 100 эпох)
        if epoch % 100 == 0 and epoch > 0:
            with torch.no_grad():
                current_loss = criterion(model(X_data), y_data).item()
                if epoch == 100 or current_loss < 1e-6:
                    break
    
    # Извлечение параметров
    model.eval()
    with torch.no_grad():
        weights = model.linear.weight.data.squeeze().cpu().numpy()
        bias = model.linear.bias.data.item()
        theta = np.concatenate([weights, [bias]])
    
    return model, theta

# Проверка наличия сохраненных моделей
models_dir = os.path.join(script_dir, 'models', 'lab1')
if models_exist_lab1(models_dir):
    print("\nНайдены сохраненные модели. Загрузка...")
    model_X, model_XT, model_with_x0, theta_X, theta_XT, theta_with_x0, X, X_T, token_sequence = load_models_lab1(models_dir)
    if model_X is not None:
        print("Модели успешно загружены. Пропускаем обучение.")
        skip_training = True
        # Восстанавливаем тензоры
        X_tensor = torch.FloatTensor(X).to(device)
        X_T_tensor = torch.FloatTensor(X_T).to(device)
        token_sequence_without_x0 = token_sequence[1:] if len(token_sequence.shape) > 1 else token_sequence[1:]
        token_seq_tensor = torch.FloatTensor(token_sequence_without_x0).to(device)
    else:
        skip_training = False
else:
    print("\nСохраненные модели не найдены. Начинаем обучение...")
    skip_training = False

if not skip_training:
    # Обучение модели для X
    print("\nОбучение модели для X...")
    model_X, theta_X = train_model(X_tensor, y_tensor, learning_rate=0.01, 
                                    max_epochs=1000, random_seed=42)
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
    
    # Преобразование в PyTorch тензоры
    X_T_tensor = torch.FloatTensor(X_T).to(device)
    y_T_tensor = torch.FloatTensor(y_T).to(device)
    
    # Обучение модели для X^T
    print("Обучение модели для X^T...")
    model_XT, theta_XT = train_model(X_T_tensor, y_T_tensor, learning_rate=0.01,
                                       max_epochs=1000, random_seed=43)
    print(f"Форма theta для X^T: {theta_XT.shape}")
    
    # Демонстрация применения модели (1) с полной последовательностью токенов {x0, x1, ..., xm}
    # Создаем модель для последовательности с x0
    token_sequence_without_x0 = token_sequence[1:]  # Берем x1, ..., xm (без x0)
    y_with_x0 = np.random.randn(len(token_sequence_without_x0))
    
    token_seq_tensor = torch.FloatTensor(token_sequence_without_x0).to(device)
    y_with_x0_tensor = torch.FloatTensor(y_with_x0).to(device)
    
    print("Обучение модели для последовательности с x0...")
    model_with_x0, theta_with_x0 = train_model(token_seq_tensor, y_with_x0_tensor,
                                                learning_rate=0.01, max_epochs=1000,
                                                random_seed=44)
    
    # Сохранение моделей
    print("Сохранение обученных моделей...")
    save_models_lab1(model_X, model_XT, model_with_x0,
                     theta_X, theta_XT, theta_with_x0,
                     X, X_T, token_sequence,
                     models_dir)
else:
    print("Используем загруженные модели")

# Функция базовой модели g согласно формуле (1): o = g(x0, x1, ..., xm; θ) = gθ(x0, x1, ..., xm)
def g_theta_matrix_pytorch(X_input: torch.Tensor, model: nn.Module) -> torch.Tensor:
    """
    Базовая модель для матричного входа (PyTorch версия)
    g_θ(X; θ) = model(X)
    
    Параметры:
    - X_input: входные данные (n_samples, n_features)
    - model: обученная модель PyTorch
    
    Возвращает:
    - o: выход модели (n_samples,)
    """
    model.eval()
    with torch.no_grad():
        return model(X_input)

# Применение модели (1): o = g(x0, x1, ..., xm; θ)
# Для исходной матрицы X (представляющей x1, ..., xm)
X_tensor_with_intercept = X_tensor  # PyTorch Linear уже включает bias
o_original_tensor = g_theta_matrix_pytorch(X_tensor, model_X)
o_original = o_original_tensor.cpu().numpy()

# Применение формулы (2): o' = g_θ(X^T; θ)
# Для транспонированной матрицы X^T
o_transposed_tensor = g_theta_matrix_pytorch(X_T_tensor, model_XT)
o_transposed = o_transposed_tensor.cpu().numpy()

print(f"\nРезультат для X (первые 5 значений): {o_original[:5]}")
print(f"Результат для X^T (первые 5 значений): {o_transposed[:5]}")

# Анализ скорости вычислений
num_iterations = 10000  # Количество итераций для усреднения

def measure_time_original_pytorch(X_data: torch.Tensor, model: nn.Module, 
                                  iterations: int = num_iterations) -> tuple:
    """Измерение времени для исходной матрицы X согласно модели (1) (PyTorch)"""
    model.eval()
    times = []
    result = None
    
    # Разогрев
    with torch.no_grad():
        _ = model(X_data)
    
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    
    for _ in range(iterations):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        start = time.perf_counter()
        
        with torch.no_grad():
            result = model(X_data)
        
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        end = time.perf_counter()
        times.append((end - start) * 1000)  # в миллисекундах
    
    result_np = result.cpu().numpy()
    return np.mean(times), np.std(times), np.min(times), np.max(times), result_np

def measure_time_transposed_pytorch(X_T_data: torch.Tensor, model: nn.Module,
                                     iterations: int = num_iterations) -> tuple:
    """Измерение времени для транспонированной матрицы X^T согласно формуле (2) (PyTorch)"""
    model.eval()
    times = []
    result = None
    
    # Разогрев
    with torch.no_grad():
        _ = model(X_T_data)
    
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    
    for _ in range(iterations):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        start = time.perf_counter()
        
        with torch.no_grad():
            result = model(X_T_data)
        
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        end = time.perf_counter()
        times.append((end - start) * 1000)
    
    result_np = result.cpu().numpy()
    return np.mean(times), np.std(times), np.min(times), np.max(times), result_np

# Измерение времени для X
print("\nИзмерение времени выполнения для X...")
time_X_mean, time_X_std, time_X_min, time_X_max, result_X = \
    measure_time_original_pytorch(X_tensor, model_X)
print(f"Время выполнения для X:")
print(f"  Среднее: {time_X_mean:.8f} мс")
print(f"  Стандартное отклонение: {time_X_std:.8f} мс")
print(f"  Минимум: {time_X_min:.8f} мс")
print(f"  Максимум: {time_X_max:.8f} мс")

# Измерение времени для X^T
print("\nИзмерение времени выполнения для X^T...")
time_XT_mean, time_XT_std, time_XT_min, time_XT_max, result_XT = \
    measure_time_transposed_pytorch(X_T_tensor, model_XT)
print(f"Время выполнения для X^T:")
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
        'Количество итераций измерения',
        'Устройство вычислений'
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
        f'{num_iterations}',
        str(device)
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
        f'{num_iterations}',
        str(device)
    ]
})

print("\n" + "="*100)
print("ТАБЛИЦА РЕЗУЛЬТАТОВ")
print("="*100)
print(results_table.to_string(index=False))

# Сохранение таблицы в файл
results_table.to_csv('results_table_pytorch.csv', index=False, encoding='utf-8-sig')
print("\nТаблица сохранена в results_table_pytorch.csv")

# Создание графиков
fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# График 1: Сравнение времени выполнения
bars = axes[0, 0].bar(['X', 'X^T'], [time_X_mean, time_XT_mean], 
               yerr=[time_X_std, time_XT_std], capsize=10, 
               color=['#2E86AB', '#A23B72'], alpha=0.8, edgecolor='black', linewidth=1.5)
axes[0, 0].set_ylabel('Время выполнения (мс)', fontsize=12, fontweight='bold')
axes[0, 0].set_title('Сравнение времени выполнения для X и X^T (PyTorch)', 
                     fontsize=14, fontweight='bold')
axes[0, 0].grid(True, alpha=0.3, linestyle='--')
axes[0, 0].set_yscale('log')  # Логарифмическая шкала для лучшей видимости
# Добавляем значения на столбцы
for i, (bar, mean, std) in enumerate(zip(bars, [time_X_mean, time_XT_mean], 
                                          [time_X_std, time_XT_std])):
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
axes[0, 1].set_title('Выходные значения модели (разные размерности)', 
                     fontsize=14, fontweight='bold')
axes[0, 1].legend(fontsize=10, loc='best')
axes[0, 1].grid(True, alpha=0.3, linestyle='--')

# График 3: Статистические характеристики выходов
stats_text = "Статистика выходов:\n"
stats_text += f"o (X): μ={np.mean(o_original):.4f}, σ={np.std(o_original):.4f}\n"
stats_text += f"o' (X^T): μ={np.mean(o_transposed):.4f}, σ={np.std(o_transposed):.4f}\n"
stats_text += f"\nФорма o: {o_original.shape}\n"
stats_text += f"Форма o': {o_transposed.shape}\n"
stats_text += f"\nУстройство: {device}"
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

print("\nИзмерение времени для различных размеров данных...")
for size in sizes:
    X_subset = X[:size, :]
    X_T_subset = X_T[:, :size]
    
    # Обучение моделей для подмножеств
    y_subset = y[:size]
    X_subset_tensor = torch.FloatTensor(X_subset).to(device)
    y_subset_tensor = torch.FloatTensor(y_subset).to(device)
    
    model_subset, _ = train_model(X_subset_tensor, y_subset_tensor,
                                   learning_rate=0.01, max_epochs=1000, random_seed=45)
    
    y_T_subset = np.random.randn(X_T_subset.shape[0])
    X_T_subset_tensor = torch.FloatTensor(X_T_subset).to(device)
    y_T_subset_tensor = torch.FloatTensor(y_T_subset).to(device)
    
    model_T_subset, _ = train_model(X_T_subset_tensor, y_T_subset_tensor,
                                     learning_rate=0.01, max_epochs=1000, random_seed=46)
    
    # Измерение времени
    t_X, std_X, _, _, _ = measure_time_original_pytorch(X_subset_tensor, model_subset, 
                                                          iterations=1000)
    t_XT, std_XT, _, _, _ = measure_time_transposed_pytorch(X_T_subset_tensor, model_T_subset,
                                                             iterations=1000)
    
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
axes[1, 1].set_title('Зависимость времени от размера данных (PyTorch)', 
                     fontsize=14, fontweight='bold')
axes[1, 1].legend(fontsize=11, loc='best')
axes[1, 1].grid(True, alpha=0.3, linestyle='--')
axes[1, 1].set_yscale('log')

plt.tight_layout()
plt.savefig('embedding_analysis_pytorch.png', dpi=300, bbox_inches='tight')
print("\nГрафики сохранены в embedding_analysis_pytorch.png")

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

print(f"\nИспользовано устройство: {device}")
print("\n" + "="*100)
print("АНАЛИЗ ЗАВЕРШЕН")
print("="*100)
