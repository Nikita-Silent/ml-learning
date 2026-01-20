"""
Анализ токенизации и классификации текста на основе формул
Формула (1.1): H = Encode_θ(x)
Формула (1.2): Pr_{ω,θ̂}(* | x) = Classify_ω(H) = Classify_ω(Encode_θ̂(x))
Формула (1.3): F_{ω̃,ϑ}(x_new) = [Pr(positive|x_new) Pr(negative|x_new) Pr(neutral|x_new)]
"""

import sys

# Проверка зависимостей
try:
    import numpy as np
except ImportError as e:
    print("ОШИБКА: Не установлен NumPy")
    print("Установите NumPy командой: pip install numpy")
    sys.exit(1)

try:
    import matplotlib.pyplot as plt
    import pandas as pd
    import seaborn as sns
except ImportError as e:
    print("ОШИБКА: Не установлены необходимые библиотеки")
    print("Установите их командой: pip install matplotlib pandas seaborn")
    sys.exit(1)

try:
    from sklearn.linear_model import LinearRegression
    from sklearn.metrics import confusion_matrix
except ImportError as e:
    print("ОШИБКА: Не установлен scikit-learn")
    print("Установите scikit-learn командой: pip install scikit-learn")
    sys.exit(1)

import time
import re
from collections import Counter

# Настройка matplotlib для поддержки русского языка
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.unicode_minus'] = False

# Чтение текста
import os
# Определение пути к файлу text.txt относительно расположения скрипта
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

print("="*100)
print("ЛАБОРАТОРНАЯ РАБОТА: АНАЛИЗ ТОКЕНИЗАЦИИ И КЛАССИФИКАЦИИ")
print("="*100)

# ============================================================================
# 1. ТОКЕНИЗАЦИЯ И СОЗДАНИЕ ЭМБЕДДИНГОВ
# ============================================================================

def extract_words(text):
    """Извлечение слов из текста"""
    words = re.findall(r'\b[а-яё]+\b', text.lower())
    return words

def tokenize_text(text):
    """Токенизация текста на слова"""
    words = extract_words(text)
    return words

def create_embeddings(words_list, dim=250):
    """
    Создает эмбеддинги для списка слов
    Размерность эмбеддинга = 250 (как требуется в задании)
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

# Токенизация текста
tokenized_words = tokenize_text(text)
print(f"\n1. ТОКЕНИЗАЦИЯ:")
print(f"   Всего слов в тексте: {len(tokenized_words)}")

# Извлечение уникальных слов (минимум 250)
unique_words = list(set(tokenized_words))
print(f"   Уникальных слов: {len(unique_words)}")

# Если уникальных слов меньше 250, дополняем наиболее частыми словами
if len(unique_words) < 250:
    word_counts = Counter(tokenized_words)
    # Добавляем наиболее частые слова
    top_words = [w for w, _ in word_counts.most_common(250)]
    unique_words = list(set(top_words + unique_words))

# Берем ровно 250 уникальных слов (или все доступные, если меньше)
# Если уникальных слов меньше 250, оставляем все доступные
if len(unique_words) > 250:
    unique_words = unique_words[:250]
print(f"   Используем {len(unique_words)} уникальных слов для эмбеддингов")

# Создание эмбеддингов (размерность 250)
embedding_dim = 250
embeddings_dict = create_embeddings(unique_words, embedding_dim)

# Создание матрицы эмбеддингов H (согласно формуле 1.1)
# H имеет форму: (количество слов, размерность эмбеддинга)
H_embeddings = np.array([embeddings_dict[word] for word in unique_words])
print(f"   Форма матрицы эмбеддингов H: {H_embeddings.shape}")
# Проверка соответствия размеров
assert len(unique_words) == H_embeddings.shape[0], f"Несоответствие: unique_words имеет {len(unique_words)} элементов, H_embeddings имеет {H_embeddings.shape[0]} строк"

# ============================================================================
# 2. РЕАЛИЗАЦИЯ ФОРМУЛ (1.1), (1.2), (1.3)
# ============================================================================

print(f"\n2. РЕАЛИЗАЦИЯ МОДЕЛЕЙ:")

# Формула (1.1): H = Encode_θ(x)
# Encode_θ - это кодировщик с параметрами θ
# В нашем случае используем линейную регрессию как базовую модель
def Encode_theta(x, theta):
    """
    Формула (1.1): H = Encode_θ(x)
    x - последовательность входных токенов
    theta - параметры кодировщика
    """
    # Если x - это последовательность токенов, применяем кодировщик
    if len(x.shape) == 1:
        # Один токен
        return x @ theta[:-1] + theta[-1]
    else:
        # Матрица токенов
        return x @ theta[:-1] + theta[-1]

# Обучение кодировщика Encode_θ
# Создаем целевую переменную для обучения кодировщика
np.random.seed(42)
# Убеждаемся, что размеры совпадают
num_samples = H_embeddings.shape[0]
assert num_samples == len(unique_words), f"Несоответствие: H_embeddings имеет {num_samples} строк, unique_words имеет {len(unique_words)} элементов"
y_encode = np.random.randn(num_samples, embedding_dim)

# Обучение кодировщика (линейная регрессия)
encoder_models = []
theta_hat_list = []

for dim in range(embedding_dim):
    model = LinearRegression()
    # Проверка размеров перед обучением
    assert H_embeddings.shape[0] == y_encode.shape[0], f"Несоответствие размеров: H_embeddings имеет {H_embeddings.shape[0]} строк, y_encode имеет {y_encode.shape[0]} строк"
    model.fit(H_embeddings, y_encode[:, dim])
    theta_hat = np.concatenate([model.coef_, [model.intercept_]])
    encoder_models.append(model)
    theta_hat_list.append(theta_hat)

# Применение формулы (1.1): H = Encode_θ̂(x)
# Используем обученный кодировщик
H_encoded = np.array([model.predict(H_embeddings) for model in encoder_models]).T
print("   Формула (1.1): H = Encode_θ̂(x)")
print(f"   Форма H после кодирования: {H_encoded.shape}")

# Формула (1.2): Pr_{ω,θ̂}(* | x) = Classify_ω(H) = Classify_ω(Encode_θ̂(x))
# Classify_ω - классификатор с параметрами ω
# Выход: распределение вероятностей по классам {положительная, отрицательная, нейтральная}

def Classify_omega(H, classifier_models):
    """
    Формула (1.2): Classify_ω(H)
    H - скрытое представление (выход кодировщика)
    classifier_models - список моделей классификатора для каждого класса
    Возвращает распределение вероятностей по классам
    """
    # Применяем классификатор к H для каждого класса
    logits = np.array([model.predict(H) for model in classifier_models]).T
    # Применяем softmax для получения вероятностей
    exp_logits = np.exp(logits - np.max(logits, axis=1, keepdims=True))
    probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)
    return probs

# Обучение классификатора Classify_ω
# Создаем метки классов для обучения (положительная, отрицательная, нейтральная)
np.random.seed(43)
# Генерируем метки классов (0 - положительная, 1 - отрицательная, 2 - нейтральная)
y_labels = np.random.randint(0, 3, size=len(unique_words))

# Создаем one-hot encoding для меток
y_onehot = np.zeros((len(unique_words), 3))
y_onehot[np.arange(len(unique_words)), y_labels] = 1

# Обучение классификатора (линейная регрессия для каждого класса)
classifier_models = []

for class_idx in range(3):
    model = LinearRegression()
    model.fit(H_encoded, y_onehot[:, class_idx])
    classifier_models.append(model)

# Применение формулы (1.2)
probs_classify = Classify_omega(H_encoded, classifier_models)
print("   Формула (1.2): Pr_{ω,θ̂}(* | x) = Classify_ω(H)")
print(f"   Форма распределения вероятностей: {probs_classify.shape}")

# Формула (1.3): F_{ω̃,ϑ}(x_new) = [Pr(positive|x_new) Pr(negative|x_new) Pr(neutral|x_new)]
def F_model(x_new, encoder_models, classifier_models):
    """
    Формула (1.3): F_{ω̃,ϑ}(x_new)
    x_new - новая последовательность токенов
    encoder_models - модели кодировщика
    classifier_models - модели классификатора
    """
    # Применяем кодировщик (формула 1.1)
    H_new = np.array([model.predict(x_new) for model in encoder_models]).T
    # Применяем классификатор (формула 1.2)
    probs = Classify_omega(H_new, classifier_models)
    return probs

# Применение формулы (1.3) к входным данным (всем эмбеддингам)
# Согласно заданию: "Примените формулу (1.3) на основе метода (1.2) и формулы (1.1) 
# непосредственно к полученным вами входным данным"
x_new = H_embeddings  # Применяем ко всем входным данным
probs_final = F_model(x_new, encoder_models, classifier_models)
print("   Формула (1.3): F_{ω̃,ϑ}(x_new)")
print(f"   Форма выходного распределения: {probs_final.shape}")
print(f"   Пример распределения для первого слова:")
print(f"      Положительная: {probs_final[0, 0]:.4f}")
print(f"      Отрицательная: {probs_final[0, 1]:.4f}")
print(f"      Нейтральная: {probs_final[0, 2]:.4f}")

# ============================================================================
# 3. СРАВНЕНИЕ ТОКЕНИЗИРОВАННЫХ И НЕТОКЕНИЗИРОВАННЫХ ДАННЫХ
# ============================================================================

print(f"\n3. СРАВНЕНИЕ ТОКЕНИЗИРОВАННЫХ И НЕТОКЕНИЗИРОВАННЫХ ДАННЫХ:")

# Создание нетокенизированных данных (сырые символы)
def create_non_tokenized_data(text, num_samples):
    """Создание нетокенизированных данных на основе символов"""
    # Берем больше символов из текста для получения достаточного количества уникальных
    chars = list(text[:num_samples*20])  # Берем больше символов для разнообразия
    # Создаем эмбеддинги для символов
    char_embeddings = {}
    np.random.seed(44)
    unique_chars = list(set(chars))
    
    # Если уникальных символов меньше, чем нужно, повторяем символы
    if len(unique_chars) < num_samples:
        # Дублируем символы до достижения нужного количества
        while len(unique_chars) < num_samples:
            unique_chars = unique_chars + unique_chars[:num_samples - len(unique_chars)]
        unique_chars = unique_chars[:num_samples]
    
    # Создаем эмбеддинги для всех символов
    for char in unique_chars:
        if char not in char_embeddings:
            hash_val = hash(char)
            np.random.seed(abs(hash_val) % 10000)
            embedding = np.random.randn(embedding_dim)
            embedding = embedding / np.linalg.norm(embedding)
            char_embeddings[char] = embedding
    
    # Создаем матрицу эмбеддингов для символов
    # Гарантируем, что количество строк равно num_samples
    non_tokenized_data = np.array([char_embeddings[char] for char in unique_chars[:num_samples]])
    assert non_tokenized_data.shape[0] == num_samples, \
        f"Ошибка: non_tokenized_data имеет {non_tokenized_data.shape[0]} строк, ожидалось {num_samples}"
    return non_tokenized_data

# Используем фактическое количество уникальных слов вместо жестко заданного 250
actual_num_samples = len(unique_words)
print(f"   DEBUG: actual_num_samples = {actual_num_samples}")
print(f"   DEBUG: y_encode.shape = {y_encode.shape}")
print(f"   DEBUG: H_embeddings.shape = {H_embeddings.shape}")
non_tokenized_embeddings = create_non_tokenized_data(text, num_samples=actual_num_samples)
print(f"   Форма токенизированных данных: {H_embeddings.shape}")
print(f"   Форма нетокенизированных данных: {non_tokenized_embeddings.shape}")

# Обучение моделей для нетокенизированных данных
# Кодировщик для нетокенизированных данных
encoder_models_non_token = []
# Проверка соответствия размеров
print(f"   DEBUG перед обучением: non_tokenized_embeddings.shape[0] = {non_tokenized_embeddings.shape[0]}, y_encode.shape[0] = {y_encode.shape[0]}")
assert non_tokenized_embeddings.shape[0] == y_encode.shape[0], \
    f"Несоответствие размеров: non_tokenized_embeddings имеет {non_tokenized_embeddings.shape[0]} строк, y_encode имеет {y_encode.shape[0]} строк. " \
    f"actual_num_samples = {actual_num_samples}, len(unique_words) = {len(unique_words)}, H_embeddings.shape[0] = {H_embeddings.shape[0]}"
for dim in range(embedding_dim):
    model = LinearRegression()
    model.fit(non_tokenized_embeddings, y_encode[:, dim])
    encoder_models_non_token.append(model)

H_encoded_non_token = np.array([model.predict(non_tokenized_embeddings) 
                                 for model in encoder_models_non_token]).T

# Классификатор для нетокенизированных данных
classifier_models_non_token = []

for class_idx in range(3):
    model = LinearRegression()
    model.fit(H_encoded_non_token, y_onehot[:, class_idx])
    classifier_models_non_token.append(model)

# ============================================================================
# 4. ИЗМЕРЕНИЕ СКОРОСТИ ПРЕДСКАЗАНИЙ
# ============================================================================

print(f"\n4. ИЗМЕРЕНИЕ СКОРОСТИ ПРЕДСКАЗАНИЙ:")

def predict_tokenized(x_data, encoder_models, classifier_models):
    """Предсказание для токенизированных данных"""
    # Кодирование
    H = np.array([model.predict(x_data) for model in encoder_models]).T
    # Классификация
    probs = Classify_omega(H, classifier_models)
    # Выбор класса с максимальной вероятностью
    predictions = np.argmax(probs, axis=1)
    return predictions, probs

def predict_non_tokenized(x_data, encoder_models, classifier_models):
    """Предсказание для нетокенизированных данных"""
    # Кодирование
    H = np.array([model.predict(x_data) for model in encoder_models]).T
    # Классификация
    probs = Classify_omega(H, classifier_models)
    # Выбор класса с максимальной вероятностью
    predictions = np.argmax(probs, axis=1)
    return predictions, probs

# Генерируем истинные метки для оценки
np.random.seed(45)
true_labels = np.random.randint(0, 3, size=len(unique_words))

# Предсказания для токенизированных данных
pred_tokenized, probs_tokenized = predict_tokenized(H_embeddings, encoder_models, classifier_models)
# Предсказания для нетокенизированных данных
pred_non_tokenized, probs_non_tokenized = predict_non_tokenized(
    non_tokenized_embeddings, encoder_models_non_token, classifier_models_non_token)

# Вычисление метрик
cm_tokenized = confusion_matrix(true_labels, pred_tokenized)
cm_non_tokenized = confusion_matrix(true_labels, pred_non_tokenized)

# Извлечение TP, FP, FN
TP_tokenized = np.diag(cm_tokenized)  # True Positives для каждого класса
FP_tokenized = cm_tokenized.sum(axis=0) - TP_tokenized  # False Positives
FN_tokenized = cm_tokenized.sum(axis=1) - TP_tokenized  # False Negatives

TP_non_tokenized = np.diag(cm_non_tokenized)
FP_non_tokenized = cm_non_tokenized.sum(axis=0) - TP_non_tokenized
FN_non_tokenized = cm_non_tokenized.sum(axis=1) - TP_non_tokenized

print(f"   True Positives (токенизированные): {TP_tokenized.sum()}")
print(f"   True Positives (нетокенизированные): {TP_non_tokenized.sum()}")
print(f"   False Positives (токенизированные): {FP_tokenized.sum()}")
print(f"   False Positives (нетокенизированные): {FP_non_tokenized.sum()}")
print(f"   False Negatives (токенизированные): {FN_tokenized.sum()}")
print(f"   False Negatives (нетокенизированные): {FN_non_tokenized.sum()}")

# Измерение времени выполнения (только для TP случаев)
num_iterations = 1000

def measure_prediction_time_tokenized(iterations=num_iterations):
    """Измерение времени предсказания для токенизированных данных (только TP)"""
    # Фильтруем только TP случаи
    tp_mask = pred_tokenized == true_labels
    tp_data = H_embeddings[tp_mask]
    
    if len(tp_data) == 0:
        return 0, 0, 0, 0
    
    times = []
    for _ in range(iterations):
        start = time.perf_counter()
        _, _ = predict_tokenized(tp_data, encoder_models, classifier_models)
        end = time.perf_counter()
        times.append((end - start) * 1000)  # в миллисекундах
    
    return np.mean(times), np.std(times), np.min(times), np.max(times)

def measure_prediction_time_non_tokenized(iterations=num_iterations):
    """Измерение времени предсказания для нетокенизированных данных (только TP)"""
    # Фильтруем только TP случаи
    tp_mask = pred_non_tokenized == true_labels
    tp_data = non_tokenized_embeddings[tp_mask]
    
    if len(tp_data) == 0:
        return 0, 0, 0, 0
    
    times = []
    for _ in range(iterations):
        start = time.perf_counter()
        _, _ = predict_non_tokenized(tp_data, encoder_models_non_token, classifier_models_non_token)
        end = time.perf_counter()
        times.append((end - start) * 1000)  # в миллисекундах
    
    return np.mean(times), np.std(times), np.min(times), np.max(times)

time_tokenized_mean, time_tokenized_std, time_tokenized_min, time_tokenized_max = \
    measure_prediction_time_tokenized()
time_non_tokenized_mean, time_non_tokenized_std, time_non_tokenized_min, time_non_tokenized_max = \
    measure_prediction_time_non_tokenized()

print(f"\n   Время выполнения (токенизированные, только TP):")
print(f"      Среднее: {time_tokenized_mean:.8f} мс")
print(f"      Стандартное отклонение: {time_tokenized_std:.8f} мс")
print(f"      Минимум: {time_tokenized_min:.8f} мс")
print(f"      Максимум: {time_tokenized_max:.8f} мс")

print(f"\n   Время выполнения (нетокенизированные, только TP):")
print(f"      Среднее: {time_non_tokenized_mean:.8f} мс")
print(f"      Стандартное отклонение: {time_non_tokenized_std:.8f} мс")
print(f"      Минимум: {time_non_tokenized_min:.8f} мс")
print(f"      Максимум: {time_non_tokenized_max:.8f} мс")

time_diff = abs(time_non_tokenized_mean - time_tokenized_mean)
time_diff_percent = (time_diff / time_tokenized_mean * 100) if time_tokenized_mean > 0 else 0
print(f"\n   Разница во времени: {time_diff:.8f} мс ({time_diff_percent:.4f}%)")

# ============================================================================
# 5. СОЗДАНИЕ ТАБЛИЦ РЕЗУЛЬТАТОВ
# ============================================================================

print(f"\n5. СОЗДАНИЕ ТАБЛИЦ РЕЗУЛЬТАТОВ:")

# Таблица 1: Сравнение скорости выполнения (только TP)
results_speed_table = pd.DataFrame({
    'Метрика': [
        'Среднее время выполнения (мс)',
        'Стандартное отклонение (мс)',
        'Минимальное время (мс)',
        'Максимальное время (мс)',
        'Разница во времени (мс)',
        'Относительная разница (%)',
        'Количество TP случаев',
        'Количество итераций измерения'
    ],
    'Токенизированные данные': [
        f'{time_tokenized_mean:.8f}',
        f'{time_tokenized_std:.8f}',
        f'{time_tokenized_min:.8f}',
        f'{time_tokenized_max:.8f}',
        '-',
        '-',
        f'{(pred_tokenized == true_labels).sum()}',
        f'{num_iterations}'
    ],
    'Нетокенизированные данные': [
        f'{time_non_tokenized_mean:.8f}',
        f'{time_non_tokenized_std:.8f}',
        f'{time_non_tokenized_min:.8f}',
        f'{time_non_tokenized_max:.8f}',
        f'{time_diff:.8f}',
        f'{time_diff_percent:.4f}%',
        f'{(pred_non_tokenized == true_labels).sum()}',
        f'{num_iterations}'
    ]
})

print("\n" + "="*100)
print("ТАБЛИЦА 1: СРАВНЕНИЕ СКОРОСТИ ВЫПОЛНЕНИЯ (ТОЛЬКО TP)")
print("="*100)
print(results_speed_table.to_string(index=False))
results_speed_table.to_csv('speed_comparison_table.csv', index=False, encoding='utf-8-sig')
print("\nТаблица сохранена в speed_comparison_table.csv")

# Таблица 2: Ошибочные предсказания
errors_table = pd.DataFrame({
    'Тип ошибки': [
        'False Positive (FP)',
        'False Negative (FN)',
        'Всего ошибок',
        'Точность (%)'
    ],
    'Токенизированные данные': [
        f'{FP_tokenized.sum()}',
        f'{FN_tokenized.sum()}',
        f'{FP_tokenized.sum() + FN_tokenized.sum()}',
        f'{(TP_tokenized.sum() / len(true_labels) * 100):.2f}%'
    ],
    'Нетокенизированные данные': [
        f'{FP_non_tokenized.sum()}',
        f'{FN_non_tokenized.sum()}',
        f'{FP_non_tokenized.sum() + FN_non_tokenized.sum()}',
        f'{(TP_non_tokenized.sum() / len(true_labels) * 100):.2f}%'
    ]
})

print("\n" + "="*100)
print("ТАБЛИЦА 2: ОШИБОЧНЫЕ ПРЕДСКАЗАНИЯ")
print("="*100)
print(errors_table.to_string(index=False))
errors_table.to_csv('errors_table.csv', index=False, encoding='utf-8-sig')
print("\nТаблица сохранена в errors_table.csv")

# Таблица 3: Детальная матрица ошибок по классам
detailed_errors = []
for class_idx, class_name in enumerate(['Положительная', 'Отрицательная', 'Нейтральная']):
    detailed_errors.append({
        'Класс': class_name,
        'TP (токенизированные)': TP_tokenized[class_idx],
        'FP (токенизированные)': FP_tokenized[class_idx],
        'FN (токенизированные)': FN_tokenized[class_idx],
        'TP (нетокенизированные)': TP_non_tokenized[class_idx],
        'FP (нетокенизированные)': FP_non_tokenized[class_idx],
        'FN (нетокенизированные)': FN_non_tokenized[class_idx]
    })

detailed_errors_table = pd.DataFrame(detailed_errors)
print("\n" + "="*100)
print("ТАБЛИЦА 3: ДЕТАЛЬНАЯ МАТРИЦА ОШИБОК ПО КЛАССАМ")
print("="*100)
print(detailed_errors_table.to_string(index=False))
detailed_errors_table.to_csv('detailed_errors_table.csv', index=False, encoding='utf-8-sig')
print("\nТаблица сохранена в detailed_errors_table.csv")

# Таблица 4: Разница результатов для TP случаев
# Вычисляем разницу вероятностей для TP случаев
tp_mask_tokenized = pred_tokenized == true_labels
tp_mask_non_tokenized = pred_non_tokenized == true_labels
tp_indices = np.where(tp_mask_tokenized & tp_mask_non_tokenized)[0]

if len(tp_indices) > 0:
    # Берем только общие TP случаи для сравнения
    tp_probs_tokenized = probs_tokenized[tp_indices]
    tp_probs_non_tokenized = probs_non_tokenized[tp_indices]
    
    # Вычисляем разницу вероятностей для каждого класса
    diff_positive = tp_probs_tokenized[:, 0] - tp_probs_non_tokenized[:, 0]
    diff_negative = tp_probs_tokenized[:, 1] - tp_probs_non_tokenized[:, 1]
    diff_neutral = tp_probs_tokenized[:, 2] - tp_probs_non_tokenized[:, 2]
    
    # Создаем таблицу с разницей результатов
    tp_differences = []
    for idx, (i, dp, dn, dnt) in enumerate(zip(tp_indices[:20],  # Показываем первые 20 для читаемости
                                                 diff_positive[:20],
                                                 diff_negative[:20],
                                                 diff_neutral[:20])):
        tp_differences.append({
            'Индекс': i,
            'Разница (Положительная)': f'{dp:.6f}',
            'Разница (Отрицательная)': f'{dn:.6f}',
            'Разница (Нейтральная)': f'{dnt:.6f}'
        })
    
    # Добавляем статистику
    tp_differences.append({
        'Индекс': 'Среднее',
        'Разница (Положительная)': f'{diff_positive.mean():.6f}',
        'Разница (Отрицательная)': f'{diff_negative.mean():.6f}',
        'Разница (Нейтральная)': f'{diff_neutral.mean():.6f}'
    })
    tp_differences.append({
        'Индекс': 'Станд. отклонение',
        'Разница (Положительная)': f'{diff_positive.std():.6f}',
        'Разница (Отрицательная)': f'{diff_negative.std():.6f}',
        'Разница (Нейтральная)': f'{diff_neutral.std():.6f}'
    })
    
    tp_differences_table = pd.DataFrame(tp_differences)
    print("\n" + "="*100)
    print("ТАБЛИЦА 4: РАЗНИЦА РЕЗУЛЬТАТОВ ДЛЯ TP СЛУЧАЕВ")
    print("="*100)
    print(tp_differences_table.to_string(index=False))
    tp_differences_table.to_csv('tp_differences_table.csv', index=False, encoding='utf-8-sig')
    print("\nТаблица сохранена в tp_differences_table.csv")
    
    # Сохраняем полные данные для графика
    tp_differences_full = {
        'diff_positive': diff_positive,
        'diff_negative': diff_negative,
        'diff_neutral': diff_neutral,
        'tp_indices': tp_indices
    }
else:
    print("\n" + "="*100)
    print("ВНИМАНИЕ: Нет общих TP случаев для сравнения разницы результатов")
    print("="*100)
    # Создаем пустые данные для избежания ошибок
    tp_differences_full = {
        'diff_positive': np.array([]),
        'diff_negative': np.array([]),
        'diff_neutral': np.array([]),
        'tp_indices': np.array([])
    }

# ============================================================================
# 6. СОЗДАНИЕ ГРАФИКОВ
# ============================================================================

print(f"\n6. СОЗДАНИЕ ГРАФИКОВ:")

fig = plt.figure(figsize=(20, 16))

# График 1: Сравнение скорости выполнения (только TP)
ax1 = plt.subplot(3, 3, 1)
bars = ax1.bar(['Токенизированные', 'Нетокенизированные'], 
               [time_tokenized_mean, time_non_tokenized_mean],
               yerr=[time_tokenized_std, time_non_tokenized_std],
               capsize=10, color=['#2E86AB', '#A23B72'], alpha=0.8, 
               edgecolor='black', linewidth=1.5)
ax1.set_ylabel('Время выполнения (мс)', fontsize=12, fontweight='bold')
ax1.set_title('Сравнение скорости выполнения\n(только True Positive)', 
              fontsize=14, fontweight='bold')
ax1.grid(True, alpha=0.3, linestyle='--')
for i, (bar, mean, std) in enumerate(zip(bars, [time_tokenized_mean, time_non_tokenized_mean],
                                          [time_tokenized_std, time_non_tokenized_std])):
    height = bar.get_height()
    ax1.text(bar.get_x() + bar.get_width()/2., height,
             f'{mean:.6f}\n±{std:.6f}',
             ha='center', va='bottom', fontsize=9, fontweight='bold')

# Дополнительный график: Графическая зависимость разницы результатов (только TP)
# Создаем данные для графика разницы результатов
tp_mask_tokenized = pred_tokenized == true_labels
tp_mask_non_tokenized = pred_non_tokenized == true_labels
tp_indices = np.where(tp_mask_tokenized & tp_mask_non_tokenized)[0]

if len(tp_indices) > 0:
    # Берем только общие TP случаи для сравнения
    tp_probs_tokenized = probs_tokenized[tp_indices]
    tp_probs_non_tokenized = probs_non_tokenized[tp_indices]
    
    # Вычисляем разницу вероятностей для каждого класса
    diff_positive = tp_probs_tokenized[:, 0] - tp_probs_non_tokenized[:, 0]
    diff_negative = tp_probs_tokenized[:, 1] - tp_probs_non_tokenized[:, 1]
    diff_neutral = tp_probs_tokenized[:, 2] - tp_probs_non_tokenized[:, 2]
    
    # Сохраняем данные разницы для таблицы
    tp_differences_data = {
        'Индекс': tp_indices,
        'Разница (Положительная)': diff_positive,
        'Разница (Отрицательная)': diff_negative,
        'Разница (Нейтральная)': diff_neutral
    }

# График 2: Разница во времени выполнения
ax2 = plt.subplot(3, 3, 2)
ax2.bar(['Разница'], [time_diff], color='#F18F01', alpha=0.8, 
        edgecolor='black', linewidth=1.5)
ax2.set_ylabel('Разница во времени (мс)', fontsize=12, fontweight='bold')
ax2.set_title('Разница во времени выполнения\n(только TP)', 
              fontsize=14, fontweight='bold')
ax2.grid(True, alpha=0.3, linestyle='--')
ax2.text(0, time_diff, f'{time_diff:.6f} мс\n({time_diff_percent:.2f}%)',
         ha='center', va='bottom', fontsize=11, fontweight='bold')

# График 3: False Positive для токенизированных и нетокенизированных данных
ax3 = plt.subplot(3, 3, 3)
classes = ['Положительная', 'Отрицательная', 'Нейтральная']
x = np.arange(len(classes))
width = 0.35
bars1 = ax3.bar(x - width/2, FP_tokenized, width, label='Токенизированные',
                color='#2E86AB', alpha=0.8, edgecolor='black', linewidth=1)
bars2 = ax3.bar(x + width/2, FP_non_tokenized, width, label='Нетокенизированные',
                color='#A23B72', alpha=0.8, edgecolor='black', linewidth=1)
ax3.set_ylabel('Количество ошибок', fontsize=12, fontweight='bold')
ax3.set_title('False Positive (FP) по классам', fontsize=14, fontweight='bold')
ax3.set_xticks(x)
ax3.set_xticklabels(classes, rotation=45, ha='right')
ax3.legend(fontsize=10)
ax3.grid(True, alpha=0.3, linestyle='--', axis='y')
for bars in [bars1, bars2]:
    for bar in bars:
        height = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width()/2., height,
                f'{int(height)}', ha='center', va='bottom', fontsize=9)

# График 4: False Negative для токенизированных и нетокенизированных данных
ax4 = plt.subplot(3, 3, 4)
bars1 = ax4.bar(x - width/2, FN_tokenized, width, label='Токенизированные',
                color='#2E86AB', alpha=0.8, edgecolor='black', linewidth=1)
bars2 = ax4.bar(x + width/2, FN_non_tokenized, width, label='Нетокенизированные',
                color='#A23B72', alpha=0.8, edgecolor='black', linewidth=1)
ax4.set_ylabel('Количество ошибок', fontsize=12, fontweight='bold')
ax4.set_title('False Negative (FN) по классам', fontsize=14, fontweight='bold')
ax4.set_xticks(x)
ax4.set_xticklabels(classes, rotation=45, ha='right')
ax4.legend(fontsize=10)
ax4.grid(True, alpha=0.3, linestyle='--', axis='y')
for bars in [bars1, bars2]:
    for bar in bars:
        height = bar.get_height()
        ax4.text(bar.get_x() + bar.get_width()/2., height,
                f'{int(height)}', ha='center', va='bottom', fontsize=9)

# График 5: Общее сравнение ошибок
ax5 = plt.subplot(3, 3, 5)
error_types = ['FP', 'FN', 'Всего']
tokenized_errors = [FP_tokenized.sum(), FN_tokenized.sum(), 
                    FP_tokenized.sum() + FN_tokenized.sum()]
non_tokenized_errors = [FP_non_tokenized.sum(), FN_non_tokenized.sum(),
                        FP_non_tokenized.sum() + FN_non_tokenized.sum()]
x_err = np.arange(len(error_types))
bars1 = ax5.bar(x_err - width/2, tokenized_errors, width, label='Токенизированные',
                color='#2E86AB', alpha=0.8, edgecolor='black', linewidth=1)
bars2 = ax5.bar(x_err + width/2, non_tokenized_errors, width, label='Нетокенизированные',
                color='#A23B72', alpha=0.8, edgecolor='black', linewidth=1)
ax5.set_ylabel('Количество ошибок', fontsize=12, fontweight='bold')
ax5.set_title('Общее сравнение ошибок', fontsize=14, fontweight='bold')
ax5.set_xticks(x_err)
ax5.set_xticklabels(error_types)
ax5.legend(fontsize=10)
ax5.grid(True, alpha=0.3, linestyle='--', axis='y')
for bars in [bars1, bars2]:
    for bar in bars:
        height = bar.get_height()
        ax5.text(bar.get_x() + bar.get_width()/2., height,
                f'{int(height)}', ha='center', va='bottom', fontsize=9)

# График 6: Точность по классам
ax6 = plt.subplot(3, 3, 6)
accuracy_tokenized = TP_tokenized / (TP_tokenized + FP_tokenized + FN_tokenized + 1e-10) * 100
accuracy_non_tokenized = TP_non_tokenized / (TP_non_tokenized + FP_non_tokenized + FN_non_tokenized + 1e-10) * 100
bars1 = ax6.bar(x - width/2, accuracy_tokenized, width, label='Токенизированные',
                color='#2E86AB', alpha=0.8, edgecolor='black', linewidth=1)
bars2 = ax6.bar(x + width/2, accuracy_non_tokenized, width, label='Нетокенизированные',
                color='#A23B72', alpha=0.8, edgecolor='black', linewidth=1)
ax6.set_ylabel('Точность (%)', fontsize=12, fontweight='bold')
ax6.set_title('Точность по классам', fontsize=14, fontweight='bold')
ax6.set_xticks(x)
ax6.set_xticklabels(classes, rotation=45, ha='right')
ax6.legend(fontsize=10)
ax6.grid(True, alpha=0.3, linestyle='--', axis='y')
ax6.set_ylim([0, 100])
for bars in [bars1, bars2]:
    for bar in bars:
        height = bar.get_height()
        ax6.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.1f}%', ha='center', va='bottom', fontsize=9)

# График 7: Графическая зависимость разницы результатов (только TP)
ax7 = plt.subplot(3, 3, 7)
if len(tp_differences_full['tp_indices']) > 0:
    indices = np.arange(len(tp_differences_full['diff_positive']))
    ax7.plot(indices, tp_differences_full['diff_positive'], 'o-', 
             label='Разница (Положительная)', linewidth=2, markersize=4, color='#2E86AB')
    ax7.plot(indices, tp_differences_full['diff_negative'], 's-', 
             label='Разница (Отрицательная)', linewidth=2, markersize=4, color='#A23B72')
    ax7.plot(indices, tp_differences_full['diff_neutral'], '^-', 
             label='Разница (Нейтральная)', linewidth=2, markersize=4, color='#F18F01')
    ax7.axhline(y=0, color='black', linestyle='--', linewidth=1, alpha=0.5)
    ax7.set_xlabel('Индекс TP случая', fontsize=12, fontweight='bold')
    ax7.set_ylabel('Разница вероятностей', fontsize=12, fontweight='bold')
    ax7.set_title('Графическая зависимость разницы результатов\n(только True Positive)', 
                  fontsize=14, fontweight='bold')
    ax7.legend(fontsize=9)
    ax7.grid(True, alpha=0.3, linestyle='--')
else:
    ax7.text(0.5, 0.5, 'Нет данных для отображения', 
             ha='center', va='center', transform=ax7.transAxes, fontsize=12)
    ax7.set_title('Графическая зависимость разницы результатов\n(только True Positive)', 
                  fontsize=14, fontweight='bold')

# График 8: Графическая зависимость разницы результатов (только TP)
ax8 = plt.subplot(3, 3, 8)
if len(tp_differences_full['tp_indices']) > 0:
    indices = np.arange(len(tp_differences_full['diff_positive']))
    ax8.plot(indices, tp_differences_full['diff_positive'], 'o-', 
             label='Разница (Положительная)', linewidth=2, markersize=4, color='#2E86AB')
    ax8.plot(indices, tp_differences_full['diff_negative'], 's-', 
             label='Разница (Отрицательная)', linewidth=2, markersize=4, color='#A23B72')
    ax8.plot(indices, tp_differences_full['diff_neutral'], '^-', 
             label='Разница (Нейтральная)', linewidth=2, markersize=4, color='#F18F01')
    ax8.axhline(y=0, color='black', linestyle='--', linewidth=1, alpha=0.5)
    ax8.set_xlabel('Индекс TP случая', fontsize=12, fontweight='bold')
    ax8.set_ylabel('Разница вероятностей', fontsize=12, fontweight='bold')
    ax8.set_title('Графическая зависимость разницы результатов\n(только True Positive)', 
                  fontsize=14, fontweight='bold')
    ax8.legend(fontsize=9)
    ax8.grid(True, alpha=0.3, linestyle='--')
else:
    ax8.text(0.5, 0.5, 'Нет данных для отображения', 
             ha='center', va='center', transform=ax8.transAxes, fontsize=12)
    ax8.set_title('Графическая зависимость разницы результатов\n(только True Positive)', 
                  fontsize=14, fontweight='bold')

# График 9: Зависимость времени от количества TP случаев
ax9 = plt.subplot(3, 3, 9)
tp_counts = np.arange(10, min((pred_tokenized == true_labels).sum(), 
                               (pred_non_tokenized == true_labels).sum()) + 1, 10)
times_tokenized_sizes = []
times_non_tokenized_sizes = []

for tp_count in tp_counts:
    # Токенизированные
    tp_mask = pred_tokenized == true_labels
    tp_data = H_embeddings[tp_mask][:tp_count]
    if len(tp_data) > 0:
        times = []
        for _ in range(100):
            start = time.perf_counter()
            _, _ = predict_tokenized(tp_data, encoder_models, classifier_models)
            end = time.perf_counter()
            times.append((end - start) * 1000)
        times_tokenized_sizes.append(np.mean(times))
    else:
        times_tokenized_sizes.append(0)
    
    # Нетокенизированные
    tp_mask = pred_non_tokenized == true_labels
    tp_data = non_tokenized_embeddings[tp_mask][:tp_count]
    if len(tp_data) > 0:
        times = []
        for _ in range(100):
            start = time.perf_counter()
            _, _ = predict_non_tokenized(tp_data, encoder_models_non_token, classifier_models_non_token)
            end = time.perf_counter()
            times.append((end - start) * 1000)
        times_non_tokenized_sizes.append(np.mean(times))
    else:
        times_non_tokenized_sizes.append(0)

ax9.plot(tp_counts, times_tokenized_sizes, 'b-o', label='Токенизированные',
         linewidth=2, markersize=6)
ax9.plot(tp_counts, times_non_tokenized_sizes, 'r-s', label='Нетокенизированные',
         linewidth=2, markersize=6)
ax9.set_xlabel('Количество TP случаев', fontsize=12, fontweight='bold')
ax9.set_ylabel('Время выполнения (мс)', fontsize=12, fontweight='bold')
ax9.set_title('Зависимость времени от количества TP случаев', 
              fontsize=14, fontweight='bold')
ax9.legend(fontsize=10)
ax9.grid(True, alpha=0.3, linestyle='--')

# Создаем дополнительную фигуру для графиков разницы результатов
fig2 = plt.figure(figsize=(16, 6))

# График разницы результатов для TP случаев
ax_diff = plt.subplot(1, 2, 1)
if len(tp_differences_full['tp_indices']) > 0:
    indices = np.arange(len(tp_differences_full['diff_positive']))
    ax_diff.plot(indices, tp_differences_full['diff_positive'], 'o-', 
                 label='Разница (Положительная)', linewidth=2, markersize=4, color='#2E86AB')
    ax_diff.plot(indices, tp_differences_full['diff_negative'], 's-', 
                 label='Разница (Отрицательная)', linewidth=2, markersize=4, color='#A23B72')
    ax_diff.plot(indices, tp_differences_full['diff_neutral'], '^-', 
                 label='Разница (Нейтральная)', linewidth=2, markersize=4, color='#F18F01')
    ax_diff.axhline(y=0, color='black', linestyle='--', linewidth=1, alpha=0.5)
    ax_diff.set_xlabel('Индекс TP случая', fontsize=12, fontweight='bold')
    ax_diff.set_ylabel('Разница вероятностей', fontsize=12, fontweight='bold')
    ax_diff.set_title('Графическая зависимость разницы результатов\n(только True Positive)', 
                      fontsize=14, fontweight='bold')
    ax_diff.legend(fontsize=10)
    ax_diff.grid(True, alpha=0.3, linestyle='--')
else:
    ax_diff.text(0.5, 0.5, 'Нет данных для отображения', 
                 ha='center', va='center', transform=ax_diff.transAxes, fontsize=12)
    ax_diff.set_title('Графическая зависимость разницы результатов\n(только True Positive)', 
                      fontsize=14, fontweight='bold')

# Матрица ошибок для токенизированных данных (в дополнительной фигуре)
ax_cm1 = plt.subplot(1, 2, 2)
sns.heatmap(cm_tokenized, annot=True, fmt='d', cmap='Blues', ax=ax_cm1,
            xticklabels=classes, yticklabels=classes)
ax_cm1.set_title('Матрица ошибок (токенизированные)', fontsize=14, fontweight='bold')
ax_cm1.set_xlabel('Предсказанный класс', fontsize=11)
ax_cm1.set_ylabel('Истинный класс', fontsize=11)

plt.tight_layout()
plt.savefig('tp_differences_results.png', dpi=300, bbox_inches='tight')
print("Графики разницы результатов сохранены в tp_differences_results.png")

# Сохраняем основную фигуру
fig.tight_layout()
fig.savefig('second_analysis_results.png', dpi=300, bbox_inches='tight')
print("Основные графики сохранены в second_analysis_results.png")

# ============================================================================
# 7. ИТОГОВЫЙ ОТЧЕТ
# ============================================================================

print("\n" + "="*100)
print("ИТОГОВЫЙ ОТЧЕТ")
print("="*100)
print(f"\n1. ТОКЕНИЗАЦИЯ:")
print(f"   - Всего слов в тексте: {len(tokenized_words)}")
print(f"   - Уникальных слов использовано: {len(unique_words)}")
print(f"   - Размерность эмбеддингов: {embedding_dim}")

print(f"\n2. РЕАЛИЗАЦИЯ ФОРМУЛ:")
print("   - Формула (1.1): H = Encode_θ(x) - реализована")
print("   - Формула (1.2): Pr_{ω,θ̂}(* | x) = Classify_ω(H) - реализована")
print("   - Формула (1.3): F_{ω̃,ϑ}(x_new) - реализована")

print(f"\n3. СРАВНЕНИЕ СКОРОСТИ (только TP):")
print(f"   - Токенизированные данные: {time_tokenized_mean:.8f} мс")
print(f"   - Нетокенизированные данные: {time_non_tokenized_mean:.8f} мс")
print(f"   - Разница: {time_diff:.8f} мс ({time_diff_percent:.4f}%)")

print(f"\n4. ОШИБОЧНЫЕ ПРЕДСКАЗАНИЯ:")
print(f"   Токенизированные данные:")
print(f"   - False Positive: {FP_tokenized.sum()}")
print(f"   - False Negative: {FN_tokenized.sum()}")
print(f"   - Точность: {(TP_tokenized.sum() / len(true_labels) * 100):.2f}%")
print(f"\n   Нетокенизированные данные:")
print(f"   - False Positive: {FP_non_tokenized.sum()}")
print(f"   - False Negative: {FN_non_tokenized.sum()}")
print(f"   - Точность: {(TP_non_tokenized.sum() / len(true_labels) * 100):.2f}%")

print(f"\n5. СОЗДАННЫЕ ФАЙЛЫ:")
print(f"   - speed_comparison_table.csv - таблица сравнения скорости")
print(f"   - errors_table.csv - таблица ошибок")
print(f"   - detailed_errors_table.csv - детальная таблица ошибок по классам")
print(f"   - tp_differences_table.csv - таблица разницы результатов для TP случаев")
print(f"   - second_analysis_results.png - основные графические зависимости")
print(f"   - tp_differences_results.png - график разницы результатов для TP случаев")

print("\n" + "="*100)
print("АНАЛИЗ ЗАВЕРШЕН")
print("="*100)

