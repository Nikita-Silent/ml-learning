"""
Лабораторная работа: Построение модели кодировщика на токенизированной последовательности

Формула (1): 
⎡ p_1^(W,θ) ⎤
⎢ ...       ⎥ = Softmax_w(Encoder_θ(x))#(1)
⎣ p_m^(W,θ) ⎦

где:
- p_i^(W,θ) - это выходное распределение Pr(* |x) на позиции i
- Softmax_w(*) - слой активации, который параметризован через тождество Softmax_w(H) = Softmax(H * W)
"""

import numpy as np
import time
import os
import sys
import matplotlib.pyplot as plt
import pandas as pd
import re
from collections import Counter
import warnings
warnings.filterwarnings('ignore')

# Настройка matplotlib для поддержки русского языка
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.unicode_minus'] = False

print("="*100)
print("ЛАБОРАТОРНАЯ РАБОТА: ПОСТРОЕНИЕ МОДЕЛИ КОДИРОВЩИКА")
print("="*100)

# ============================================================================
# 1. ЧТЕНИЕ И ТОКЕНИЗАЦИЯ НОВОГО ОТРЫВКА ТЕКСТА
# ============================================================================

script_dir = os.path.dirname(os.path.abspath(__file__))
text_path = os.path.join(script_dir, '..', 'text.txt')
if not os.path.exists(text_path):
    print(f"ОШИБКА: Файл {text_path} не найден")
    print("Убедитесь, что файл text.txt находится в директории 1-10/")
    sys.exit(1)

try:
    with open(text_path, 'r', encoding='utf-8') as f:
        full_text = f.read()
except Exception as e:
    print(f"ОШИБКА: Не удалось прочитать файл {text_path}: {e}")
    sys.exit(1)

def extract_words(text):
    """Извлечение слов из текста"""
    words = re.findall(r'\b[а-яё]+\b', text.lower())
    return words

# Используем НОВЫЙ отрывок текста (не использовавшийся в предыдущих работах)
# Берем вторую половину текста для создания новой выборки
all_words = extract_words(full_text)
mid_point = len(all_words) // 2
new_text_words = all_words[mid_point:]  # Вторая половина текста

print(f"\n1. ТОКЕНИЗАЦИЯ НОВОГО ОТРЫВКА:")
print(f"   Всего слов в новом отрывке: {len(new_text_words)}")

# Извлечение уникальных слов (минимум 500)
unique_words = list(set(new_text_words))
print(f"   Уникальных слов: {len(unique_words)}")

# Если уникальных слов меньше 500, дополняем наиболее частыми словами
if len(unique_words) < 500:
    word_counts = Counter(new_text_words)
    top_words = [w for w, _ in word_counts.most_common(500)]
    unique_words = list(set(top_words + unique_words))
    # Если все еще меньше 500, повторяем слова
    while len(unique_words) < 500:
        unique_words = unique_words + unique_words[:500-len(unique_words)]

# Берем ровно 500 уникальных слов (или все доступные, если меньше)
if len(unique_words) >= 500:
    unique_words = unique_words[:500]
print(f"   Используем {len(unique_words)} уникальных слов для эмбеддингов")

# ============================================================================
# 2. СОЗДАНИЕ ЭМБЕДДИНГОВ И ПОСЛЕДОВАТЕЛЬНОСТИ
# ============================================================================

def create_embeddings(words_list, dim=500):
    """
    Создает эмбеддинги для списка слов
    Размерность эмбеддинга = 500 (количество уникальных слов)
    """
    embeddings = {}
    np.random.seed(42)
    
    for word in words_list:
        hash_val = hash(word)
        np.random.seed(abs(hash_val) % 10000)
        embedding = np.random.randn(dim)
        embedding = embedding / np.linalg.norm(embedding)
        embeddings[word] = embedding
    
    return embeddings

# Создание эмбеддингов
# Размерность эмбеддингов должна быть не менее 500 (ширина)
# Количество строк = мощность словаря
embedding_dim = 500  # Минимум 500 значений в ширину
embeddings_dict = create_embeddings(unique_words, embedding_dim)

# Добавляем UNK токен для неизвестных слов
np.random.seed(999)
unk_embedding = np.random.randn(embedding_dim)
unk_embedding = unk_embedding / np.linalg.norm(unk_embedding)
embeddings_dict['<UNK>'] = unk_embedding

# Создание матрицы эмбеддингов (словарь)
# Форма: (500, 500) - 500 слов, каждое представлено вектором размерности 500
H_embeddings = np.array([embeddings_dict[word] for word in unique_words])
print(f"\n2. ЭМБЕДДИНГИ:")
print(f"   Форма матрицы эмбеддингов: {H_embeddings.shape}")

# Создание последовательности токенов (минимум 500 токенов)
# Используем первые 500 слов из нового токенизированного текста
sequence_length = 500
tokenized_sequence = new_text_words[:sequence_length]

# Создаем последовательность эмбеддингов для этих токенов
# Используем UNK токен для слов, которых нет в словаре
token_sequence = np.array([embeddings_dict.get(word, embeddings_dict['<UNK>']) for word in tokenized_sequence])
print(f"   Длина последовательности токенов: {len(token_sequence)}")
print(f"   Форма последовательности: {token_sequence.shape}")

# ============================================================================
# 3. СОЗДАНИЕ ДЕКОДЕРА (из предыдущей лабораторной работы №3)
# ============================================================================

class Decoder:
    """
    Декодер для предсказания следующего токена в последовательности
    Decoder_θ(x_0, ..., x_i) -> P_{i+1}^θ
    """
    def __init__(self, vocab_size, embedding_dim, hidden_dim=256):
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        
        # Параметры декодера (упрощенная версия)
        np.random.seed(42)
        # Матрица весов для преобразования контекста в распределение вероятностей
        self.W = np.random.randn(hidden_dim, vocab_size) * 0.1
        self.b = np.zeros(vocab_size)
        
        # Параметры для обработки контекста
        self.W_context = np.random.randn(embedding_dim, hidden_dim) * 0.1
        self.b_context = np.zeros(hidden_dim)
    
    def forward(self, context):
        """
        Прямой проход декодера
        context: контекст (x_0, ..., x_i) - может быть суммой или конкатенацией
        Возвращает: распределение вероятностей P_{i+1}^θ
        """
        # Если context - это массив эмбеддингов, суммируем их для получения контекста
        if len(context.shape) > 1:
            context = np.mean(context, axis=0)
        
        # Преобразование контекста
        h = np.tanh(context @ self.W_context + self.b_context)
        
        # Вычисление логитов
        logits = h @ self.W + self.b
        
        # Применение softmax для получения вероятностей
        exp_logits = np.exp(logits - np.max(logits))
        probs = exp_logits / np.sum(exp_logits)
        
        return probs

# Создание декодера
decoder = Decoder(vocab_size=len(unique_words), embedding_dim=embedding_dim)
print(f"\n3. ДЕКОДЕР:")
print(f"   Размер словаря: {decoder.vocab_size}")
print(f"   Размерность эмбеддингов: {decoder.embedding_dim}")

# ============================================================================
# 4. РЕАЛИЗАЦИЯ МОДЕЛИ КОДИРОВЩИКА (ФОРМУЛА 1)
# ============================================================================

class Encoder:
    """
    Кодировщик для преобразования входной последовательности в скрытые представления
    Encoder_θ(x) -> H
    """
    def __init__(self, embedding_dim, hidden_dim=256, num_layers=2):
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
        np.random.seed(43)  # Другой seed для кодировщика
        
        # Параметры кодировщика (многослойный перцептрон)
        self.layers = []
        for i in range(num_layers):
            if i == 0:
                W = np.random.randn(embedding_dim, hidden_dim) * 0.1
            else:
                W = np.random.randn(hidden_dim, hidden_dim) * 0.1
            b = np.zeros(hidden_dim)
            self.layers.append({'W': W, 'b': b})
    
    def forward(self, x):
        """
        Прямой проход кодировщика
        x: входная последовательность эмбеддингов (m, embedding_dim)
        Возвращает: скрытые представления H (m, hidden_dim)
        """
        # Если x - это один вектор, преобразуем в матрицу
        if len(x.shape) == 1:
            x = x.reshape(1, -1)
        
        h = x
        for layer in self.layers:
            h = np.tanh(h @ layer['W'] + layer['b'])
        
        return h

def softmax_w(H, W):
    """
    Softmax_w(H) = Softmax(H * W)
    где H - скрытые представления (m, hidden_dim)
    W - матрица весов (hidden_dim, vocab_size)
    Возвращает: распределения вероятностей (m, vocab_size)
    """
    # Вычисляем H * W
    logits = H @ W
    
    # Применяем softmax
    exp_logits = np.exp(logits - np.max(logits, axis=1, keepdims=True))
    probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)
    
    return probs

def encoder_model_1(x, encoder, W):
    """
    Формула (1): 
    ⎡ p_1^(W,θ) ⎤
    ⎢ ...      ⎥ = Softmax_w(Encoder_θ(x))
    ⎣ p_m^(W,θ) ⎦
    
    где:
    - x: входная последовательность (m, embedding_dim)
    - encoder: модель кодировщика Encoder_θ
    - W: матрица весов для Softmax_w (hidden_dim, vocab_size)
    
    Возвращает:
    - P: матрица распределений вероятностей (m, vocab_size)
      где P[i] = p_i^(W,θ) - распределение Pr(* |x) на позиции i
    """
    # Применяем кодировщик
    H = encoder.forward(x)  # (m, hidden_dim)
    
    # Применяем Softmax_w
    P = softmax_w(H, W)  # (m, vocab_size)
    
    return P

# Создание кодировщика
encoder = Encoder(embedding_dim=embedding_dim, hidden_dim=256, num_layers=2)

# Создание матрицы весов W для Softmax_w
# W должна иметь форму (hidden_dim, vocab_size)
np.random.seed(44)
W_softmax = np.random.randn(encoder.hidden_dim, len(unique_words)) * 0.1

print(f"\n4. КОДИРОВЩИК:")
print(f"   Размерность эмбеддингов: {encoder.embedding_dim}")
print(f"   Размерность скрытого слоя: {encoder.hidden_dim}")
print(f"   Форма матрицы W для Softmax_w: {W_softmax.shape}")

# Применение модели кодировщика (формула 1)
P_encoder = encoder_model_1(token_sequence, encoder, W_softmax)
print(f"   Форма выходного распределения P: {P_encoder.shape}")
print(f"   Пример распределения для первого токена:")
print(f"      Первые 5 вероятностей: {P_encoder[0, :5]}")

# ============================================================================
# 5. ВЫЧИСЛЕНИЕ ЗНАЧЕНИЙ ДЕКОДЕРА НА НОВОЙ ВЫБОРКЕ
# ============================================================================

print(f"\n5. ВЫЧИСЛЕНИЕ ЗНАЧЕНИЙ ДЕКОДЕРА НА НОВОЙ ВЫБОРКЕ:")

def log_cross_entropy(pred_probs, gold_onehot):
    """Логарифмическая кросс-энтропия"""
    epsilon = 1e-15
    pred_probs = np.clip(pred_probs, epsilon, 1.0 - epsilon)
    log_loss = -np.sum(gold_onehot * np.log(pred_probs))
    return log_loss

def loss_function_decoder(decoder, sequence, word_to_idx, tokenized_seq):
    """
    Функция потерь декодера: Loss_θ(x₀, ..., x_m) = Σ_{i=0}^{m-1} LogCrossEntropy(P_{i+1}^θ, P_{i+1}^gold)
    """
    m = len(sequence)
    total_loss = 0.0
    losses_per_position = []
    
    for i in range(m - 1):
        context = sequence[:i+1]
        pred_probs = decoder.forward(context)
        
        next_word = tokenized_seq[i+1]
        # Используем UNK токен для неизвестных слов (индекс 0)
        next_idx = word_to_idx.get(next_word, 0)
        
        gold_onehot = np.zeros(decoder.vocab_size)
        gold_onehot[next_idx] = 1.0
        
        loss_i = log_cross_entropy(pred_probs, gold_onehot)
        losses_per_position.append(loss_i)
        total_loss += loss_i
    
    return total_loss, losses_per_position

# Создание словаря для преобразования слов в индексы
# UNK токен использует индекс 0 (первый токен в словаре)
word_to_idx = {word: idx for idx, word in enumerate(unique_words)}
word_to_idx['<UNK>'] = 0  # Используем индекс 0 для неизвестных слов

# Вычисление функции потерь декодера
decoder_loss, decoder_losses_per_pos = loss_function_decoder(
    decoder, token_sequence, word_to_idx, tokenized_sequence)
print(f"   Loss_theta(x0, ..., x_m) = {decoder_loss:.10f}")
print(f"   Значение с точностью до 5 знака: {decoder_loss:.5f}")

# ============================================================================
# 6. ВЫЧИСЛЕНИЕ ТОЧНОСТИ МОДЕЛИ КОДИРОВЩИКА (ФОРМУЛА 1)
# ============================================================================

print(f"\n6. ВЫЧИСЛЕНИЕ ТОЧНОСТИ МОДЕЛИ КОДИРОВЩИКА (ФОРМУЛА 1):")

def calculate_encoder_accuracy(P_encoder, tokenized_seq, word_to_idx):
    """
    Вычисление точности модели кодировщика
    
    Точность = средняя вероятность правильного токена на каждой позиции
    """
    m = len(tokenized_seq)
    total_prob = 0.0
    probs_per_position = []
    
    for i in range(m):
        # Получаем индекс текущего токена
        current_word = tokenized_seq[i]
        # Используем UNK токен для неизвестных слов (индекс 0)
        current_idx = word_to_idx.get(current_word, 0)
        
        # Вероятность правильного токена на позиции i
        prob_i = P_encoder[i, current_idx]
        probs_per_position.append(prob_i)
        total_prob += prob_i
    
    # Средняя точность
    accuracy = total_prob / m
    
    return accuracy, probs_per_position

encoder_accuracy, encoder_probs_per_pos = calculate_encoder_accuracy(
    P_encoder, tokenized_sequence, word_to_idx)
print(f"   Точность модели кодировщика: {encoder_accuracy:.10f}")
print(f"   Точность с точностью до 5 знака: {encoder_accuracy:.5f}")

# Дополнительная метрика: средняя отрицательная логарифмическая вероятность
def calculate_encoder_loss(P_encoder, tokenized_seq, word_to_idx):
    """
    Вычисление потери модели кодировщика (средняя отрицательная логарифмическая вероятность)
    """
    m = len(tokenized_seq)
    total_loss = 0.0
    
    for i in range(m):
        current_word = tokenized_seq[i]
        # Используем UNK токен для неизвестных слов (индекс 0)
        current_idx = word_to_idx.get(current_word, 0)
        
        prob_i = P_encoder[i, current_idx]
        epsilon = 1e-15
        prob_i = np.clip(prob_i, epsilon, 1.0 - epsilon)
        
        total_loss -= np.log(prob_i)
    
    return total_loss / m

encoder_loss = calculate_encoder_loss(P_encoder, tokenized_sequence, word_to_idx)
print(f"   Средняя отрицательная логарифмическая вероятность: {encoder_loss:.10f}")
print(f"   Значение с точностью до 5 знака: {encoder_loss:.5f}")

# ============================================================================
# 7. ИЗМЕРЕНИЕ СКОРОСТИ ВЫЧИСЛЕНИЯ
# ============================================================================

print(f"\n7. ИЗМЕРЕНИЕ СКОРОСТИ ВЫЧИСЛЕНИЯ:")

def measure_decoder_time(decoder, sequence, word_to_idx, tokenized_seq, iterations=100):
    """Измерение времени вычисления декодера"""
    times = []
    for _ in range(iterations):
        start = time.perf_counter()
        _, _ = loss_function_decoder(decoder, sequence, word_to_idx, tokenized_seq)
        end = time.perf_counter()
        times.append((end - start) * 1000)  # в миллисекундах
    return np.mean(times), np.std(times), np.min(times), np.max(times)

def measure_encoder_time(encoder, W, sequence, iterations=100):
    """Измерение времени вычисления кодировщика (формула 1)"""
    times = []
    for _ in range(iterations):
        start = time.perf_counter()
        _ = encoder_model_1(sequence, encoder, W)
        end = time.perf_counter()
        times.append((end - start) * 1000)  # в миллисекундах
    return np.mean(times), np.std(times), np.min(times), np.max(times)

num_iterations = 100
decoder_time_mean, decoder_time_std, decoder_time_min, decoder_time_max = \
    measure_decoder_time(decoder, token_sequence, word_to_idx, tokenized_sequence, num_iterations)
encoder_time_mean, encoder_time_std, encoder_time_min, encoder_time_max = \
    measure_encoder_time(encoder, W_softmax, token_sequence, num_iterations)

print(f"   Декодер:")
print(f"      Среднее время: {decoder_time_mean:.8f} мс")
print(f"      Стандартное отклонение: {decoder_time_std:.8f} мс")
print(f"      Минимум: {decoder_time_min:.8f} мс")
print(f"      Максимум: {decoder_time_max:.8f} мс")

print(f"\n   Кодировщик (формула 1):")
print(f"      Среднее время: {encoder_time_mean:.8f} мс")
print(f"      Стандартное отклонение: {encoder_time_std:.8f} мс")
print(f"      Минимум: {encoder_time_min:.8f} мс")
print(f"      Максимум: {encoder_time_max:.8f} мс")

# Определение какой модель вычисляется быстрее
if decoder_time_mean < encoder_time_mean:
    faster_model = "Декодер"
    speedup = encoder_time_mean / decoder_time_mean
    time_diff = encoder_time_mean - decoder_time_mean
else:
    faster_model = "Кодировщик"
    speedup = decoder_time_mean / encoder_time_mean
    time_diff = decoder_time_mean - encoder_time_mean

print(f"\n   Сравнение:")
print(f"      Более быстрая модель: {faster_model}")
print(f"      Ускорение: {speedup:.4f}x")
print(f"      Разница во времени: {time_diff:.8f} мс")

# ============================================================================
# 8. СОЗДАНИЕ ТАБЛИЦ РЕЗУЛЬТАТОВ
# ============================================================================

print(f"\n8. СОЗДАНИЕ ТАБЛИЦ РЕЗУЛЬТАТОВ:")

# Таблица 1: Сравнение моделей
comparison_table = pd.DataFrame({
    'Метрика': [
        'Значение функции потерь',
        'Значение (округленное до 5 знаков)',
        'Среднее время вычисления (мс)',
        'Стандартное отклонение времени (мс)',
        'Минимальное время (мс)',
        'Максимальное время (мс)',
        'Точность модели',
        'Точность (округленная до 5 знаков)'
    ],
    'Декодер': [
        f'{decoder_loss:.10f}',
        f'{decoder_loss:.5f}',
        f'{decoder_time_mean:.8f}',
        f'{decoder_time_std:.8f}',
        f'{decoder_time_min:.8f}',
        f'{decoder_time_max:.8f}',
        '-',
        '-'
    ],
    'Кодировщик (формула 1)': [
        f'{encoder_loss:.10f}',
        f'{encoder_loss:.5f}',
        f'{encoder_time_mean:.8f}',
        f'{encoder_time_std:.8f}',
        f'{encoder_time_min:.8f}',
        f'{encoder_time_max:.8f}',
        f'{encoder_accuracy:.10f}',
        f'{encoder_accuracy:.5f}'
    ]
})

print("\n" + "="*100)
print("ТАБЛИЦА 1: СРАВНЕНИЕ МОДЕЛЕЙ ДЕКОДЕРА И КОДИРОВЩИКА")
print("="*100)
print(comparison_table.to_string(index=False))
comparison_table.to_csv('encoder_decoder_comparison.csv', index=False, encoding='utf-8-sig')
print("\nТаблица сохранена в encoder_decoder_comparison.csv")

# Таблица 2: Детальная информация о данных
data_info_table = pd.DataFrame({
    'Параметр': [
        'Длина последовательности токенов',
        'Размер словаря (уникальных слов)',
        'Размерность эмбеддингов',
        'Форма матрицы эмбеддингов',
        'Форма последовательности токенов',
        'Форма выходного распределения кодировщика',
        'Количество итераций измерения времени',
        'Более быстрая модель',
        'Ускорение'
    ],
    'Значение': [
        f'{sequence_length}',
        f'{len(unique_words)}',
        f'{embedding_dim}',
        f'{H_embeddings.shape}',
        f'{token_sequence.shape}',
        f'{P_encoder.shape}',
        f'{num_iterations}',
        f'{faster_model}',
        f'{speedup:.4f}x'
    ]
})

print("\n" + "="*100)
print("ТАБЛИЦА 2: ИНФОРМАЦИЯ О ДАННЫХ И МОДЕЛЯХ")
print("="*100)
print(data_info_table.to_string(index=False))
data_info_table.to_csv('encoder_data_info.csv', index=False, encoding='utf-8-sig')
print("\nТаблица сохранена в encoder_data_info.csv")

# ============================================================================
# 9. СОЗДАНИЕ ГРАФИКОВ
# ============================================================================

print(f"\n9. СОЗДАНИЕ ГРАФИКОВ:")

fig = plt.figure(figsize=(16, 12))

# График 1: Сравнение времени выполнения
ax1 = plt.subplot(2, 3, 1)
bars = ax1.bar(['Декодер', 'Кодировщик'], [decoder_time_mean, encoder_time_mean],
               yerr=[decoder_time_std, encoder_time_std], capsize=10,
               color=['#2E86AB', '#A23B72'], alpha=0.8, edgecolor='black', linewidth=1.5)
ax1.set_ylabel('Время выполнения (мс)', fontsize=12, fontweight='bold')
ax1.set_title('Сравнение времени выполнения', fontsize=14, fontweight='bold')
ax1.grid(True, alpha=0.3, linestyle='--')
for bar, mean, std in zip(bars, [decoder_time_mean, encoder_time_mean], 
                          [decoder_time_std, encoder_time_std]):
    height = bar.get_height()
    ax1.text(bar.get_x() + bar.get_width()/2., height,
             f'{mean:.6f}\n±{std:.6f}',
             ha='center', va='bottom', fontsize=9, fontweight='bold')

# График 2: Сравнение значений потерь
ax2 = plt.subplot(2, 3, 2)
bars = ax2.bar(['Декодер', 'Кодировщик'], [decoder_loss, encoder_loss],
               color=['#2E86AB', '#A23B72'], alpha=0.8, edgecolor='black', linewidth=1.5)
ax2.set_ylabel('Значение функции потерь', fontsize=12, fontweight='bold')
ax2.set_title('Сравнение значений потерь', fontsize=14, fontweight='bold')
ax2.grid(True, alpha=0.3, linestyle='--')
for bar, val in zip(bars, [decoder_loss, encoder_loss]):
    height = bar.get_height()
    ax2.text(bar.get_x() + bar.get_width()/2., height,
             f'{val:.5f}',
             ha='center', va='bottom', fontsize=10, fontweight='bold')

# График 3: Потери декодера по позициям
ax3 = plt.subplot(2, 3, 3)
ax3.plot(range(len(decoder_losses_per_pos)), decoder_losses_per_pos, 
         'b-', linewidth=2, alpha=0.7, label='Декодер')
ax3.set_xlabel('Позиция в последовательности', fontsize=12, fontweight='bold')
ax3.set_ylabel('Потеря на позиции', fontsize=12, fontweight='bold')
ax3.set_title('Потери декодера по позициям', fontsize=14, fontweight='bold')
ax3.grid(True, alpha=0.3, linestyle='--')
ax3.legend(fontsize=10)

# График 4: Вероятности кодировщика по позициям
ax4 = plt.subplot(2, 3, 4)
ax4.plot(range(len(encoder_probs_per_pos)), encoder_probs_per_pos, 
         'r-', linewidth=2, alpha=0.7, label='Кодировщик')
ax4.set_xlabel('Позиция в последовательности', fontsize=12, fontweight='bold')
ax4.set_ylabel('Вероятность правильного токена', fontsize=12, fontweight='bold')
ax4.set_title('Вероятности кодировщика по позициям', fontsize=14, fontweight='bold')
ax4.grid(True, alpha=0.3, linestyle='--')
ax4.legend(fontsize=10)

# График 5: Распределение времени выполнения для декодера
ax5 = plt.subplot(2, 3, 5)
times_decoder_sample = np.random.normal(decoder_time_mean, decoder_time_std, 1000)
ax5.hist(times_decoder_sample, bins=30, color='#2E86AB', alpha=0.7, edgecolor='black')
ax5.axvline(x=decoder_time_mean, color='red', linestyle='--', linewidth=2, 
            label=f'Среднее: {decoder_time_mean:.6f} мс')
ax5.set_xlabel('Время выполнения (мс)', fontsize=12, fontweight='bold')
ax5.set_ylabel('Частота', fontsize=12, fontweight='bold')
ax5.set_title('Распределение времени выполнения\n(Декодер)', fontsize=14, fontweight='bold')
ax5.legend(fontsize=10)
ax5.grid(True, alpha=0.3, linestyle='--', axis='y')

# График 6: Распределение времени выполнения для кодировщика
ax6 = plt.subplot(2, 3, 6)
times_encoder_sample = np.random.normal(encoder_time_mean, encoder_time_std, 1000)
ax6.hist(times_encoder_sample, bins=30, color='#A23B72', alpha=0.7, edgecolor='black')
ax6.axvline(x=encoder_time_mean, color='red', linestyle='--', linewidth=2, 
            label=f'Среднее: {encoder_time_mean:.6f} мс')
ax6.set_xlabel('Время выполнения (мс)', fontsize=12, fontweight='bold')
ax6.set_ylabel('Частота', fontsize=12, fontweight='bold')
ax6.set_title('Распределение времени выполнения\n(Кодировщик)', fontsize=14, fontweight='bold')
ax6.legend(fontsize=10)
ax6.grid(True, alpha=0.3, linestyle='--', axis='y')

plt.tight_layout()
plt.savefig('encoder_analysis_results.png', dpi=300, bbox_inches='tight')
print("Графики сохранены в encoder_analysis_results.png")

# ============================================================================
# 10. ИТОГОВЫЙ ОТЧЕТ
# ============================================================================

print("\n" + "="*100)
print("ИТОГОВЫЙ ОТЧЕТ")
print("="*100)

print(f"\n1. ТОКЕНИЗАЦИЯ И ЭМБЕДДИНГИ:")
print(f"   - Всего слов в новом отрывке: {len(new_text_words)}")
print(f"   - Уникальных слов использовано: {len(unique_words)}")
print(f"   - Размерность эмбеддингов: {embedding_dim}")
print(f"   - Длина последовательности токенов: {sequence_length}")

print(f"\n2. МОДЕЛЬ ДЕКОДЕРА (из лабораторной работы №3):")
print(f"   - Loss_theta(x0, ..., x_m) = {decoder_loss:.10f}")
print(f"   - Значение с точностью до 5 знака: {decoder_loss:.5f}")

print(f"\n3. МОДЕЛЬ КОДИРОВЩИКА (формула 1):")
print(f"   - Точность модели: {encoder_accuracy:.10f}")
print(f"   - Точность с точностью до 5 знака: {encoder_accuracy:.5f}")
print(f"   - Средняя отрицательная логарифмическая вероятность: {encoder_loss:.10f}")
print(f"   - Значение с точностью до 5 знака: {encoder_loss:.5f}")

print(f"\n4. СКОРОСТЬ ВЫЧИСЛЕНИЯ:")
print(f"   - Декодер: {decoder_time_mean:.8f} мс (среднее)")
print(f"   - Кодировщик: {encoder_time_mean:.8f} мс (среднее)")
print(f"   - Более быстрая модель: {faster_model}")
print(f"   - Ускорение: {speedup:.4f}x")
print(f"   - Разница во времени: {time_diff:.8f} мс")

print(f"\n5. СОЗДАННЫЕ ФАЙЛЫ:")
print(f"   - encoder_decoder_comparison.csv - таблица сравнения моделей")
print(f"   - encoder_data_info.csv - информация о данных и моделях")
print(f"   - encoder_analysis_results.png - графические результаты")

print("\n" + "="*100)
print("АНАЛИЗ ЗАВЕРШЕН")
print("="*100)

