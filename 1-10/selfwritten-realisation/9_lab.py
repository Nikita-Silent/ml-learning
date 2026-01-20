"""
Лабораторная работа: Построение формулы самовнимания для языковой модели

Формула (1): Распределение вероятностей следующего токена
Pr(* | x₀, ..., xᵢ₋₁) #(1)

Формула (2): Максимизация логарифма правдоподобия
Σ (from i=1 to m) log Pr(xᵢ | x₀, ..., xᵢ₋₁) #(2)

Формула (3): Постнормализация
output = LNorm(F(input) + input) #(3)

Формула (4): Предварительная нормализация
output = LNorm(F(input)) + input #(4)

Формула (5): Самовнимание QKV
Att_qkv (Q, K, V) = Softmax ( (QK^T / sqrt(d)) + Mask ) V #(5)

где:
- input и output — матрицы m × d
- i-е строки входа и выхода — контекстные представления i-го токена
- F(*) — основная функция под-слоя (FFN или самовнимание)
- Q, K, V ∈ R^(m×d) — запросы, ключи и значения
- d — размерность эмбеддингов
- m — длина последовательности
"""

import numpy as np
import os
import sys
import matplotlib.pyplot as plt
import pandas as pd
import re
from collections import Counter
from typing import List, Tuple, Dict, Optional
import warnings
warnings.filterwarnings('ignore')

# Настройка matplotlib для поддержки русского языка
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.unicode_minus'] = False

print("="*100)
print("ЛАБОРАТОРНАЯ РАБОТА: ПОСТРОЕНИЕ ФОРМУЛЫ САМОВНИМАНИЯ")
print("ДЛЯ ЯЗЫКОВОЙ МОДЕЛИ")
print("="*100)

# ============================================================================
# КОНФИГУРАЦИЯ
# ============================================================================

class Config:
    """Конфигурация модели"""
    MIN_SENTENCES = 75
    EMBEDDING_DIM = 128  # d - размерность эмбеддингов
    VOCAB_SIZE = 500
    HIDDEN_DIM = 256
    NUM_HEADS = 8  # Количество голов внимания
    STUDENT_NUMBER = 2  # Порядковый номер в группе (четный -> формула 4, нечетный -> формула 3)
    EPSILON = 1e-8  # Малое значение для численной стабильности

config = Config()

# Определяем архитектуру нормализации на основе четности номера
USE_PRE_NORMALIZATION = (config.STUDENT_NUMBER % 2 == 0)  # Четный -> формула 4

print(f"\nКонфигурация:")
print(f"   Минимум предложений: {config.MIN_SENTENCES}")
print(f"   Размерность эмбеддингов (d): {config.EMBEDDING_DIM}")
print(f"   Размер словаря: {config.VOCAB_SIZE}")
print(f"   Номер студента: {config.STUDENT_NUMBER}")
print(f"   Архитектура нормализации: {'Предварительная нормализация (4)' if USE_PRE_NORMALIZATION else 'Постнормализация (3)'}")

# ============================================================================
# 1. ВЫБОР НОВОГО ОТРЫВКА ТЕКСТА (НЕ МЕНЕЕ 75 ПРЕДЛОЖЕНИЙ)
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

def extract_sentences(text: str) -> List[str]:
    """
    Извлечение предложений из текста
    
    Args:
        text: Исходный текст
        
    Returns:
        Список предложений
    """
    sentences = re.split(r'[.!?]+\s+', text)
    sentences = [s.strip() for s in sentences if len(s.strip()) > 10]
    return sentences

def extract_words(text: str) -> List[str]:
    """
    Извлечение слов из текста
    
    Args:
        text: Исходный текст
        
    Returns:
        Список слов
    """
    words = re.findall(r'\b[а-яё]+\b', text.lower())
    return words

# Извлекаем предложения
sentences = extract_sentences(full_text)
print(f"\n1. ИЗВЛЕЧЕНИЕ ПРЕДЛОЖЕНИЙ:")
print(f"   Всего предложений в тексте: {len(sentences)}")

# Выбираем новый отрывок (не менее 75 предложений)
# Используем первую четверть текста (если ранее использовались другие части)
start_idx = 0
end_idx = start_idx + max(config.MIN_SENTENCES, 80)  # Берем минимум 80 для надежности
selected_sentences = sentences[start_idx:end_idx]
selected_text = ' '.join(selected_sentences)

print(f"   Выбрано предложений для анализа: {len(selected_sentences)}")
print(f"   Диапазон: предложения {start_idx} - {end_idx - 1}")
print(f"   Первое предложение: {selected_sentences[0][:80]}...")
print(f"   Последнее предложение: {selected_sentences[-1][:80]}...")

# ============================================================================
# 2. ТОКЕНИЗАЦИЯ И ПОСТРОЕНИЕ ЭМБЕДДИНГОВ
# ============================================================================

# Токенизация выбранного отрывка
tokenized_words = extract_words(selected_text)
print(f"\n2. ТОКЕНИЗАЦИЯ:")
print(f"   Всего слов в выбранном отрывке: {len(tokenized_words)}")

# Извлечение уникальных слов
unique_words = list(set(tokenized_words))
print(f"   Уникальных слов: {len(unique_words)}")

# Если уникальных слов меньше VOCAB_SIZE, дополняем наиболее частыми словами
if len(unique_words) < config.VOCAB_SIZE:
    word_counts = Counter(tokenized_words)
    top_words = [w for w, _ in word_counts.most_common(config.VOCAB_SIZE)]
    unique_words = list(set(top_words + unique_words))
    while len(unique_words) < config.VOCAB_SIZE:
        unique_words = unique_words + unique_words[:config.VOCAB_SIZE - len(unique_words)]

# Берем ровно VOCAB_SIZE уникальных слов
if len(unique_words) >= config.VOCAB_SIZE:
    unique_words = unique_words[:config.VOCAB_SIZE]
print(f"   Используем {len(unique_words)} уникальных слов для словаря")

# Создание словаря для преобразования слов в индексы
word_to_idx = {word: idx for idx, word in enumerate(unique_words)}
idx_to_word = {idx: word for word, idx in word_to_idx.items()}

# Создание последовательности токенов
sequence_length = min(200, len(tokenized_words))  # Ограничиваем для вычислительной эффективности
tokenized_sequence = tokenized_words[:sequence_length]

print(f"   Длина последовательности токенов: {len(tokenized_sequence)}")
print(f"   Первые 10 токенов: {tokenized_sequence[:10]}")
print(f"   Последние 10 токенов: {tokenized_sequence[-10:]}")

# Построение эмбеддингов
def create_embeddings(vocab: List[str], dim: int = config.EMBEDDING_DIM) -> Dict[str, np.ndarray]:
    """
    Создает эмбеддинги для словаря
    
    Args:
        vocab: Список слов (словарь)
        dim: Размерность эмбеддинга (d)
        
    Returns:
        Словарь {слово: эмбеддинг}
    """
    embeddings = {}
    np.random.seed(42)
    
    for word in vocab:
        hash_val = hash(word)
        np.random.seed(abs(hash_val) % 10000)
        embedding = np.random.randn(dim)
        embedding = embedding / np.linalg.norm(embedding)
        embeddings[word] = embedding
    
    return embeddings

# Создание позиционных эмбеддингов
def create_positional_embeddings(max_len: int, dim: int = config.EMBEDDING_DIM) -> np.ndarray:
    """
    Создает позиционные эмбеддинги
    
    Args:
        max_len: Максимальная длина последовательности
        dim: Размерность эмбеддинга
        
    Returns:
        Массив позиционных эмбеддингов (max_len, dim)
    """
    np.random.seed(43)
    pos_embeddings = np.random.randn(max_len, dim)
    # Нормализуем каждый позиционный эмбеддинг
    for i in range(max_len):
        pos_embeddings[i] = pos_embeddings[i] / np.linalg.norm(pos_embeddings[i])
    return pos_embeddings

# Создание эмбеддингов
embeddings_dict = create_embeddings(unique_words, config.EMBEDDING_DIM)

# Добавляем UNK токен для неизвестных слов
np.random.seed(999)
unk_embedding = np.random.randn(config.EMBEDDING_DIM)
unk_embedding = unk_embedding / np.linalg.norm(unk_embedding)
embeddings_dict['<UNK>'] = unk_embedding

pos_embeddings = create_positional_embeddings(len(tokenized_sequence), config.EMBEDDING_DIM)

# Создание последовательности эмбеддингов
# eᵢ = токен-эмбеддинг xᵢ + позиционный эмбеддинг i
# Используем UNK токен для слов, которых нет в словаре
token_embeddings = np.array([embeddings_dict.get(word, embeddings_dict['<UNK>']) for word in tokenized_sequence])
sequence_embeddings = token_embeddings + pos_embeddings[:len(tokenized_sequence)]

print(f"\n   Эмбеддинги:")
print(f"   Форма токен-эмбеддингов: {token_embeddings.shape}")
print(f"   Форма позиционных эмбеддингов: {pos_embeddings[:len(tokenized_sequence)].shape}")
print(f"   Форма последовательности эмбеддингов: {sequence_embeddings.shape}")
print(f"   (m = {sequence_embeddings.shape[0]}, d = {sequence_embeddings.shape[1]})")

# ============================================================================
# 3. ПОСТРОЕНИЕ РАСПРЕДЕЛЕНИЯ СОГЛАСНО ФОРМУЛЕ (1)
# ============================================================================

class LanguageModel:
    """
    Языковая модель для вычисления распределения вероятностей
    """
    def __init__(self, vocab_size: int, embedding_dim: int, hidden_dim: int = config.HIDDEN_DIM):
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        
        np.random.seed(42)
        # Параметры для обработки контекста
        self.W_context = np.random.randn(embedding_dim, hidden_dim) * 0.1
        self.b_context = np.zeros(hidden_dim)
        
        # Параметры для предсказания
        self.W_out = np.random.randn(hidden_dim, vocab_size) * 0.1
        self.b_out = np.zeros(vocab_size)
    
    def compute_distribution(self, context_embeddings: np.ndarray) -> np.ndarray:
        """
        Вычисляет распределение вероятностей Pr(* | x₀, ..., xᵢ₋₁)
        
        Формула (1): Pr(* | x₀, ..., xᵢ₋₁)
        
        Args:
            context_embeddings: Эмбеддинги контекста (n, embedding_dim)
            
        Returns:
            Распределение вероятностей (vocab_size,)
        """
        # Усредняем эмбеддинги контекста
        if len(context_embeddings.shape) > 1:
            context = np.mean(context_embeddings, axis=0)
        else:
            context = context_embeddings
        
        # Преобразование контекста
        h = np.tanh(context @ self.W_context + self.b_context)
        
        # Вычисление логитов
        logits = h @ self.W_out + self.b_out
        
        # Применение softmax для получения вероятностей
        exp_logits = np.exp(logits - np.max(logits))
        probs = exp_logits / np.sum(exp_logits)
        
        return probs

# Создание модели
model = LanguageModel(len(unique_words), config.EMBEDDING_DIM, config.HIDDEN_DIM)

# Вычисление распределений для каждой позиции
distributions = []
for i in range(len(tokenized_sequence)):
    # Контекст: e₀, ..., e_{i-1}
    if i == 0:
        # Для первого токена контекст пустой (или только x₀)
        context = sequence_embeddings[0:1]
    else:
        context = sequence_embeddings[:i]
    
    # Вычисляем распределение Pr(* | x₀, ..., xᵢ₋₁)
    dist = model.compute_distribution(context)
    distributions.append(dist)

print(f"\n3. ФОРМУЛА (1) - РАСПРЕДЕЛЕНИЕ ВЕРОЯТНОСТЕЙ:")
print(f"   Pr(* | x₀, ..., xᵢ₋₁) #(1)")
print(f"   Вычислено распределений: {len(distributions)}")
print(f"   Пример распределения для позиции 0:")
print(f"     Форма: {distributions[0].shape}")
print(f"     Сумма вероятностей: {np.sum(distributions[0]):.6f}")
print(f"     Максимальная вероятность: {np.max(distributions[0]):.6f}")
print(f"     Токен с максимальной вероятностью: '{idx_to_word[np.argmax(distributions[0])]}'")

# ============================================================================
# 4. ПОСТРОЕНИЕ ВЫРАЖЕНИЯ МАКСИМИЗАЦИИ ПРАВДОПОДОБИЯ (2)
# ============================================================================

def compute_log_likelihood(
    tokenized_sequence: List[str],
    sequence_embeddings: np.ndarray,
    model: LanguageModel,
    word_to_idx: Dict[str, int]
) -> Tuple[float, List[float]]:
    """
    Вычисляет логарифм правдоподобия согласно формуле (2)
    
    Формула (2): Σ (from i=1 to m) log Pr(xᵢ | x₀, ..., xᵢ₋₁)
    
    Args:
        tokenized_sequence: Токенизированная последовательность
        sequence_embeddings: Эмбеддинги последовательности (m, d)
        model: Языковая модель
        word_to_idx: Словарь для преобразования слов в индексы
        
    Returns:
        Кортеж (общий логарифм правдоподобия, список логарифмов по позициям)
    """
    total_log_likelihood = 0.0
    log_likelihoods = []
    
    # Начинаем с i=1 (первый токен x₀ не учитывается в сумме)
    for i in range(1, len(tokenized_sequence)):
        # Контекст: e₀, ..., e_{i-1}
        context = sequence_embeddings[:i]
        
        # Вычисляем распределение Pr(* | x₀, ..., xᵢ₋₁)
        dist = model.compute_distribution(context)
        
        # Получаем индекс истинного токена xᵢ
        token_idx = int(word_to_idx.get(tokenized_sequence[i], 0))
        
        # Вероятность истинного токена
        token_prob = dist[token_idx]
        
        # Логарифм вероятности
        log_prob = np.log(token_prob + config.EPSILON)
        
        log_likelihoods.append(log_prob)
        total_log_likelihood += log_prob
    
    return total_log_likelihood, log_likelihoods

# Вычисление логарифма правдоподобия
total_log_likelihood, log_likelihoods = compute_log_likelihood(
    tokenized_sequence, sequence_embeddings, model, word_to_idx
)

print(f"\n4. ФОРМУЛА (2) - МАКСИМИЗАЦИЯ ЛОГАРИФМА ПРАВДОПОДОБИЯ:")
print(f"   Σ (from i=1 to m) log Pr(xᵢ | x₀, ..., xᵢ₋₁) #(2)")
print(f"   Общий логарифм правдоподобия: {total_log_likelihood:.6f}")
print(f"   Количество слагаемых: {len(log_likelihoods)}")
print(f"   Средний логарифм правдоподобия: {np.mean(log_likelihoods):.6f}")
print(f"   Минимальный логарифм: {np.min(log_likelihoods):.6f}")
print(f"   Максимальный логарифм: {np.max(log_likelihoods):.6f}")

# ============================================================================
# 5. РЕАЛИЗАЦИЯ ФОРМУЛ (3) И (4) - НОРМАЛИЗАЦИЯ
# ============================================================================

def layer_norm(x: np.ndarray, epsilon: float = config.EPSILON) -> np.ndarray:
    """
    Применяет нормализацию слоя
    
    Args:
        x: Входная матрица (m, d)
        epsilon: Малое значение для численной стабильности
        
    Returns:
        Нормализованная матрица (m, d)
    """
    # Вычисляем среднее и стандартное отклонение по последней оси (d)
    mean = np.mean(x, axis=-1, keepdims=True)
    std = np.std(x, axis=-1, keepdims=True)
    
    # Нормализуем
    normalized = (x - mean) / (std + epsilon)
    
    return normalized

def feed_forward_network(input_data: np.ndarray, hidden_dim: int = config.HIDDEN_DIM) -> np.ndarray:
    """
    Feed-Forward Network (FFN)
    
    Args:
        input_data: Входная матрица (m, d)
        hidden_dim: Размерность скрытого слоя
        
    Returns:
        Выходная матрица (m, d)
    """
    m, d = input_data.shape
    
    np.random.seed(44)
    # Параметры FFN
    W1 = np.random.randn(d, hidden_dim) * 0.1
    b1 = np.zeros(hidden_dim)
    W2 = np.random.randn(hidden_dim, d) * 0.1
    b2 = np.zeros(d)
    
    # Первый слой
    h = np.tanh(input_data @ W1 + b1)
    
    # Второй слой
    output = h @ W2 + b2
    
    return output

def post_normalization(input_data: np.ndarray, F_func) -> np.ndarray:
    """
    Формула (3): Постнормализация
    output = LNorm(F(input) + input)
    
    Args:
        input_data: Входная матрица (m, d)
        F_func: Функция под-слоя
        
    Returns:
        Выходная матрица (m, d)
    """
    # F(input) + input
    F_output = F_func(input_data)
    residual = F_output + input_data
    
    # LNorm(...)
    output = layer_norm(residual)
    
    return output

def pre_normalization(input_data: np.ndarray, F_func) -> np.ndarray:
    """
    Формула (4): Предварительная нормализация
    output = LNorm(F(input)) + input
    
    Args:
        input_data: Входная матрица (m, d)
        F_func: Функция под-слоя
        
    Returns:
        Выходная матрица (m, d)
    """
    # LNorm(F(input))
    F_output = F_func(input_data)
    normalized = layer_norm(F_output)
    
    # ... + input
    output = normalized + input_data
    
    return output

# Применение нормализации
if USE_PRE_NORMALIZATION:
    normalized_output = pre_normalization(sequence_embeddings, feed_forward_network)
    normalization_formula = "Формула (4): output = LNorm(F(input)) + input"
else:
    normalized_output = post_normalization(sequence_embeddings, feed_forward_network)
    normalization_formula = "Формула (3): output = LNorm(F(input) + input)"

print(f"\n5. НОРМАЛИЗАЦИЯ:")
print(f"   {normalization_formula}")
print(f"   Форма входной матрицы: {sequence_embeddings.shape} (m × d)")
print(f"   Форма выходной матрицы: {normalized_output.shape} (m × d)")
print(f"   Среднее значение входной матрицы: {np.mean(sequence_embeddings):.6f}")
print(f"   Среднее значение выходной матрицы: {np.mean(normalized_output):.6f}")

# ============================================================================
# 6. РЕАЛИЗАЦИЯ ФОРМУЛЫ (5) - САМОВНИМАНИЕ QKV
# ============================================================================

def scaled_dot_product_attention(
    Q: np.ndarray,
    K: np.ndarray,
    V: np.ndarray,
    mask: Optional[np.ndarray] = None
) -> np.ndarray:
    """
    Формула (5): Самовнимание QKV
    Att_qkv (Q, K, V) = Softmax ( (QK^T / sqrt(d)) + Mask ) V
    
    Args:
        Q: Матрица запросов (m, d)
        K: Матрица ключей (m, d)
        V: Матрица значений (m, d)
        mask: Маска внимания (m, m) или None
        
    Returns:
        Выходная матрица внимания (m, d)
    """
    m, d = Q.shape
    
    # QK^T / sqrt(d)
    scores = (Q @ K.T) / np.sqrt(d)
    
    # Добавляем маску, если она есть
    if mask is not None:
        scores = scores + mask
    
    # Softmax
    exp_scores = np.exp(scores - np.max(scores, axis=-1, keepdims=True))
    attention_weights = exp_scores / np.sum(exp_scores, axis=-1, keepdims=True)
    
    # Умножаем на V
    output = attention_weights @ V
    
    return output, attention_weights

def create_causal_mask(m: int) -> np.ndarray:
    """
    Создает каузальную маску для предотвращения внимания к будущим токенам
    
    Args:
        m: Длина последовательности
        
    Returns:
        Маска (m, m), где -inf для будущих позиций, 0 для прошлых и текущей
    """
    mask = np.triu(np.ones((m, m)) * -np.inf, k=1)
    return mask

# Создание матриц Q, K, V из эмбеддингов
def create_qkv_matrices(
    embeddings: np.ndarray,
    d_model: int = config.EMBEDDING_DIM
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Создает матрицы Q, K, V из эмбеддингов
    
    Args:
        embeddings: Эмбеддинги последовательности (m, d)
        d_model: Размерность модели
        
    Returns:
        Кортеж (Q, K, V) - все матрицы формы (m, d)
    """
    m, d = embeddings.shape
    
    np.random.seed(45)
    # Линейные преобразования для Q, K, V
    W_q = np.random.randn(d, d_model) * 0.1
    W_k = np.random.randn(d, d_model) * 0.1
    W_v = np.random.randn(d, d_model) * 0.1
    
    Q = embeddings @ W_q
    K = embeddings @ W_k
    V = embeddings @ W_v
    
    return Q, K, V

# Создание Q, K, V
Q, K, V = create_qkv_matrices(sequence_embeddings, config.EMBEDDING_DIM)

print(f"\n6. ФОРМУЛА (5) - САМОВНИМАНИЕ QKV:")
print(f"   Att_qkv (Q, K, V) = Softmax ( (QK^T / sqrt(d)) + Mask ) V #(5)")
print(f"   Форма Q: {Q.shape} (m × d)")
print(f"   Форма K: {K.shape} (m × d)")
print(f"   Форма V: {V.shape} (m × d)")
print(f"   где m = {Q.shape[0]}, d = {Q.shape[1]}")

# Создание каузальной маски
causal_mask = create_causal_mask(len(tokenized_sequence))

# Вычисление самовнимания
attention_output, attention_weights = scaled_dot_product_attention(Q, K, V, causal_mask)

print(f"\n   Результаты самовнимания:")
print(f"   Форма выходной матрицы: {attention_output.shape} (m × d)")
print(f"   Форма весов внимания: {attention_weights.shape} (m × m)")
print(f"   Среднее значение выходной матрицы: {np.mean(attention_output):.6f}")
print(f"   Среднее значение весов внимания: {np.mean(attention_weights):.6f}")

# ============================================================================
# 7. ИНТЕГРАЦИЯ САМОВНИМАНИЯ С НОРМАЛИЗАЦИЕЙ
# ============================================================================

def self_attention_layer(
    input_data: np.ndarray,
    use_pre_norm: bool = USE_PRE_NORMALIZATION,
    mask: Optional[np.ndarray] = None
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Слой самовнимания с нормализацией
    
    Args:
        input_data: Входная матрица (m, d)
        use_pre_norm: Использовать предварительную нормализацию (True) или постнормализацию (False)
        mask: Маска внимания (опционально)
        
    Returns:
        Кортеж (выходная матрица, веса внимания)
    """
    def F_attention(x):
        """Функция самовнимания для под-слоя"""
        Q, K, V = create_qkv_matrices(x, config.EMBEDDING_DIM)
        output, weights = scaled_dot_product_attention(Q, K, V, mask)
        return output
    
    if use_pre_norm:
        # Формула (4): output = LNorm(F(input)) + input
        output = pre_normalization(input_data, F_attention)
    else:
        # Формула (3): output = LNorm(F(input) + input)
        output = post_normalization(input_data, F_attention)
    
    # Получаем веса внимания для визуализации
    _, attention_weights = scaled_dot_product_attention(
        *create_qkv_matrices(input_data, config.EMBEDDING_DIM), mask
    )
    
    return output, attention_weights

# Применение слоя самовнимания с нормализацией
final_output, final_attention_weights = self_attention_layer(
    sequence_embeddings, USE_PRE_NORMALIZATION, causal_mask
)

print(f"\n7. ИНТЕГРАЦИЯ САМОВНИМАНИЯ С НОРМАЛИЗАЦИЕЙ:")
print(f"   Используемая архитектура: {'Предварительная нормализация (4)' if USE_PRE_NORMALIZATION else 'Постнормализация (3)'}")
print(f"   Форма входной матрицы: {sequence_embeddings.shape}")
print(f"   Форма выходной матрицы: {final_output.shape}")
print(f"   Форма весов внимания: {final_attention_weights.shape}")

# ============================================================================
# 8. ВИЗУАЛИЗАЦИЯ И АНАЛИЗ
# ============================================================================

# Визуализация весов внимания
fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# График 1: Веса внимания (первые 20x20)
attention_subset = final_attention_weights[:20, :20]
im1 = axes[0, 0].imshow(attention_subset, cmap='Blues', aspect='auto')
axes[0, 0].set_title('Веса внимания (первые 20x20 токенов)', fontsize=12, fontweight='bold')
axes[0, 0].set_xlabel('Позиция ключа', fontsize=10)
axes[0, 0].set_ylabel('Позиция запроса', fontsize=10)
plt.colorbar(im1, ax=axes[0, 0])

# График 2: Распределение вероятностей для нескольких позиций
positions_to_show = [0, 5, 10, 15]
for pos in positions_to_show:
    if pos < len(distributions):
        top_10_indices = np.argsort(distributions[pos])[-10:][::-1]
        top_10_probs = distributions[pos][top_10_indices]
        top_10_words = [idx_to_word[idx] for idx in top_10_indices]
        axes[0, 1].barh(range(len(top_10_words)), top_10_probs, alpha=0.7, label=f'Позиция {pos}')
axes[0, 1].set_xlabel('Вероятность', fontsize=10)
axes[0, 1].set_title('Топ-10 вероятных токенов по позициям', fontsize=12, fontweight='bold')
axes[0, 1].legend(fontsize=8)

# График 3: Логарифм правдоподобия по позициям
axes[1, 0].plot(range(1, len(log_likelihoods) + 1), log_likelihoods, 'b-', linewidth=2, marker='o', markersize=4)
axes[1, 0].set_xlabel('Позиция i', fontsize=10)
axes[1, 0].set_ylabel('log Pr(xᵢ | x₀, ..., xᵢ₋₁)', fontsize=10)
axes[1, 0].set_title('Логарифм правдоподобия по позициям', fontsize=12, fontweight='bold')
axes[1, 0].grid(True, alpha=0.3)

# График 4: Средние веса внимания по позициям
mean_attention = np.mean(final_attention_weights, axis=0)
axes[1, 1].bar(range(len(mean_attention)), mean_attention, alpha=0.7, color='green')
axes[1, 1].set_xlabel('Позиция', fontsize=10)
axes[1, 1].set_ylabel('Средний вес внимания', fontsize=10)
axes[1, 1].set_title('Средние веса внимания по позициям', fontsize=12, fontweight='bold')
axes[1, 1].grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig('self_attention_analysis.png', dpi=300, bbox_inches='tight')
print(f"\n8. ВИЗУАЛИЗАЦИЯ:")
print(f"   Графики сохранены в self_attention_analysis.png")

# ============================================================================
# 9. СОХРАНЕНИЕ РЕЗУЛЬТАТОВ
# ============================================================================

# Сохранение результатов
results_df = pd.DataFrame({
    'Метрика': [
        'Общий логарифм правдоподобия',
        'Средний логарифм правдоподобия',
        'Минимальный логарифм правдоподобия',
        'Максимальный логарифм правдоподобия',
        'Количество предложений',
        'Длина последовательности (m)',
        'Размерность эмбеддингов (d)',
        'Размер словаря',
        'Архитектура нормализации',
        'Среднее значение весов внимания',
        'Среднее значение выходной матрицы'
    ],
    'Значение': [
        f'{total_log_likelihood:.6f}',
        f'{np.mean(log_likelihoods):.6f}',
        f'{np.min(log_likelihoods):.6f}',
        f'{np.max(log_likelihoods):.6f}',
        f'{len(selected_sentences)}',
        f'{len(tokenized_sequence)}',
        f'{config.EMBEDDING_DIM}',
        f'{len(unique_words)}',
        f'{"Предварительная нормализация (4)" if USE_PRE_NORMALIZATION else "Постнормализация (3)"}',
        f'{np.mean(final_attention_weights):.6f}',
        f'{np.mean(final_output):.6f}'
    ]
})

results_df.to_csv('self_attention_results.csv', index=False, encoding='utf-8-sig')
print(f"   Результаты сохранены в self_attention_results.csv")

# Сохранение распределений вероятностей
distributions_df = pd.DataFrame({
    'Позиция': list(range(len(distributions))),
    'Токен': tokenized_sequence,
    'Вероятность_истинного_токена': [distributions[i][int(word_to_idx.get(tokenized_sequence[i], 0))] 
                                      for i in range(len(distributions))],
    'Максимальная_вероятность': [np.max(distributions[i]) for i in range(len(distributions))],
    'Токен_с_макс_вероятностью': [idx_to_word[np.argmax(distributions[i])] 
                                  for i in range(len(distributions))]
})

distributions_df.to_csv('probability_distributions.csv', index=False, encoding='utf-8-sig')
print(f"   Распределения вероятностей сохранены в probability_distributions.csv")

# Сохранение логарифмов правдоподобия
log_likelihood_df = pd.DataFrame({
    'Позиция_i': list(range(1, len(log_likelihoods) + 1)),
    'Токен_x_i': tokenized_sequence[1:],
    'log_Pr_x_i': log_likelihoods
})

log_likelihood_df.to_csv('log_likelihoods.csv', index=False, encoding='utf-8-sig')
print(f"   Логарифмы правдоподобия сохранены в log_likelihoods.csv")

print(f"\n" + "="*100)
print("АНАЛИЗ ЗАВЕРШЕН")
print("="*100)
print(f"\nИтоговые результаты:")
print(f"1. Формула (1): Построено {len(distributions)} распределений Pr(* | x₀, ..., xᵢ₋₁)")
print(f"2. Формула (2): Логарифм правдоподобия = {total_log_likelihood:.6f}")
print(f"3. Формула (3/4): Использована {'предварительная нормализация (4)' if USE_PRE_NORMALIZATION else 'постнормализация (3)'}")
print(f"4. Формула (5): Самовнимание QKV реализовано")
print(f"5. Интеграция: Самовнимание + нормализация применены к последовательности")

