"""
Лабораторная работа: Прогнозирование следующего токена на основе наиболее вероятного контекста (PyTorch реализация)

Формула (1): Цепное правило (произведение)
Pr(x₀, ..., xₘ) = Pr(x₀) * Pr(x₁|x₀) * Pr(x₂|x₀, x₁) * ... * Pr(xₘ|x₀, ..., xₘ₋₁)
                = Π (from i=0 to m) Pr(xᵢ|x₀, ..., xᵢ₋₁) #(1)

Формула (2): Альтернативный вид в логарифмической форме
log Pr(x₀, ..., xₘ) = log Pr(x₀) + log Pr(x₁|x₀) + ... + log Pr(xₘ|x₀, ..., xₘ₋₁)
                     = Σ (from i=0 to m) log Pr(xᵢ|x₀, ..., xᵢ₋₁) #(2)

Формула (3): Правило принятия решения для предсказания следующего токена
x̂ᵢ = arg maxₓᵢ ∈ V Pr(xᵢ|x₀, ..., xᵢ₋₁) #(3)

где:
- Pr(xᵢ|x₀, ..., xᵢ₋₁) — вероятность токена xᵢ при известных всех предыдущих токенах {x₀, ..., xᵢ₋₁}
- V — словарь (vocabulary)
- x̂ᵢ — предсказанный токен на позиции i
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import time
import matplotlib.pyplot as plt
import pandas as pd
import re
import os
import sys
from collections import Counter, defaultdict
from typing import List, Tuple, Dict, Optional
import numpy as np
import warnings
warnings.filterwarnings('ignore')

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
print("ЛАБОРАТОРНАЯ РАБОТА 7: ПРОГНОЗИРОВАНИЕ СЛЕДУЮЩЕГО ТОКЕНА (PYTORCH)")
print("НА ОСНОВЕ НАИБОЛЕЕ ВЕРОЯТНОГО КОНТЕКСТА")
print(f"Устройство: {device}")
print("="*100)

# ============================================================================
# КОНФИГУРАЦИЯ
# ============================================================================

class Config:
    """Конфигурация модели"""
    MIN_SENTENCES = 50
    VOCAB_SIZE = 500
    EMBEDDING_DIM = 500
    HIDDEN_DIM = 256
    SEQUENCE_LENGTH = 200  # Длина последовательности для генерации
    GENERATION_LENGTH = 20  # Количество токенов для генерации
    SMOOTHING_ALPHA = 0.01  # Параметр сглаживания для вероятностей

config = Config()

# ============================================================================
# 1. ВЫБОР И ТОКЕНИЗАЦИЯ НОВОГО ОТРЫВКА ТЕКСТА (НЕ МЕНЕЕ 50 ПРЕДЛОЖЕНИЙ)
# ============================================================================

# Определение пути к файлу text.txt относительно расположения скрипта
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

# Выбираем новый отрывок (не менее 50 предложений)
# Используем последнюю треть текста для нового отрывка
start_idx = 2 * len(sentences) // 3
end_idx = start_idx + max(config.MIN_SENTENCES, 60)
selected_sentences = sentences[start_idx:end_idx]
selected_text = ' '.join(selected_sentences)

print(f"   Выбрано предложений для анализа: {len(selected_sentences)}")
print(f"   Первое предложение: {selected_sentences[0][:80]}...")
print(f"   Последнее предложение: {selected_sentences[-1][:80]}...")

# Токенизация выбранного отрывка
tokenized_words = extract_words(selected_text)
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
sequence_length = min(config.SEQUENCE_LENGTH, len(tokenized_words))
tokenized_sequence = tokenized_words[:sequence_length]

print(f"\n2. ТОКЕНИЗАЦИЯ:")
print(f"   Длина последовательности токенов: {len(tokenized_sequence)}")
print(f"   Первые 10 токенов: {tokenized_sequence[:10]}")
print(f"   Последние 10 токенов: {tokenized_sequence[-10:]}")

# ============================================================================
# 3. ПОСТРОЕНИЕ МОДЕЛИ УСЛОВНЫХ ВЕРОЯТНОСТЕЙ
# ============================================================================

def build_ngram_model(
    tokenized_sequence: List[str],
    word_to_idx: Dict[str, int],
    max_n: int = 5
) -> Dict[Tuple[int, ...], Dict[int, float]]:
    """
    Строит n-gram модель для вычисления условных вероятностей
    
    Args:
        tokenized_sequence: Токенизированная последовательность
        word_to_idx: Словарь для преобразования слов в индексы
        max_n: Максимальный размер n-gram
        
    Returns:
        Словарь {(context): {token_idx: probability}}
    """
    ngram_counts = defaultdict(lambda: defaultdict(int))
    context_counts = defaultdict(int)
    
    # Подсчет n-gram
    for n in range(1, max_n + 1):
        for i in range(len(tokenized_sequence) - n + 1):
            context = tuple([word_to_idx.get(tokenized_sequence[j], 0) 
                            for j in range(i, i + n - 1)])
            next_token = word_to_idx.get(tokenized_sequence[i + n - 1], 0)
            
            ngram_counts[context][next_token] += 1
            context_counts[context] += 1
    
    # Вычисление вероятностей с сглаживанием
    vocab_size = len(word_to_idx)
    probabilities = {}
    
    for context, token_counts in ngram_counts.items():
        total = context_counts[context]
        probs = {}
        for token_idx in range(vocab_size):
            count = token_counts.get(token_idx, 0)
            # Сглаживание Лапласа
            prob = (count + config.SMOOTHING_ALPHA) / (total + config.SMOOTHING_ALPHA * vocab_size)
            probs[token_idx] = prob
        probabilities[context] = probs
    
    return probabilities

# Построение модели
ngram_model = build_ngram_model(tokenized_sequence, word_to_idx, max_n=5)

print(f"\n3. ПОСТРОЕНИЕ N-GRAM МОДЕЛИ:")
print(f"   Количество контекстов: {len(ngram_model)}")
print(f"   Пример контекста: {list(ngram_model.keys())[:3]}")

def compute_conditional_probability_pytorch(
    context: Tuple[int, ...],
    token_idx: int,
    ngram_model: Dict[Tuple[int, ...], Dict[int, float]],
    vocab_size: int
) -> float:
    """
    Вычисляет условную вероятность Pr(xᵢ|x₀, ..., xᵢ₋₁) (PyTorch версия)
    
    Args:
        context: Контекст (x₀, ..., xᵢ₋₁) как кортеж индексов
        token_idx: Индекс токена xᵢ
        ngram_model: N-gram модель
        vocab_size: Размер словаря
        
    Returns:
        Условная вероятность
    """
    # Пробуем найти точное совпадение контекста
    if context in ngram_model:
        return ngram_model[context].get(token_idx, config.SMOOTHING_ALPHA / (vocab_size * config.SMOOTHING_ALPHA))
    
    # Если контекст слишком длинный, используем более короткий контекст
    for n in range(len(context) - 1, 0, -1):
        short_context = context[-n:]
        if short_context in ngram_model:
            return ngram_model[short_context].get(token_idx, config.SMOOTHING_ALPHA / (vocab_size * config.SMOOTHING_ALPHA))
    
    # Если контекст не найден, возвращаем равномерное распределение
    return 1.0 / vocab_size

# ============================================================================
# 4. РЕАЛИЗАЦИЯ ФОРМУЛЫ (1) - ЦЕПНОЕ ПРАВИЛО
# ============================================================================

def compute_chain_rule_formula_1_pytorch(
    tokenized_sequence: List[str],
    word_to_idx: Dict[str, int],
    ngram_model: Dict[Tuple[int, ...], Dict[int, float]],
    vocab_size: int,
    start_idx: int = 0,
    end_idx: Optional[int] = None
) -> Tuple[float, List[float], List[Tuple[int, ...]]]:
    """
    Вычисляет вероятность последовательности по формуле (1) (PyTorch версия)
    Pr(x₀, ..., xₘ) = Π (from i=0 to m) Pr(xᵢ|x₀, ..., xᵢ₋₁)
    
    Args:
        tokenized_sequence: Токенизированная последовательность
        word_to_idx: Словарь для преобразования слов в индексы
        ngram_model: N-gram модель
        vocab_size: Размер словаря
        start_idx: Начальный индекс
        end_idx: Конечный индекс (если None, используется вся последовательность)
        
    Returns:
        Кортеж (общая вероятность, список вероятностей по позициям, список контекстов)
    """
    if end_idx is None:
        end_idx = len(tokenized_sequence)
    
    # Начальная вероятность Pr(x₀) - равномерное распределение
    first_token_idx = word_to_idx.get(tokenized_sequence[start_idx], 0)
    prob_x0 = 1.0 / vocab_size
    total_prob = prob_x0
    probabilities = [prob_x0]
    contexts = [()]
    
    # Вычисляем вероятности для остальных токенов
    context_list = []
    
    for i in range(start_idx + 1, end_idx):
        # Контекст: все предыдущие токены
        context_list.append(word_to_idx.get(tokenized_sequence[i - 1], 0))
        context = tuple(context_list[-min(5, len(context_list)):])  # Используем последние 5 токенов
        
        # Текущий токен
        token_idx = word_to_idx.get(tokenized_sequence[i], 0)
        
        # Условная вероятность Pr(xᵢ|x₀, ..., xᵢ₋₁)
        cond_prob = compute_conditional_probability_pytorch(context, token_idx, ngram_model, vocab_size)
        
        total_prob *= cond_prob
        probabilities.append(cond_prob)
        contexts.append(context)
    
    return total_prob, probabilities, contexts

# Вычисление вероятности по формуле (1)
# Используем первые 10 токенов для демонстрации
prob_1, probs_1, contexts_1 = compute_chain_rule_formula_1_pytorch(
    tokenized_sequence, word_to_idx, ngram_model, len(word_to_idx),
    start_idx=0, end_idx=min(10, len(tokenized_sequence))
)

print(f"\n4. ФОРМУЛА (1) - ЦЕПНОЕ ПРАВИЛО (ПРОИЗВЕДЕНИЕ):")
print(f"   Pr(x₀, ..., xₘ) = Π (from i=0 to m) Pr(xᵢ|x₀, ..., xᵢ₋₁)")
print(f"   Общая вероятность последовательности: {prob_1:.10e}")
print(f"   Вероятности по позициям:")
for i, (prob, context) in enumerate(zip(probs_1[:6], contexts_1[:6])):
    context_str = ', '.join([idx_to_word.get(idx, '?') for idx in context[:3]]) if context else '∅'
    print(f"     Pr(x_{i}|{context_str}) = {prob:.6f}")

# ============================================================================
# 5. РЕАЛИЗАЦИЯ ФОРМУЛЫ (2) - ЛОГАРИФМИЧЕСКАЯ ФОРМА
# ============================================================================

def compute_chain_rule_formula_2_pytorch(
    tokenized_sequence: List[str],
    word_to_idx: Dict[str, int],
    ngram_model: Dict[Tuple[int, ...], Dict[int, float]],
    vocab_size: int,
    start_idx: int = 0,
    end_idx: Optional[int] = None
) -> Tuple[float, List[float], List[Tuple[int, ...]]]:
    """
    Вычисляет вероятность последовательности по формуле (2) в логарифмической форме (PyTorch версия)
    log Pr(x₀, ..., xₘ) = Σ (from i=0 to m) log Pr(xᵢ|x₀, ..., xᵢ₋₁)
    
    Args:
        tokenized_sequence: Токенизированная последовательность
        word_to_idx: Словарь для преобразования слов в индексы
        ngram_model: N-gram модель
        vocab_size: Размер словаря
        start_idx: Начальный индекс
        end_idx: Конечный индекс (если None, используется вся последовательность)
        
    Returns:
        Кортеж (логарифм общей вероятности, список логарифмов вероятностей, список контекстов)
    """
    if end_idx is None:
        end_idx = len(tokenized_sequence)
    
    # Начальная вероятность Pr(x₀)
    first_token_idx = word_to_idx.get(tokenized_sequence[start_idx], 0)
    log_prob_x0 = np.log(1.0 / vocab_size)
    total_log_prob = log_prob_x0
    log_probabilities = [log_prob_x0]
    contexts = [()]
    
    # Вычисляем логарифмы вероятностей для остальных токенов
    context_list = []
    
    for i in range(start_idx + 1, end_idx):
        # Контекст: все предыдущие токены
        context_list.append(word_to_idx.get(tokenized_sequence[i - 1], 0))
        context = tuple(context_list[-min(5, len(context_list)):])  # Используем последние 5 токенов
        
        # Текущий токен
        token_idx = word_to_idx.get(tokenized_sequence[i], 0)
        
        # Условная вероятность Pr(xᵢ|x₀, ..., xᵢ₋₁)
        cond_prob = compute_conditional_probability_pytorch(context, token_idx, ngram_model, vocab_size)
        
        # Логарифм условной вероятности (используем PyTorch для численной стабильности)
        cond_prob_tensor = torch.tensor(cond_prob, dtype=torch.float32)
        log_cond_prob = torch.log(cond_prob_tensor + 1e-10).item()  # Добавляем малое значение для стабильности
        
        total_log_prob += log_cond_prob
        log_probabilities.append(log_cond_prob)
        contexts.append(context)
    
    return total_log_prob, log_probabilities, contexts

# Вычисление вероятности по формуле (2)
log_prob_2, log_probs_2, contexts_2 = compute_chain_rule_formula_2_pytorch(
    tokenized_sequence, word_to_idx, ngram_model, len(word_to_idx),
    start_idx=0, end_idx=min(10, len(tokenized_sequence))
)

# Преобразуем обратно в обычную вероятность для сравнения
prob_2 = np.exp(log_prob_2)

print(f"\n5. ФОРМУЛА (2) - ЛОГАРИФМИЧЕСКАЯ ФОРМА:")
print(f"   log Pr(x₀, ..., xₘ) = Σ (from i=0 to m) log Pr(xᵢ|x₀, ..., xᵢ₋₁)")
print(f"   Логарифм общей вероятности: {log_prob_2:.10f}")
print(f"   Общая вероятность (exp от логарифма): {prob_2:.10e}")
print(f"   Логарифмы вероятностей по позициям:")
for i, (log_prob, context) in enumerate(zip(log_probs_2[:6], contexts_2[:6])):
    context_str = ', '.join([idx_to_word.get(idx, '?') for idx in context[:3]]) if context else '∅'
    print(f"     log Pr(x_{i}|{context_str}) = {log_prob:.6f}")

# Проверка эквивалентности формул (1) и (2)
print(f"\n   Проверка эквивалентности формул (1) и (2):")
print(f"   Разница: |Pr_1 - Pr_2| = {abs(prob_1 - prob_2):.10e}")
print(f"   Относительная разница: {abs(prob_1 - prob_2) / max(prob_1, prob_2) * 100:.6f}%")

# ============================================================================
# 6. РЕАЛИЗАЦИЯ ФОРМУЛЫ (3) - ПРАВИЛО ПРИНЯТИЯ РЕШЕНИЯ
# ============================================================================

def predict_next_token_formula_3_pytorch(
    context: Tuple[int, ...],
    ngram_model: Dict[Tuple[int, ...], Dict[int, float]],
    vocab_size: int,
    idx_to_word: Dict[int, str]
) -> Tuple[int, float, Dict[int, float]]:
    """
    Предсказывает следующий токен по формуле (3) (PyTorch версия)
    x̂ᵢ = arg maxₓᵢ ∈ V Pr(xᵢ|x₀, ..., xᵢ₋₁)
    
    Args:
        context: Контекст (x₀, ..., xᵢ₋₁) как кортеж индексов
        ngram_model: N-gram модель
        vocab_size: Размер словаря
        idx_to_word: Словарь для преобразования индексов в слова
        
    Returns:
        Кортеж (индекс предсказанного токена, его вероятность, все вероятности)
    """
    # Вычисляем вероятности для всех токенов в словаре
    all_probs = {}
    
    for token_idx in range(vocab_size):
        prob = compute_conditional_probability_pytorch(context, token_idx, ngram_model, vocab_size)
        all_probs[token_idx] = prob
    
    # Преобразуем в PyTorch тензор для эффективного поиска максимума
    prob_tensor = torch.tensor([all_probs[i] for i in range(vocab_size)], dtype=torch.float32)
    predicted_idx = torch.argmax(prob_tensor).item()
    predicted_prob = all_probs[predicted_idx]
    
    return predicted_idx, predicted_prob, all_probs

# Демонстрация предсказания следующего токена
demo_context = tuple([word_to_idx.get(tokenized_sequence[i], 0) for i in range(min(3, len(tokenized_sequence)))])
predicted_idx, predicted_prob, all_probs = predict_next_token_formula_3_pytorch(
    demo_context, ngram_model, len(word_to_idx), idx_to_word
)

print(f"\n6. ФОРМУЛА (3) - ПРАВИЛО ПРИНЯТИЯ РЕШЕНИЯ:")
print(f"   x̂ᵢ = arg maxₓᵢ ∈ V Pr(xᵢ|x₀, ..., xᵢ₋₁)")
demo_context_str = ', '.join([idx_to_word.get(idx, '?') for idx in demo_context])
print(f"   Контекст: [{demo_context_str}]")
predicted_word = idx_to_word.get(predicted_idx, f'UNK_{predicted_idx}')
print(f"   Предсказанный токен: '{predicted_word}' (индекс: {predicted_idx})")
print(f"   Вероятность предсказанного токена: {predicted_prob:.6f}")
print(f"   Топ-5 наиболее вероятных токенов:")
top_5 = sorted(all_probs.items(), key=lambda x: x[1], reverse=True)[:5]
for idx, prob in top_5:
    word = idx_to_word.get(idx, f'UNK_{idx}')
    print(f"     '{word}' (индекс {idx}): {prob:.6f}")

# ============================================================================
# 7. ГЕНЕРАЦИЯ ПОСЛЕДОВАТЕЛЬНОСТИ НА ОСНОВЕ ПРЕДСКАЗАНИЙ (ТАБЛИЦА 1)
# ============================================================================

def generate_sequence_table_1_pytorch(
    initial_context: List[str],
    ngram_model: Dict[Tuple[int, ...], Dict[int, float]],
    word_to_idx: Dict[str, int],
    idx_to_word: Dict[int, str],
    vocab_size: int,
    length: int = config.GENERATION_LENGTH
) -> Tuple[List[str], List[Dict[str, any]]]:
    """
    Генерирует последовательность токенов на основе логики таблицы 1 (PyTorch версия)
    
    Таблица 1 показывает:
    - Контекст: текущая последовательность токенов
    - Предсказание: следующий токен
    - Правило принятия решения: arg max Pr(xᵢ|контекст)
    - Вероятность последовательности: произведение вероятностей
    
    Args:
        initial_context: Начальный контекст (например, ['<s>', 'a'])
        ngram_model: N-gram модель
        word_to_idx: Словарь для преобразования слов в индексы
        idx_to_word: Словарь для преобразования индексов в слова
        vocab_size: Размер словаря
        length: Длина генерируемой последовательности
        
    Returns:
        Кортеж (список сгенерированных токенов, список записей таблицы)
    """
    # Создаем специальный токен начала последовательности
    start_token = '<s>'
    if start_token not in word_to_idx:
        # Если токена нет, используем первый токен из словаря
        start_token = idx_to_word.get(0, unique_words[0] if unique_words else '')
    
    # Инициализируем контекст
    context_tokens = initial_context.copy()
    if not context_tokens:
        context_tokens = [start_token]
    
    generated_tokens = []
    table_entries = []
    sequence_prob = 1.0
    
    for step in range(length):
        # Преобразуем контекст в индексы
        context_indices = tuple([word_to_idx.get(token, 0) for token in context_tokens[-5:]])  # Используем последние 5 токенов
        
        # Предсказываем следующий токен по формуле (3)
        predicted_idx, predicted_prob, all_probs = predict_next_token_formula_3_pytorch(
            context_indices, ngram_model, vocab_size, idx_to_word
        )
        
        predicted_token = idx_to_word.get(predicted_idx, f'UNK_{predicted_idx}')
        generated_tokens.append(predicted_token)
        
        # Обновляем вероятность последовательности
        sequence_prob *= predicted_prob
        
        # Формируем запись для таблицы
        context_str = ' '.join(context_tokens)
        decision_rule = f"arg max_{{x_{step+len(context_tokens)} ∈ V}} Pr(x_{step+len(context_tokens)}|{context_str})"
        sequence_prob_str = f"Pr({' * '.join([f'Pr({t})' for t in context_tokens + [predicted_token]])})"
        
        table_entries.append({
            'Контекст': context_str,
            'Предсказание': predicted_token,
            'Правило принятия решения': decision_rule,
            'Вероятность последовательности': sequence_prob,
            'Вероятность токена': predicted_prob
        })
        
        # Добавляем предсказанный токен в контекст
        context_tokens.append(predicted_token)
    
    return generated_tokens, table_entries

# Генерация последовательности
# Используем первые несколько токенов из исходной последовательности как начальный контекст
initial_context = tokenized_sequence[:3] if len(tokenized_sequence) >= 3 else tokenized_sequence[:1]

generated_tokens, table_entries = generate_sequence_table_1_pytorch(
    initial_context, ngram_model, word_to_idx, idx_to_word, len(word_to_idx),
    length=config.GENERATION_LENGTH
)

print(f"\n7. ГЕНЕРАЦИЯ ПОСЛЕДОВАТЕЛЬНОСТИ (ТАБЛИЦА 1):")
print(f"   Начальный контекст: {' '.join(initial_context)}")
print(f"   Сгенерировано токенов: {len(generated_tokens)}")
print(f"\n   Таблица генерации (первые 5 записей):")
print(f"   {'Контекст':<30} {'Предсказание':<15} {'Вероятность токена':<20} {'Вероятность последовательности':<30}")
print(f"   {'-'*95}")
for i, entry in enumerate(table_entries[:5]):
    context = entry['Контекст'][:28] + '...' if len(entry['Контекст']) > 30 else entry['Контекст']
    print(f"   {context:<30} {entry['Предсказание']:<15} {entry['Вероятность токена']:<20.6f} {entry['Вероятность последовательности']:<30.6e}")

# Сохранение полной таблицы
table_df = pd.DataFrame(table_entries)
table_df.to_csv('generation_table_1_pytorch.csv', index=False, encoding='utf-8-sig')
print(f"\n   Полная таблица сохранена в generation_table_1_pytorch.csv")

# ============================================================================
# 8. РАСШИФРОВКА ТОКЕНОВ В ПРЕДЛОЖЕНИЯ И АНАЛИЗ
# ============================================================================

def decode_tokens_to_sentences(
    tokens: List[str],
    min_sentence_length: int = 3
) -> List[str]:
    """
    Расшифровывает токены в предложения на естественном языке
    
    Args:
        tokens: Список токенов
        min_sentence_length: Минимальная длина предложения
        
    Returns:
        Список предложений
    """
    # Объединяем токены в текст
    text = ' '.join(tokens)
    
    # Разделяем на предложения (по точкам, восклицательным и вопросительным знакам)
    sentences = re.split(r'[.!?]+\s*', text)
    sentences = [s.strip() for s in sentences if len(s.strip()) >= min_sentence_length]
    
    # Если предложений нет, возвращаем весь текст как одно предложение
    if not sentences:
        sentences = [text]
    
    return sentences

# Расшифровка сгенерированных токенов
full_sequence = initial_context + generated_tokens
decoded_sentences = decode_tokens_to_sentences(full_sequence)

print(f"\n8. РАСШИФРОВКА ТОКЕНОВ В ПРЕДЛОЖЕНИЯ:")
print(f"   Полная последовательность токенов ({len(full_sequence)} токенов):")
print(f"   {' '.join(full_sequence[:30])}...")
print(f"\n   Расшифрованные предложения ({len(decoded_sentences)} предложений):")
for i, sentence in enumerate(decoded_sentences, 1):
    print(f"   {i}. {sentence}")

# Анализ сгенерированного текста
def analyze_text_quality(
    sentences: List[str],
    original_sentences: List[str]
) -> Dict[str, any]:
    """
    Анализирует качество сгенерированного текста
    
    Args:
        sentences: Сгенерированные предложения
        original_sentences: Исходные предложения для сравнения
        
    Returns:
        Словарь с результатами анализа
    """
    analysis = {
        'количество_предложений': len(sentences),
        'средняя_длина_предложения': np.mean([len(s.split()) for s in sentences]) if sentences else 0,
        'общее_количество_слов': sum([len(s.split()) for s in sentences]),
        'уникальные_слова': len(set([word for s in sentences for word in s.split()])),
        'ошибки': []
    }
    
    # Проверка на грамматические ошибки
    for sentence in sentences:
        words = sentence.split()
        
        # Проверка на слишком короткие предложения
        if len(words) < 3:
            analysis['ошибки'].append(f"Слишком короткое предложение: '{sentence}'")
        
        # Проверка на повторяющиеся слова
        if len(words) > 1:
            for i in range(len(words) - 1):
                if words[i] == words[i + 1]:
                    analysis['ошибки'].append(f"Повторяющееся слово в предложении '{sentence}': '{words[i]}'")
        
        # Проверка на отсутствие заглавной буквы в начале (если предложение не начинается с числа)
        if words and not words[0][0].isdigit() and words[0][0].islower():
            analysis['ошибки'].append(f"Отсутствие заглавной буквы в начале: '{sentence}'")
    
    return analysis

# Анализ качества текста
text_analysis = analyze_text_quality(decoded_sentences, selected_sentences)

print(f"\n9. АНАЛИЗ КАЧЕСТВА СГЕНЕРИРОВАННОГО ТЕКСТА:")
print(f"   Количество предложений: {text_analysis['количество_предложений']}")
print(f"   Средняя длина предложения: {text_analysis['средняя_длина_предложения']:.2f} слов")
print(f"   Общее количество слов: {text_analysis['общее_количество_слов']}")
print(f"   Уникальных слов: {text_analysis['уникальные_слова']}")

if text_analysis['ошибки']:
    print(f"\n   Обнаруженные ошибки ({len(text_analysis['ошибки'])}):")
    for i, error in enumerate(text_analysis['ошибки'][:10], 1):  # Показываем первые 10 ошибок
        print(f"     {i}. {error}")
else:
    print(f"\n   Ошибок не обнаружено")

# Сопоставление с правилами русского языка
print(f"\n10. СОПОСТАВЛЕНИЕ С ПРАВИЛАМИ РУССКОГО ЯЗЫКА:")
print(f"   Анализ грамматической структуры:")

# Проверка согласования
def check_grammar_rules(sentences: List[str]) -> List[str]:
    """Проверяет основные правила русского языка"""
    issues = []
    
    for sentence in sentences:
        words = sentence.split()
        if len(words) < 2:
            continue
        
        # Простая проверка на наличие глаголов (слова, оканчивающиеся на -ть, -ти, -чь)
        has_verb = any([word.endswith(('ть', 'ти', 'чь', 'ся')) for word in words])
        if not has_verb and len(words) > 5:
            issues.append(f"Возможно отсутствие глагола в предложении: '{sentence}'")
        
        # Проверка на наличие существительных (слова длиннее 3 символов)
        long_words = [w for w in words if len(w) > 3]
        if len(long_words) < 2 and len(words) > 4:
            issues.append(f"Мало существительных в предложении: '{sentence}'")
    
    return issues

grammar_issues = check_grammar_rules(decoded_sentences)

if grammar_issues:
    print(f"   Обнаружены потенциальные грамматические проблемы:")
    for i, issue in enumerate(grammar_issues[:5], 1):
        print(f"     {i}. {issue}")
else:
    print(f"   Грамматическая структура в целом корректна")

# ============================================================================
# 11. ВЫВОДЫ И ВИЗУАЛИЗАЦИЯ
# ============================================================================

print(f"\n11. ВЫВОДЫ:")
print(f"   =========================================================================")
print(f"   1. Формула (1) - цепное правило (произведение):")
print(f"      Pr(x₀, ..., xₘ) = {prob_1:.10e}")
print(f"   2. Формула (2) - логарифмическая форма:")
print(f"      log Pr(x₀, ..., xₘ) = {log_prob_2:.10f}")
print(f"      Pr(x₀, ..., xₘ) = {prob_2:.10e}")
print(f"      Формулы (1) и (2) эквивалентны (разница: {abs(prob_1 - prob_2):.10e})")
print(f"   3. Формула (3) - правило принятия решения:")
print(f"      Успешно применена для предсказания следующего токена")
predicted_word_final = idx_to_word.get(predicted_idx, f'UNK_{predicted_idx}')
print(f"      Предсказанный токен: '{predicted_word_final}' с вероятностью {predicted_prob:.6f}")
print(f"   4. Генерация последовательности:")
print(f"      Сгенерировано {len(generated_tokens)} токенов")
print(f"      Получено {len(decoded_sentences)} предложений")
print(f"   5. Анализ качества:")
print(f"      Обнаружено ошибок: {len(text_analysis['ошибки'])}")
print(f"      Грамматических проблем: {len(grammar_issues)}")
print(f"   6. Устройство вычислений: {device}")
print(f"   =========================================================================")

# Визуализация результатов
fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# График 1: Сравнение вероятностей формул (1) и (2)
axes[0, 0].bar(['Формула (1)', 'Формула (2)'], [prob_1, prob_2],
               color=['#2E86AB', '#A23B72'], alpha=0.8, edgecolor='black', linewidth=1.5)
axes[0, 0].set_ylabel('Вероятность Pr(x)', fontsize=12, fontweight='bold')
axes[0, 0].set_title('Сравнение вероятностей для формул (1) и (2)\n(PyTorch)', fontsize=14, fontweight='bold')
axes[0, 0].grid(True, alpha=0.3, linestyle='--')
axes[0, 0].set_yscale('log')
for i, (label, prob) in enumerate(zip(['Формула (1)', 'Формула (2)'], [prob_1, prob_2])):
    axes[0, 0].text(i, prob, f'{prob:.2e}', ha='center', va='bottom', fontsize=9, fontweight='bold')

# График 2: Вероятности по позициям
positions = list(range(len(probs_1)))
axes[0, 1].plot(positions, probs_1, 'b-o', label='Формула (1)', markersize=6, linewidth=2)
axes[0, 1].plot(positions, [np.exp(log_prob) for log_prob in log_probs_2], 'r-s', 
                label='Формула (2)', markersize=6, linewidth=2)
axes[0, 1].set_xlabel('Позиция в последовательности', fontsize=12, fontweight='bold')
axes[0, 1].set_ylabel('Вероятность', fontsize=12, fontweight='bold')
axes[0, 1].set_title('Вероятности по позициям', fontsize=14, fontweight='bold')
axes[0, 1].legend(fontsize=10, loc='best')
axes[0, 1].grid(True, alpha=0.3, linestyle='--')
axes[0, 1].set_yscale('log')

# График 3: Логарифмы вероятностей по позициям
axes[1, 0].plot(positions, [np.log(p + 1e-10) for p in probs_1], 'b-o', 
                label='log Формула (1)', markersize=6, linewidth=2)
axes[1, 0].plot(positions, log_probs_2, 'r-s', label='Формула (2)', markersize=6, linewidth=2)
axes[1, 0].set_xlabel('Позиция в последовательности', fontsize=12, fontweight='bold')
axes[1, 0].set_ylabel('log Вероятность', fontsize=12, fontweight='bold')
axes[1, 0].set_title('Логарифмы вероятностей по позициям', fontsize=14, fontweight='bold')
axes[1, 0].legend(fontsize=10, loc='best')
axes[1, 0].grid(True, alpha=0.3, linestyle='--')

# График 4: Топ-10 наиболее вероятных токенов для примера
top_10_probs = sorted(all_probs.items(), key=lambda x: x[1], reverse=True)[:10]
top_10_words = [idx_to_word.get(idx, f'UNK_{idx}') for idx, _ in top_10_probs]
top_10_values = [prob for _, prob in top_10_probs]

axes[1, 1].barh(range(len(top_10_words)), top_10_values, color='#F18F01', alpha=0.8, edgecolor='black')
axes[1, 1].set_yticks(range(len(top_10_words)))
axes[1, 1].set_yticklabels(top_10_words, fontsize=9)
axes[1, 1].set_xlabel('Вероятность', fontsize=12, fontweight='bold')
axes[1, 1].set_title('Топ-10 наиболее вероятных токенов\nдля заданного контекста', fontsize=14, fontweight='bold')
axes[1, 1].grid(True, alpha=0.3, linestyle='--', axis='x')
axes[1, 1].invert_yaxis()

plt.tight_layout()
plt.savefig('token_prediction_analysis_pytorch.png', dpi=300, bbox_inches='tight')
print(f"\nГрафики сохранены в token_prediction_analysis_pytorch.png")

# Сохранение детальных результатов
detailed_results = pd.DataFrame({
    'Метрика': [
        'Вероятность Pr(x) - Формула (1)',
        'Вероятность Pr(x) - Формула (2)',
        'Логарифм вероятности - Формула (2)',
        'Разница между формулами (1) и (2)',
        'Количество предложений',
        'Размер словаря',
        'Длина последовательности',
        'Количество сгенерированных токенов',
        'Количество расшифрованных предложений',
        'Количество обнаруженных ошибок',
        'Устройство вычислений'
    ],
    'Значение': [
        f'{prob_1:.10e}',
        f'{prob_2:.10e}',
        f'{log_prob_2:.10f}',
        f'{abs(prob_1 - prob_2):.10e}',
        f'{len(selected_sentences)}',
        f'{len(word_to_idx)}',
        f'{len(tokenized_sequence)}',
        f'{len(generated_tokens)}',
        f'{len(decoded_sentences)}',
        f'{len(text_analysis["ошибки"])}',
        str(device)
    ]
})

detailed_results.to_csv('token_prediction_detailed_results_pytorch.csv', index=False, encoding='utf-8-sig')
print(f"Детальные результаты сохранены в token_prediction_detailed_results_pytorch.csv")

# Сохранение расшифрованных предложений
sentences_df = pd.DataFrame({
    'Номер': list(range(1, len(decoded_sentences) + 1)),
    'Предложение': decoded_sentences,
    'Длина_слов': [len(s.split()) for s in decoded_sentences]
})

sentences_df.to_csv('decoded_sentences_pytorch.csv', index=False, encoding='utf-8-sig')
print(f"Расшифрованные предложения сохранены в decoded_sentences_pytorch.csv")

print(f"\n" + "="*100)
print("АНАЛИЗ ЗАВЕРШЕН")
print("="*100)
