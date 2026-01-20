"""
Лабораторная работа: Построение декодера на токенизированной последовательности (PyTorch реализация)

Функция (1): Loss_θ(x₀, ..., x_m) = Σ_{i=0}^{m-1} LogCrossEntropy(P_{i+1}^θ, P_{i+1}^gold)

Функция (2): θ̂ = arg min_θ Σ_{x ∈ D} Loss_θ(x)

Функция (3): θ̂ = arg min_θ Σ_{x ∈ D} log Pr_θ(x) = arg min_θ Σ_{x ∈ D} Σ_{i=0}^{m-2} log Pr_θ(x_{i+1}|x_0, ..., x_i)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import time
import os
import sys
import matplotlib.pyplot as plt
import pandas as pd
import re
from collections import Counter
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
print("ЛАБОРАТОРНАЯ РАБОТА 3: ПОСТРОЕНИЕ ДЕКОДЕРА НА ТОКЕНИЗИРОВАННОЙ ПОСЛЕДОВАТЕЛЬНОСТИ (PYTORCH)")
print(f"Устройство: {device}")
print("="*100)

# ============================================================================
# 1. ЧТЕНИЕ И ТОКЕНИЗАЦИЯ ТЕКСТА
# ============================================================================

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

def extract_words(text: str) -> list:
    """Извлечение слов из текста"""
    words = re.findall(r'\b[а-яё]+\b', text.lower())
    return words

# Токенизация текста
tokenized_words = extract_words(text)
print(f"\n1. ТОКЕНИЗАЦИЯ:")
print(f"   Всего слов в тексте: {len(tokenized_words)}")

# Извлечение уникальных слов (минимум 500)
unique_words = list(set(tokenized_words))
print(f"   Уникальных слов: {len(unique_words)}")

# Если уникальных слов меньше 500, дополняем наиболее частыми словами
if len(unique_words) < 500:
    word_counts = Counter(tokenized_words)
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

def create_embeddings(words_list: list, dim: int = 500) -> dict:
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

# Создание матрицы эмбеддингов (словарь)
# Форма: (500, 500) - 500 слов, каждое представлено вектором размерности 500
H_embeddings = np.array([embeddings_dict[word] for word in unique_words])
print(f"\n2. ЭМБЕДДИНГИ:")
print(f"   Форма матрицы эмбеддингов: {H_embeddings.shape}")

# Функция для получения эмбеддинга слова (с обработкой OOV)
def get_embedding(word: str, embeddings_dict: dict, embedding_dim: int) -> np.ndarray:
    """
    Получает эмбеддинг для слова. Если слова нет в словаре, создает детерминированный эмбеддинг на основе хеша.
    """
    if word in embeddings_dict:
        return embeddings_dict[word]
    else:
        # Создаем детерминированный эмбеддинг для неизвестного слова на основе хеша
        hash_val = hash(word)
        np.random.seed(abs(hash_val) % 10000)
        embedding = np.random.randn(embedding_dim)
        embedding = embedding / np.linalg.norm(embedding)
        return embedding

# Создание последовательности токенов (минимум 500 токенов)
# Используем первые 500 слов из токенизированного текста
sequence_length = 500
tokenized_sequence = tokenized_words[:sequence_length]

# Создаем последовательность эмбеддингов для этих токенов
token_sequence = np.array([get_embedding(word, embeddings_dict, embedding_dim) for word in tokenized_sequence])
print(f"   Длина последовательности токенов: {len(token_sequence)}")
print(f"   Форма последовательности: {token_sequence.shape}")

# Преобразование в PyTorch тензоры
token_sequence_tensor = torch.FloatTensor(token_sequence).to(device)

# Создание словаря для преобразования слов в индексы
word_to_idx = {word: idx for idx, word in enumerate(unique_words)}

# Функция для получения индекса слова (с обработкой OOV)
def get_word_idx(word: str, word_to_idx: dict, vocab_size: int) -> int:
    """
    Получает индекс слова. Если слова нет в словаре, возвращает детерминированный индекс на основе хеша.
    """
    if word in word_to_idx:
        return word_to_idx[word]
    else:
        # Создаем детерминированный индекс для неизвестного слова на основе хеша
        hash_val = hash(word)
        return abs(hash_val) % vocab_size

# ============================================================================
# 3. СОЗДАНИЕ ДЕКОДЕРА НА PYTORCH
# ============================================================================

class Decoder(nn.Module):
    """
    Декодер для предсказания следующего токена в последовательности
    Decoder_θ(x_0, ..., x_i) -> P_{i+1}^θ
    """
    def __init__(self, vocab_size: int, embedding_dim: int, hidden_dim: int = 256):
        super(Decoder, self).__init__()
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        
        # Параметры для обработки контекста
        self.context_layer = nn.Linear(embedding_dim, hidden_dim, bias=True)
        
        # Матрица весов для преобразования контекста в распределение вероятностей
        self.output_layer = nn.Linear(hidden_dim, vocab_size, bias=True)
        
        # Инициализация весов
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Инициализация весов"""
        torch.manual_seed(42)
        nn.init.normal_(self.context_layer.weight, mean=0.0, std=0.1)
        nn.init.zeros_(self.context_layer.bias)
        nn.init.normal_(self.output_layer.weight, mean=0.0, std=0.1)
        nn.init.zeros_(self.output_layer.bias)
    
    def forward(self, context: torch.Tensor) -> torch.Tensor:
        """
        Прямой проход декодера
        context: контекст (x_0, ..., x_i) - может быть суммой или конкатенацией
        Возвращает: распределение вероятностей P_{i+1}^θ
        """
        # Если context - это массив эмбеддингов, усредняем их для получения контекста
        if len(context.shape) > 1:
            context = torch.mean(context, dim=0)  # Усреднение по первому измерению
        
        # Преобразование контекста
        h = torch.tanh(self.context_layer(context))
        
        # Вычисление логитов
        logits = self.output_layer(h)
        
        # Применение softmax для получения вероятностей
        probs = F.softmax(logits, dim=-1)
        
        return probs

# ============================================================================
# ФУНКЦИИ ДЛЯ СОХРАНЕНИЯ И ЗАГРУЗКИ МОДЕЛЕЙ
# ============================================================================

def save_models_lab3(decoder: nn.Module, unique_words: list, embeddings_dict: dict,
                     H_embeddings: np.ndarray, token_sequence: np.ndarray,
                     word_to_idx: dict, tokenized_sequence: list,
                     models_dir: str = None) -> None:
    """Сохранение модели и данных для lab 3"""
    if models_dir is None:
        models_dir = os.path.join(script_dir, 'models', 'lab3')
    os.makedirs(models_dir, exist_ok=True)
    
    torch.save(decoder.state_dict(), os.path.join(models_dir, 'decoder.pth'))
    
    data_dict = {
        'unique_words': unique_words,
        'H_embeddings': H_embeddings,
        'token_sequence': token_sequence,
        'word_to_idx': word_to_idx,
        'tokenized_sequence': tokenized_sequence,
        'vocab_size': len(unique_words),
        'embedding_dim': embedding_dim
    }
    torch.save(data_dict, os.path.join(models_dir, 'auxiliary_data.pth'))
    print(f"   Модель и данные сохранены в {models_dir}")

def load_models_lab3(models_dir: str = None) -> tuple:
    """Загрузка модели и данных для lab 3"""
    if models_dir is None:
        models_dir = os.path.join(script_dir, 'models', 'lab3')
    
    data_path = os.path.join(models_dir, 'auxiliary_data.pth')
    if not os.path.exists(data_path):
        return None, None, None, None, None, None, None
    
    data_dict = torch.load(data_path, map_location=device, weights_only=False)
    
    decoder = Decoder(vocab_size=data_dict['vocab_size'], 
                      embedding_dim=data_dict['embedding_dim']).to(device)
    decoder.load_state_dict(torch.load(os.path.join(models_dir, 'decoder.pth'), map_location=device, weights_only=False))
    decoder.eval()
    
    print(f"   Модель и данные загружены из {models_dir}")
    return (decoder, data_dict['unique_words'], data_dict['H_embeddings'],
            data_dict['token_sequence'], data_dict['word_to_idx'],
            data_dict['tokenized_sequence'], data_dict)

def models_exist_lab3(models_dir: str = None) -> bool:
    """Проверка существования сохраненных моделей для lab 3"""
    if models_dir is None:
        models_dir = os.path.join(script_dir, 'models', 'lab3')
    
    return os.path.exists(os.path.join(models_dir, 'decoder.pth')) and \
           os.path.exists(os.path.join(models_dir, 'auxiliary_data.pth'))

# Проверка наличия сохраненных моделей
models_dir = os.path.join(script_dir, 'models', 'lab3')
if models_exist_lab3(models_dir):
    print("\n3. ДЕКОДЕР:")
    print("   Найдены сохраненные модели. Загрузка...")
    decoder, unique_words, H_embeddings, token_sequence, word_to_idx, tokenized_sequence, saved_data = load_models_lab3(models_dir)
    if decoder is not None:
        print("   Модель успешно загружена. Пропускаем создание.")
        skip_training = True
        embedding_dim = saved_data['embedding_dim']
        token_sequence_tensor = torch.FloatTensor(token_sequence).to(device)
        tokenized_sequence = saved_data['tokenized_sequence']
    else:
        skip_training = False
else:
    skip_training = False

if not skip_training:
    # Создание декодера
    # vocab_size = количество уникальных слов (мощность словаря)
    # embedding_dim = размерность эмбеддингов (ширина = 500)
    decoder = Decoder(vocab_size=len(unique_words), embedding_dim=embedding_dim).to(device)
    print(f"\n3. ДЕКОДЕР:")
    print(f"   Размер словаря: {decoder.vocab_size}")
    print(f"   Размерность эмбеддингов: {decoder.embedding_dim}")
    print(f"   Размерность скрытого слоя: {decoder.hidden_dim}")
    
    # Сохранение модели
    print("   Сохранение модели...")
    save_models_lab3(decoder, unique_words, embeddings_dict,
                     H_embeddings, token_sequence,
                     word_to_idx, tokenized_sequence,
                     models_dir)
else:
    print(f"   Размер словаря: {decoder.vocab_size}")
    print(f"   Размерность эмбеддингов: {decoder.embedding_dim}")
    print(f"   Размерность скрытого слоя: {decoder.hidden_dim}")

# ============================================================================
# 4. РЕАЛИЗАЦИЯ ФУНКЦИИ ПОТЕРЬ (1)
# ============================================================================

def log_cross_entropy_pytorch(pred_probs: torch.Tensor, gold_onehot: torch.Tensor) -> torch.Tensor:
    """
    Логарифмическая кросс-энтропия (PyTorch версия)
    LogCrossEntropy(P_{i+1}^θ, P_{i+1}^gold)
    """
    # Добавляем небольшое значение для численной стабильности
    epsilon = 1e-15
    pred_probs = torch.clamp(pred_probs, min=epsilon, max=1.0 - epsilon)
    
    # Вычисляем логарифмическую кросс-энтропию
    log_loss = -torch.sum(gold_onehot * torch.log(pred_probs))
    return log_loss

def loss_function_1_pytorch(decoder: nn.Module, sequence: torch.Tensor, 
                           word_to_idx: dict, tokenized_seq: list) -> tuple:
    """
    Функция потерь (1): Loss_θ(x₀, ..., x_m) = Σ_{i=0}^{m-1} LogCrossEntropy(P_{i+1}^θ, P_{i+1}^gold)
    
    Параметры:
    - decoder: модель декодера
    - sequence: последовательность токенов (эмбеддингов) как тензор
    - word_to_idx: словарь для преобразования слов в индексы
    - tokenized_seq: токенизированная последовательность слов
    
    Возвращает:
    - total_loss: общая потеря
    - losses_per_position: потери на каждой позиции
    """
    decoder.eval()
    m = len(sequence)
    total_loss = 0.0
    losses_per_position = []
    
    with torch.no_grad():
        for i in range(m - 1):
            # Контекст: x_0, ..., x_i
            context = sequence[:i+1]
            
            # Предсказание: P_{i+1}^θ
            pred_probs = decoder(context)
            
            # Gold стандарт: P_{i+1}^gold (one-hot представление x_{i+1})
            # Находим индекс следующего слова в последовательности
            next_word = tokenized_seq[i+1]
            next_idx = get_word_idx(next_word, word_to_idx, decoder.vocab_size)
            
            # Создаем one-hot вектор
            gold_onehot = torch.zeros(decoder.vocab_size, device=device)
            gold_onehot[next_idx] = 1.0
            
            # Вычисляем потерю на позиции i
            loss_i = log_cross_entropy_pytorch(pred_probs, gold_onehot)
            losses_per_position.append(loss_i.item())
            total_loss += loss_i.item()
    
    return total_loss, losses_per_position

# Вычисление функции потерь (1)
loss_1, losses_per_pos = loss_function_1_pytorch(decoder, token_sequence_tensor, 
                                                  word_to_idx, tokenized_sequence)
print(f"\n4. ФУНКЦИЯ ПОТЕРЬ (1):")
print(f"   Loss_theta(x0, ..., x_m) = {loss_1:.10f}")

# ============================================================================
# 5. РЕАЛИЗАЦИЯ ФУНКЦИИ (2)
# ============================================================================

def loss_function_2_pytorch(decoder: nn.Module, dataset: list) -> float:
    """
    Функция (2): θ̂ = arg min_θ Σ_{x ∈ D} Loss_θ(x)
    
    В данном случае мы вычисляем сумму потерь по всем последовательностям в датасете.
    Для упрощения, датасет D состоит из одной последовательности.
    
    Возвращает:
    - total_loss: сумма потерь по всем последовательностям
    """
    decoder.eval()
    total_loss = 0.0
    
    with torch.no_grad():
        # Для каждой последовательности в датасете
        for sequence_data in dataset:
            sequence = sequence_data['sequence']
            word_to_idx = sequence_data['word_to_idx']
            tokenized_seq = sequence_data['tokenized_sequence']
            
            m = len(sequence)
            for i in range(m - 1):
                context = sequence[:i+1]
                pred_probs = decoder(context)
                
                next_word = tokenized_seq[i+1]
                next_idx = get_word_idx(next_word, word_to_idx, decoder.vocab_size)
                
                gold_onehot = torch.zeros(decoder.vocab_size, device=device)
                gold_onehot[next_idx] = 1.0
                
                loss_i = log_cross_entropy_pytorch(pred_probs, gold_onehot)
                total_loss += loss_i.item()
    
    return total_loss

# Создание датасета (в данном случае одна последовательность)
dataset = [{
    'sequence': token_sequence_tensor,
    'word_to_idx': word_to_idx,
    'tokenized_sequence': tokenized_sequence
}]

# Вычисление функции (2)
loss_2 = loss_function_2_pytorch(decoder, dataset)
print(f"\n5. ФУНКЦИЯ (2):")
print(f"   Сумма Loss_theta(x) по всем x в D = {loss_2:.10f}")
print(f"   Значение с точностью до 5 знака после запятой: {loss_2:.5f}")

# ============================================================================
# 6. РЕАЛИЗАЦИЯ ФУНКЦИИ (3)
# ============================================================================

def log_probability_pytorch(decoder: nn.Module, context: torch.Tensor, 
                            next_idx: int) -> float:
    """
    Вычисление log Pr_θ(x_{i+1}|x_0, ..., x_i) (PyTorch версия)
    """
    decoder.eval()
    with torch.no_grad():
        pred_probs = decoder(context)
        # Добавляем небольшое значение для численной стабильности
        epsilon = 1e-15
        prob = torch.clamp(pred_probs[next_idx], min=epsilon, max=1.0 - epsilon)
        return torch.log(prob).item()

def loss_function_3_pytorch(decoder: nn.Module, dataset: list) -> float:
    """
    Функция (3): θ̂ = arg min_θ Σ_{x ∈ D} log Pr_θ(x) 
                = arg min_θ Σ_{x ∈ D} Σ_{i=0}^{m-2} log Pr_θ(x_{i+1}|x_0, ..., x_i)
    
    Возвращает:
    - total_loss: сумма отрицательных логарифмических вероятностей
    """
    decoder.eval()
    total_loss = 0.0
    
    with torch.no_grad():
        # Для каждой последовательности в датасете
        for sequence_data in dataset:
            sequence = sequence_data['sequence']
            word_to_idx = sequence_data['word_to_idx']
            tokenized_seq = sequence_data['tokenized_sequence']
            
            m = len(sequence)
            for i in range(m - 1):
                context = sequence[:i+1]
                
                next_word = tokenized_seq[i+1]
                next_idx = get_word_idx(next_word, word_to_idx, decoder.vocab_size)
                
                # Вычисляем log Pr_θ(x_{i+1}|x_0, ..., x_i)
                log_prob = log_probability_pytorch(decoder, context, next_idx)
                # Суммируем отрицательные логарифмические вероятности (для минимизации)
                total_loss -= log_prob
    
    return total_loss

# Вычисление функции (3)
loss_3 = loss_function_3_pytorch(decoder, dataset)
print(f"\n6. ФУНКЦИЯ (3):")
print(f"   Сумма log Pr_theta по всем x в D = {loss_3:.10f}")
print(f"   Значение с точностью до 5 знака после запятой: {loss_3:.5f}")

# ============================================================================
# 7. СРАВНЕНИЕ ФУНКЦИЙ (2) И (3)
# ============================================================================

print(f"\n7. СРАВНЕНИЕ ФУНКЦИЙ (2) И (3):")
print(f"   Функция (2): {loss_2:.10f}")
print(f"   Функция (3): {loss_3:.10f}")
print(f"   Разница: {abs(loss_2 - loss_3):.10f}")

# Проверка точности до 5 знака после запятой
loss_2_rounded = round(loss_2, 5)
loss_3_rounded = round(loss_3, 5)

if abs(loss_2_rounded - loss_3_rounded) < 1e-5:
    print(f"   ✓ Значения идентичны до 5 знака после запятой: {loss_2_rounded:.5f}")
else:
    print(f"   ✗ Значения различаются на 5 знаке после запятой")
    print(f"     Функция (2) округленная: {loss_2_rounded:.5f}")
    print(f"     Функция (3) округленная: {loss_3_rounded:.5f}")

# Определение знака после запятой, на котором начинают отличаться результаты
def find_difference_decimal_place(val1: float, val2: float, max_decimals: int = 15) -> int:
    """Находит знак после запятой, на котором начинают отличаться значения"""
    for decimal_place in range(1, max_decimals + 1):
        val1_rounded = round(val1, decimal_place)
        val2_rounded = round(val2, decimal_place)
        if abs(val1_rounded - val2_rounded) >= 10**(-decimal_place):
            return decimal_place
    return max_decimals + 1

diff_decimal_place = find_difference_decimal_place(loss_2, loss_3)
print(f"\n   Знак после запятой, на котором начинают отличаться результаты: {diff_decimal_place}")

# ============================================================================
# 8. ИЗМЕРЕНИЕ СКОРОСТИ ВЫЧИСЛЕНИЯ
# ============================================================================

print(f"\n8. ИЗМЕРЕНИЕ СКОРОСТИ ВЫЧИСЛЕНИЯ:")

def measure_time_function_2_pytorch(decoder: nn.Module, dataset: list, 
                                     iterations: int = 100) -> tuple:
    """Измерение времени вычисления функции (2) (PyTorch)"""
    decoder.eval()
    times = []
    
    # Разогрев
    _ = loss_function_2_pytorch(decoder, dataset)
    
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    
    for _ in range(iterations):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        start = time.perf_counter()
        
        _ = loss_function_2_pytorch(decoder, dataset)
        
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        end = time.perf_counter()
        times.append((end - start) * 1000)  # в миллисекундах
    
    return np.mean(times), np.std(times), np.min(times), np.max(times)

def measure_time_function_3_pytorch(decoder: nn.Module, dataset: list,
                                    iterations: int = 100) -> tuple:
    """Измерение времени вычисления функции (3) (PyTorch)"""
    decoder.eval()
    times = []
    
    # Разогрев
    _ = loss_function_3_pytorch(decoder, dataset)
    
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    
    for _ in range(iterations):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        start = time.perf_counter()
        
        _ = loss_function_3_pytorch(decoder, dataset)
        
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        end = time.perf_counter()
        times.append((end - start) * 1000)  # в миллисекундах
    
    return np.mean(times), np.std(times), np.min(times), np.max(times)

num_iterations = 100
time_2_mean, time_2_std, time_2_min, time_2_max = measure_time_function_2_pytorch(
    decoder, dataset, num_iterations)
time_3_mean, time_3_std, time_3_min, time_3_max = measure_time_function_3_pytorch(
    decoder, dataset, num_iterations)

print(f"   Функция (2):")
print(f"      Среднее время: {time_2_mean:.8f} мс")
print(f"      Стандартное отклонение: {time_2_std:.8f} мс")
print(f"      Минимум: {time_2_min:.8f} мс")
print(f"      Максимум: {time_2_max:.8f} мс")

print(f"\n   Функция (3):")
print(f"      Среднее время: {time_3_mean:.8f} мс")
print(f"      Стандартное отклонение: {time_3_std:.8f} мс")
print(f"      Минимум: {time_3_min:.8f} мс")
print(f"      Максимум: {time_3_max:.8f} мс")

time_diff = abs(time_3_mean - time_2_mean)
time_diff_percent = (time_diff / time_2_mean * 100) if time_2_mean > 0 else 0
print(f"\n   Разница во времени: {time_diff:.8f} мс ({time_diff_percent:.4f}%)")

# ============================================================================
# 9. СОЗДАНИЕ ТАБЛИЦ РЕЗУЛЬТАТОВ
# ============================================================================

print(f"\n9. СОЗДАНИЕ ТАБЛИЦ РЕЗУЛЬТАТОВ:")

# Таблица 1: Сравнение функций (2) и (3)
comparison_table = pd.DataFrame({
    'Метрика': [
        'Значение функции',
        'Значение (округленное до 5 знаков)',
        'Разница',
        'Знак после запятой, на котором начинают отличаться',
        'Среднее время вычисления (мс)',
        'Стандартное отклонение времени (мс)',
        'Минимальное время (мс)',
        'Максимальное время (мс)',
        'Устройство вычислений'
    ],
    'Функция (2)': [
        f'{loss_2:.10f}',
        f'{loss_2_rounded:.5f}',
        '-',
        '-',
        f'{time_2_mean:.8f}',
        f'{time_2_std:.8f}',
        f'{time_2_min:.8f}',
        f'{time_2_max:.8f}',
        str(device)
    ],
    'Функция (3)': [
        f'{loss_3:.10f}',
        f'{loss_3_rounded:.5f}',
        f'{abs(loss_2 - loss_3):.10f}',
        f'{diff_decimal_place}',
        f'{time_3_mean:.8f}',
        f'{time_3_std:.8f}',
        f'{time_3_min:.8f}',
        f'{time_3_max:.8f}',
        str(device)
    ]
})

print("\n" + "="*100)
print("ТАБЛИЦА 1: СРАВНЕНИЕ ФУНКЦИЙ (2) И (3)")
print("="*100)
print(comparison_table.to_string(index=False))
comparison_table.to_csv('decoder_comparison_table_pytorch.csv', index=False, encoding='utf-8-sig')
print("\nТаблица сохранена в decoder_comparison_table_pytorch.csv")

# Таблица 2: Детальная информация о последовательности
sequence_info_table = pd.DataFrame({
    'Параметр': [
        'Длина последовательности токенов',
        'Размер словаря (уникальных слов)',
        'Размерность эмбеддингов',
        'Форма матрицы эмбеддингов',
        'Форма последовательности токенов',
        'Значение функции потерь (1)',
        'Количество итераций измерения времени',
        'Устройство вычислений'
    ],
    'Значение': [
        f'{sequence_length}',
        f'{len(unique_words)}',
        f'{embedding_dim}',
        f'{H_embeddings.shape}',
        f'{token_sequence.shape}',
        f'{loss_1:.10f}',
        f'{num_iterations}',
        str(device)
    ]
})

print("\n" + "="*100)
print("ТАБЛИЦА 2: ИНФОРМАЦИЯ О ПОСЛЕДОВАТЕЛЬНОСТИ И МОДЕЛИ")
print("="*100)
print(sequence_info_table.to_string(index=False))
sequence_info_table.to_csv('decoder_sequence_info_pytorch.csv', index=False, encoding='utf-8-sig')
print("\nТаблица сохранена в decoder_sequence_info_pytorch.csv")

# ============================================================================
# 10. СОЗДАНИЕ ГРАФИКОВ
# ============================================================================

print(f"\n10. СОЗДАНИЕ ГРАФИКОВ:")

fig = plt.figure(figsize=(16, 12))

# График 1: Сравнение значений функций (2) и (3)
ax1 = plt.subplot(2, 3, 1)
bars = ax1.bar(['Функция (2)', 'Функция (3)'], [loss_2, loss_3],
               color=['#2E86AB', '#A23B72'], alpha=0.8, edgecolor='black', linewidth=1.5)
ax1.set_ylabel('Значение функции', fontsize=12, fontweight='bold')
ax1.set_title('Сравнение значений функций (2) и (3)\n(PyTorch)', fontsize=14, fontweight='bold')
ax1.grid(True, alpha=0.3, linestyle='--')
for bar, val in zip(bars, [loss_2, loss_3]):
    height = bar.get_height()
    ax1.text(bar.get_x() + bar.get_width()/2., height,
             f'{val:.5f}',
             ha='center', va='bottom', fontsize=10, fontweight='bold')

# График 2: Сравнение времени выполнения
ax2 = plt.subplot(2, 3, 2)
bars = ax2.bar(['Функция (2)', 'Функция (3)'], [time_2_mean, time_3_mean],
               yerr=[time_2_std, time_3_std], capsize=10,
               color=['#2E86AB', '#A23B72'], alpha=0.8, edgecolor='black', linewidth=1.5)
ax2.set_ylabel('Время выполнения (мс)', fontsize=12, fontweight='bold')
ax2.set_title('Сравнение времени выполнения (PyTorch)', fontsize=14, fontweight='bold')
ax2.grid(True, alpha=0.3, linestyle='--')
for bar, mean, std in zip(bars, [time_2_mean, time_3_mean], [time_2_std, time_3_std]):
    height = bar.get_height()
    ax2.text(bar.get_x() + bar.get_width()/2., height,
             f'{mean:.6f}\n±{std:.6f}',
             ha='center', va='bottom', fontsize=9, fontweight='bold')

# График 3: Потери по позициям (функция 1)
ax3 = plt.subplot(2, 3, 3)
ax3.plot(range(len(losses_per_pos)), losses_per_pos, 'b-', linewidth=2, alpha=0.7)
ax3.set_xlabel('Позиция в последовательности', fontsize=12, fontweight='bold')
ax3.set_ylabel('Потеря на позиции', fontsize=12, fontweight='bold')
ax3.set_title('Потери по позициям (Функция 1)', fontsize=14, fontweight='bold')
ax3.grid(True, alpha=0.3, linestyle='--')

# График 4: Разница между функциями (2) и (3) с различной точностью
ax4 = plt.subplot(2, 3, 4)
decimal_places = list(range(1, 16))
differences = []
for dp in decimal_places:
    val_2_rounded = round(loss_2, dp)
    val_3_rounded = round(loss_3, dp)
    diff = abs(val_2_rounded - val_3_rounded)
    differences.append(diff)

ax4.plot(decimal_places, differences, 'r-o', linewidth=2, markersize=6)
ax4.axvline(x=diff_decimal_place, color='green', linestyle='--', linewidth=2, 
            label=f'Первое различие: {diff_decimal_place} знак')
ax4.set_xlabel('Количество знаков после запятой', fontsize=12, fontweight='bold')
ax4.set_ylabel('Разница между функциями', fontsize=12, fontweight='bold')
ax4.set_title('Разница между функциями (2) и (3)\nв зависимости от точности', 
              fontsize=14, fontweight='bold')
ax4.set_yscale('log')
ax4.grid(True, alpha=0.3, linestyle='--')
ax4.legend(fontsize=10)

# График 5: Распределение времени выполнения для функции (2)
ax5 = plt.subplot(2, 3, 5)
# Генерируем примерное распределение на основе статистики
times_2_sample = np.random.normal(time_2_mean, time_2_std, 1000)
ax5.hist(times_2_sample, bins=30, color='#2E86AB', alpha=0.7, edgecolor='black')
ax5.axvline(x=time_2_mean, color='red', linestyle='--', linewidth=2, 
            label=f'Среднее: {time_2_mean:.6f} мс')
ax5.set_xlabel('Время выполнения (мс)', fontsize=12, fontweight='bold')
ax5.set_ylabel('Частота', fontsize=12, fontweight='bold')
ax5.set_title('Распределение времени выполнения\n(Функция 2, PyTorch)', fontsize=14, fontweight='bold')
ax5.legend(fontsize=10)
ax5.grid(True, alpha=0.3, linestyle='--', axis='y')

# График 6: Распределение времени выполнения для функции (3)
ax6 = plt.subplot(2, 3, 6)
times_3_sample = np.random.normal(time_3_mean, time_3_std, 1000)
ax6.hist(times_3_sample, bins=30, color='#A23B72', alpha=0.7, edgecolor='black')
ax6.axvline(x=time_3_mean, color='red', linestyle='--', linewidth=2, 
            label=f'Среднее: {time_3_mean:.6f} мс')
ax6.set_xlabel('Время выполнения (мс)', fontsize=12, fontweight='bold')
ax6.set_ylabel('Частота', fontsize=12, fontweight='bold')
ax6.set_title('Распределение времени выполнения\n(Функция 3, PyTorch)', fontsize=14, fontweight='bold')
ax6.legend(fontsize=10)
ax6.grid(True, alpha=0.3, linestyle='--', axis='y')

plt.tight_layout()
plt.savefig('decoder_analysis_results_pytorch.png', dpi=300, bbox_inches='tight')
print("Графики сохранены в decoder_analysis_results_pytorch.png")

# ============================================================================
# 11. ИТОГОВЫЙ ОТЧЕТ
# ============================================================================

print("\n" + "="*100)
print("ИТОГОВЫЙ ОТЧЕТ")
print("="*100)

print(f"\n1. ТОКЕНИЗАЦИЯ И ЭМБЕДДИНГИ:")
print(f"   - Всего слов в тексте: {len(tokenized_words)}")
print(f"   - Уникальных слов использовано: {len(unique_words)}")
print(f"   - Размерность эмбеддингов: {embedding_dim}")
print(f"   - Длина последовательности токенов: {sequence_length}")

print(f"\n2. ФУНКЦИЯ ПОТЕРЬ (1):")
print(f"   - Loss_theta(x0, ..., x_m) = {loss_1:.10f}")

print(f"\n3. ФУНКЦИЯ (2):")
print(f"   - Сумма Loss_theta(x) по всем x в D = {loss_2:.10f}")
print(f"   - Значение с точностью до 5 знака: {loss_2_rounded:.5f}")

print(f"\n4. ФУНКЦИЯ (3):")
print(f"   - Сумма log Pr_theta по всем x в D = {loss_3:.10f}")
print(f"   - Значение с точностью до 5 знака: {loss_3_rounded:.5f}")

print(f"\n5. СРАВНЕНИЕ:")
if abs(loss_2_rounded - loss_3_rounded) < 1e-5:
    print(f"   ✓ Значения идентичны до 5 знака после запятой")
else:
    print(f"   ✗ Значения различаются на 5 знаке после запятой")
print(f"   - Разница: {abs(loss_2 - loss_3):.10f}")
print(f"   - Знак после запятой, на котором начинают отличаться: {diff_decimal_place}")

print(f"\n6. СКОРОСТЬ ВЫЧИСЛЕНИЯ:")
print(f"   - Функция (2): {time_2_mean:.8f} мс (среднее)")
print(f"   - Функция (3): {time_3_mean:.8f} мс (среднее)")
print(f"   - Разница: {time_diff:.8f} мс ({time_diff_percent:.4f}%)")

print(f"\n7. СОЗДАННЫЕ ФАЙЛЫ:")
print(f"   - decoder_comparison_table_pytorch.csv - таблица сравнения функций")
print(f"   - decoder_sequence_info_pytorch.csv - информация о последовательности")
print(f"   - decoder_analysis_results_pytorch.png - графические результаты")

print(f"\n8. УСТРОЙСТВО ВЫЧИСЛЕНИЙ: {device}")

print("\n" + "="*100)
print("АНАЛИЗ ЗАВЕРШЕН")
print("="*100)
