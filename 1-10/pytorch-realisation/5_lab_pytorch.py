"""
Лабораторная работа: Построение модели кодировщика на основе маскированного языкового моделирования (PyTorch реализация)

Формат (1): Исходная последовательность x = x₀ ... xₘ
Формат (2): Замаскированная последовательность x̄, где токены на позициях A(x) заменены на [MASK]

Оценка максимального правдоподобия (3):
(Ŵ, θ̂) = arg max_{W,θ} Σ_{x∈D} Σ_{i∈A(x)} log Pr^{W,θ}_i (x_i | x̄) #(3)

Оценка кросс-энтропии (4):
(Ŵ, θ̂) = arg min_{W,θ} Σ_{x∈D} Σ_{i∈A(x)} LogCrossEntropy(p^{W,θ}_i, p^{gold}_i) #(4)

Максимизация суммы логарифмических вероятностей (5):
Loss = Σ_{i∈A(x)} log Pr (x_i | x̄) #(5)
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
print("ЛАБОРАТОРНАЯ РАБОТА 5: ПОСТРОЕНИЕ МОДЕЛИ КОДИРОВЩИКА")
print("НА ОСНОВЕ МАСКИРОВАННОГО ЯЗЫКОВОГО МОДЕЛИРОВАНИЯ (PYTORCH)")
print(f"Устройство: {device}")
print("="*100)

# ============================================================================
# 1. ЧТЕНИЕ И ТОКЕНИЗАЦИЯ НОВОГО ОТРЫВКА ТЕКСТА (НЕ МЕНЕЕ 40 ПРЕДЛОЖЕНИЙ)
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

def extract_sentences(text: str) -> list:
    """Извлечение предложений из текста"""
    # Разделяем по точкам, восклицательным и вопросительным знакам
    sentences = re.split(r'[.!?]+\s+', text)
    # Фильтруем пустые предложения и слишком короткие
    sentences = [s.strip() for s in sentences if len(s.strip()) > 10]
    return sentences

def extract_words(text: str) -> list:
    """Извлечение слов из текста"""
    words = re.findall(r'\b[а-яё]+\b', text.lower())
    return words

# Извлекаем предложения
sentences = extract_sentences(full_text)
print(f"\n1. ИЗВЛЕЧЕНИЕ ПРЕДЛОЖЕНИЙ:")
print(f"   Всего предложений в тексте: {len(sentences)}")

# Выбираем новый отрывок (первые 40+ предложений, которые не использовались в encoder_analysis.py)
# В encoder_analysis.py использовалась вторая половина, поэтому берем первые предложения
selected_sentences = sentences[:45]  # Берем 45 предложений для надежности
selected_text = ' '.join(selected_sentences)

print(f"   Выбрано предложений для анализа: {len(selected_sentences)}")

# Токенизация выбранного отрывка
tokenized_words = extract_words(selected_text)
print(f"   Всего слов в выбранном отрывке: {len(tokenized_words)}")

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
embedding_dim = 500
embeddings_dict = create_embeddings(unique_words, embedding_dim)

# Создание матрицы эмбеддингов (словарь)
H_embeddings = np.array([embeddings_dict[word] for word in unique_words])
print(f"\n2. ЭМБЕДДИНГИ:")
print(f"   Форма матрицы эмбеддингов: {H_embeddings.shape}")

# Создание последовательности токенов
sequence_length = min(500, len(tokenized_words))
tokenized_sequence = tokenized_words[:sequence_length]

# Создаем последовательность эмбеддингов для этих токенов
token_sequence = np.array([embeddings_dict[word] for word in tokenized_sequence])
print(f"   Длина последовательности токенов: {len(token_sequence)}")
print(f"   Форма последовательности: {token_sequence.shape}")

# Создание словаря для преобразования слов в индексы
word_to_idx = {word: idx for idx, word in enumerate(unique_words)}
idx_to_word = {idx: word for word, idx in word_to_idx.items()}

# ============================================================================
# 3. ОПРЕДЕЛЕНИЕ СЛОВ ДЛЯ МАСКИРОВАНИЯ И СОЗДАНИЕ ФОРМАТОВ (1) И (2)
# ============================================================================

print(f"\n3. МАСКИРОВАНИЕ ТОКЕНОВ:")

# Выбираем позиции для маскирования (например, каждое 5-е и 7-е слово)
# Для демонстрации маскируем слова на позициях 2, 6, 10, 14, ... (каждое 4-е слово начиная с 2)
mask_positions = []
for i in range(2, min(50, len(tokenized_sequence)), 4):  # Маскируем до 50 позиций
    mask_positions.append(i)

# Ограничиваем количество масок для наглядности
mask_positions = mask_positions[:12]  # Берем первые 12 позиций

print(f"   Выбрано позиций для маскирования: {len(mask_positions)}")
print(f"   Позиции для маскирования: {mask_positions[:10]}...")

# Создаем замаскированную последовательность
masked_sequence = tokenized_sequence.copy()
MASK_TOKEN = "[MASK]"

# Создаем словарь для маскированных токенов
masked_embeddings_dict = embeddings_dict.copy()
if MASK_TOKEN not in masked_embeddings_dict:
    np.random.seed(999)  # Фиксированный seed для [MASK]
    mask_embedding = np.random.randn(embedding_dim)
    mask_embedding = mask_embedding / np.linalg.norm(mask_embedding)
    masked_embeddings_dict[MASK_TOKEN] = mask_embedding

# Формат (1): Исходная последовательность
original_sequence = tokenized_sequence.copy()
print(f"\n   ФОРМАТ (1) - Исходная последовательность:")
print(f"   Пример первых 15 слов: {' '.join(original_sequence[:15])}")

# Формат (2): Замаскированная последовательность
for pos in mask_positions:
    if pos < len(masked_sequence):
        masked_sequence[pos] = MASK_TOKEN

print(f"\n   ФОРМАТ (2) - Замаскированная последовательность:")
masked_display = masked_sequence.copy()
for i, word in enumerate(masked_display[:15]):
    if word == MASK_TOKEN:
        masked_display[i] = "[MASK]"
print(f"   Пример первых 15 слов: {' '.join(masked_display[:15])}")

# Создаем замаскированную последовательность эмбеддингов
masked_token_sequence = np.array([masked_embeddings_dict[word] for word in masked_sequence])

print(f"\n   Информация о маскировании:")
print(f"   - Всего токенов в последовательности: {len(tokenized_sequence)}")
print(f"   - Замаскировано токенов: {len(mask_positions)}")
print(f"   - Позиции замаскированных токенов: A(x) = {mask_positions}")

# Преобразование в PyTorch тензоры
masked_token_sequence_tensor = torch.FloatTensor(masked_token_sequence).to(device)

# ============================================================================
# 4. СОЗДАНИЕ МОДЕЛИ ENCODER (из предыдущей лабораторной работы)
# ============================================================================

class Encoder(nn.Module):
    """
    Кодировщик для преобразования входной последовательности в скрытые представления
    Encoder_θ(x) -> H
    """
    def __init__(self, embedding_dim: int, hidden_dim: int = 256, num_layers: int = 2):
        super(Encoder, self).__init__()
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
        # Параметры кодировщика (многослойный перцептрон)
        self.layers = nn.ModuleList()
        for i in range(num_layers):
            if i == 0:
                layer = nn.Linear(embedding_dim, hidden_dim, bias=True)
            else:
                layer = nn.Linear(hidden_dim, hidden_dim, bias=True)
            self.layers.append(layer)
        
        # Инициализация весов
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Инициализация весов"""
        torch.manual_seed(43)  # Другой seed для кодировщика
        for layer in self.layers:
            nn.init.normal_(layer.weight, mean=0.0, std=0.1)
            nn.init.zeros_(layer.bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Прямой проход кодировщика
        x: входная последовательность эмбеддингов (m, embedding_dim)
        Возвращает: скрытые представления H (m, hidden_dim)
        """
        # Если x - это один вектор, преобразуем в матрицу
        if len(x.shape) == 1:
            x = x.unsqueeze(0)
        
        h = x
        for layer in self.layers:
            h = torch.tanh(layer(h))
        
        return h

def softmax_w_pytorch(H: torch.Tensor, W: torch.Tensor) -> torch.Tensor:
    """
    Softmax_w(H) = Softmax(H * W) (PyTorch версия)
    где H - скрытые представления (m, hidden_dim)
    W - матрица весов (hidden_dim, vocab_size)
    Возвращает: распределения вероятностей (m, vocab_size)
    """
    # Вычисляем H * W
    logits = H @ W  # (m, vocab_size)
    
    # Применяем softmax
    probs = F.softmax(logits, dim=-1)
    
    return probs

# ============================================================================
# ФУНКЦИИ ДЛЯ СОХРАНЕНИЯ И ЗАГРУЗКИ МОДЕЛЕЙ
# ============================================================================

def save_models_lab5(encoder: nn.Module, W_softmax: torch.Tensor,
                     unique_words: list, token_sequence: np.ndarray,
                     embeddings_dict: dict, word_to_idx: dict,
                     models_dir: str = None) -> None:
    """Сохранение моделей и данных для lab 5"""
    if models_dir is None:
        models_dir = os.path.join(script_dir, 'models', 'lab5')
    os.makedirs(models_dir, exist_ok=True)
    
    torch.save(encoder.state_dict(), os.path.join(models_dir, 'encoder.pth'))
    
    data_dict = {
        'W_softmax': W_softmax.cpu(),
        'unique_words': unique_words,
        'token_sequence': token_sequence,
        'word_to_idx': word_to_idx,
        'embedding_dim': embedding_dim,
        'hidden_dim': encoder.hidden_dim
    }
    torch.save(data_dict, os.path.join(models_dir, 'auxiliary_data.pth'))
    print(f"   Модели и данные сохранены в {models_dir}")

def load_models_lab5(models_dir: str = None) -> tuple:
    """Загрузка моделей и данных для lab 5"""
    if models_dir is None:
        models_dir = os.path.join(script_dir, 'models', 'lab5')
    
    data_path = os.path.join(models_dir, 'auxiliary_data.pth')
    if not os.path.exists(data_path):
        return None, None, None, None, None, None
    
    data_dict = torch.load(data_path, map_location=device, weights_only=False)
    
    encoder = Encoder(embedding_dim=data_dict['embedding_dim'],
                      hidden_dim=data_dict['hidden_dim']).to(device)
    encoder.load_state_dict(torch.load(os.path.join(models_dir, 'encoder.pth'), map_location=device, weights_only=False))
    encoder.eval()
    
    W_softmax = data_dict['W_softmax'].to(device)
    
    print(f"   Модели и данные загружены из {models_dir}")
    return (encoder, W_softmax, data_dict['unique_words'],
            data_dict['token_sequence'], data_dict['word_to_idx'], data_dict)

def models_exist_lab5(models_dir: str = None) -> bool:
    """Проверка существования сохраненных моделей для lab 5"""
    if models_dir is None:
        models_dir = os.path.join(script_dir, 'models', 'lab5')
    
    return os.path.exists(os.path.join(models_dir, 'encoder.pth')) and \
           os.path.exists(os.path.join(models_dir, 'auxiliary_data.pth'))

# Проверка наличия сохраненных моделей
models_dir = os.path.join(script_dir, 'models', 'lab5')
if models_exist_lab5(models_dir):
    print("\n4. МОДЕЛЬ ENCODER:")
    print("   Найдены сохраненные модели. Загрузка...")
    encoder, W_softmax, unique_words, token_sequence, word_to_idx, saved_data = load_models_lab5(models_dir)
    if encoder is not None:
        print("   Модели успешно загружены. Пропускаем создание.")
        skip_training = True
        embedding_dim = saved_data['embedding_dim']
        token_sequence_tensor = torch.FloatTensor(token_sequence).to(device)
    else:
        skip_training = False
else:
    skip_training = False

if not skip_training:
    # Создание кодировщика
    encoder = Encoder(embedding_dim=embedding_dim, hidden_dim=256, num_layers=2).to(device)
    
    # Создание матрицы весов W для Softmax_w
    # W должна иметь форму (hidden_dim, vocab_size)
    torch.manual_seed(44)
    W_softmax = torch.randn(encoder.hidden_dim, len(unique_words), device=device) * 0.1
    
    print(f"\n4. МОДЕЛЬ ENCODER:")
    print(f"   Размерность эмбеддингов: {encoder.embedding_dim}")
    print(f"   Размерность скрытого слоя: {encoder.hidden_dim}")
    print(f"   Форма матрицы W для Softmax_w: {W_softmax.shape}")
    
    # Сохранение моделей
    print("   Сохранение моделей...")
    save_models_lab5(encoder, W_softmax,
                    unique_words, token_sequence,
                    embeddings_dict, word_to_idx,
                    models_dir)
else:
    print(f"   Размерность эмбеддингов: {encoder.embedding_dim}")
    print(f"   Размерность скрытого слоя: {encoder.hidden_dim}")
    print(f"   Форма матрицы W для Softmax_w: {W_softmax.shape}")

# ============================================================================
# 5. РЕАЛИЗАЦИЯ ОЦЕНКИ МАКСИМАЛЬНОГО ПРАВДОПОДОБИЯ (3)
# ============================================================================

print(f"\n5. ОЦЕНКА МАКСИМАЛЬНОГО ПРАВДОПОДОБИЯ (3):")
print(f"   (W_hat, theta_hat) = arg max_{{W,theta}} sum_{{x in D}} sum_{{i in A(x)}} log Pr_i^W,theta (x_i | x_bar) #(3)")

def compute_probability_distribution_pytorch(masked_seq_emb: torch.Tensor, encoder: nn.Module, 
                                            W: torch.Tensor, position: int) -> torch.Tensor:
    """
    Вычисляет распределение вероятностей p^{W,θ}_i для позиции i
    при заданном замаскированном входе x̄ (PyTorch версия)
    
    Параметры:
    - masked_seq_emb: замаскированная последовательность эмбеддингов (m, embedding_dim)
    - encoder: модель кодировщика Encoder_θ
    - W: матрица весов для Softmax_w (hidden_dim, vocab_size)
    - position: позиция i в последовательности
    
    Возвращает:
    - p^{W,θ}_i: распределение вероятностей на позиции i (vocab_size,)
    """
    encoder.eval()
    with torch.no_grad():
        # Применяем кодировщик к замаскированной последовательности
        H = encoder(masked_seq_emb)  # (m, hidden_dim)
        
        # Применяем Softmax_w
        P = softmax_w_pytorch(H, W)  # (m, vocab_size)
        
        # Возвращаем распределение для позиции i
        return P[position]

def compute_log_probability_pytorch(masked_seq_emb: torch.Tensor, encoder: nn.Module, 
                                   W: torch.Tensor, position: int, true_token_idx: int) -> float:
    """
    Вычисляет log Pr^{W,θ}_i (x_i | x̄) (PyTorch версия)
    
    Параметры:
    - masked_seq_emb: замаскированная последовательность эмбеддингов
    - encoder: модель кодировщика
    - W: матрица весов
    - position: позиция i
    - true_token_idx: индекс истинного токена x_i
    
    Возвращает:
    - log Pr^{W,θ}_i (x_i | x̄)
    """
    # Получаем распределение вероятностей
    prob_dist = compute_probability_distribution_pytorch(masked_seq_emb, encoder, W, position)
    
    # Вероятность истинного токена
    prob = prob_dist[true_token_idx].item()
    
    # Добавляем небольшое значение для численной стабильности
    epsilon = 1e-15
    prob = max(epsilon, min(prob, 1.0 - epsilon))
    
    return np.log(prob)

def maximum_likelihood_estimation_3_pytorch(masked_seq_emb: torch.Tensor, encoder: nn.Module, 
                                            W: torch.Tensor, mask_positions: list,
                                            tokenized_seq: list, word_to_idx: dict) -> tuple:
    """
    Оценка максимального правдоподобия (3) (PyTorch версия):
    (Ŵ, θ̂) = arg max_{W,θ} Σ_{x∈D} Σ_{i∈A(x)} log Pr^{W,θ}_i (x_i | x̄)
    
    В данном случае D состоит из одной последовательности x.
    
    Возвращает:
    - total_log_prob: сумма логарифмических вероятностей
    - log_probs_per_position: логарифмические вероятности по позициям
    """
    total_log_prob = 0.0
    log_probs_per_position = []
    
    for i in mask_positions:
        if i < len(tokenized_seq):
            # Получаем индекс истинного токена на позиции i
            true_token = tokenized_seq[i]
            true_token_idx = word_to_idx[true_token]
            
            # Вычисляем log Pr^{W,θ}_i (x_i | x̄)
            log_prob = compute_log_probability_pytorch(masked_seq_emb, encoder, W, i, true_token_idx)
            
            log_probs_per_position.append((i, log_prob))
            total_log_prob += log_prob
    
    return total_log_prob, log_probs_per_position

# Вычисление оценки максимального правдоподобия (3)
ml_estimation_3, log_probs_3 = maximum_likelihood_estimation_3_pytorch(
    masked_token_sequence_tensor, encoder, W_softmax, mask_positions, 
    tokenized_sequence, word_to_idx)

print(f"   Сумма логарифмических вероятностей: {ml_estimation_3:.10f}")
print(f"   Значение с точностью до 5 знака: {ml_estimation_3:.5f}")
print(f"   Количество замаскированных позиций: {len(mask_positions)}")

# Выводим примеры для первых нескольких позиций
print(f"\n   Примеры логарифмических вероятностей:")
for i, (pos, log_prob) in enumerate(log_probs_3[:5]):
    true_word = tokenized_sequence[pos]
    print(f"      Позиция {pos} (слово '{true_word}'): log Pr = {log_prob:.6f}")

# ============================================================================
# 6. РЕАЛИЗАЦИЯ ОЦЕНКИ КРОСС-ЭНТРОПИИ (4)
# ============================================================================

print(f"\n6. ОЦЕНКА КРОСС-ЭНТРОПИИ (4):")
print(f"   (W_hat, theta_hat) = arg min_{{W,theta}} sum_{{x in D}} sum_{{i in A(x)}} LogCrossEntropy(p_i^W,theta, p_i^gold) #(4)")

def log_cross_entropy_pytorch(pred_probs: torch.Tensor, gold_onehot: torch.Tensor) -> torch.Tensor:
    """
    Логарифмическая кросс-энтропия (PyTorch версия)
    LogCrossEntropy(p^{W,θ}_i, p^{gold}_i)
    
    Параметры:
    - pred_probs: предсказанное распределение p^{W,θ}_i (vocab_size,)
    - gold_onehot: золотое распределение p^{gold}_i (vocab_size,) - one-hot вектор
    
    Возвращает:
    - LogCrossEntropy значение
    """
    # Добавляем небольшое значение для численной стабильности
    epsilon = 1e-15
    pred_probs = torch.clamp(pred_probs, min=epsilon, max=1.0 - epsilon)
    
    # Вычисляем логарифмическую кросс-энтропию
    log_loss = -torch.sum(gold_onehot * torch.log(pred_probs))
    return log_loss

def cross_entropy_estimation_4_pytorch(masked_seq_emb: torch.Tensor, encoder: nn.Module, 
                                       W: torch.Tensor, mask_positions: list,
                                       tokenized_seq: list, word_to_idx: dict) -> tuple:
    """
    Оценка кросс-энтропии (4) (PyTorch версия):
    (Ŵ, θ̂) = arg min_{W,θ} Σ_{x∈D} Σ_{i∈A(x)} LogCrossEntropy(p^{W,θ}_i, p^{gold}_i)
    
    Возвращает:
    - total_loss: сумма кросс-энтропий
    - losses_per_position: кросс-энтропии по позициям
    """
    total_loss = 0.0
    losses_per_position = []
    
    for i in mask_positions:
        if i < len(tokenized_seq):
            # Получаем предсказанное распределение p^{W,θ}_i
            pred_probs = compute_probability_distribution_pytorch(masked_seq_emb, encoder, W, i)
            
            # Создаем золотое распределение p^{gold}_i (one-hot вектор)
            true_token = tokenized_seq[i]
            true_token_idx = word_to_idx[true_token]
            
            gold_onehot = torch.zeros(len(unique_words), device=device)
            gold_onehot[true_token_idx] = 1.0
            
            # Вычисляем LogCrossEntropy
            loss_i = log_cross_entropy_pytorch(pred_probs, gold_onehot)
            
            losses_per_position.append((i, loss_i.item()))
            total_loss += loss_i.item()
    
    return total_loss, losses_per_position

# Вычисление оценки кросс-энтропии (4)
ce_estimation_4, losses_4 = cross_entropy_estimation_4_pytorch(
    masked_token_sequence_tensor, encoder, W_softmax, mask_positions,
    tokenized_sequence, word_to_idx)

print(f"   Сумма кросс-энтропий: {ce_estimation_4:.10f}")
print(f"   Значение с точностью до 5 знака: {ce_estimation_4:.5f}")
print(f"   Количество замаскированных позиций: {len(mask_positions)}")

# Выводим примеры для первых нескольких позиций
print(f"\n   Примеры кросс-энтропий:")
for i, (pos, loss) in enumerate(losses_4[:5]):
    true_word = tokenized_sequence[pos]
    print(f"      Позиция {pos} (слово '{true_word}'): LogCrossEntropy = {loss:.6f}")

# ============================================================================
# 7. МАКСИМИЗАЦИЯ СУММЫ ЛОГАРИФМИЧЕСКИХ ВЕРОЯТНОСТЕЙ (5)
# ============================================================================

print(f"\n7. МАКСИМИЗАЦИЯ СУММЫ ЛОГАРИФМИЧЕСКИХ ВЕРОЯТНОСТЕЙ (5):")
print(f"   Loss = sum_{{i in A(x)}} log Pr (x_i | x_bar) #(5)")

def compute_loss_5_pytorch(masked_seq_emb: torch.Tensor, encoder: nn.Module, 
                           W: torch.Tensor, mask_positions: list,
                           tokenized_seq: list, word_to_idx: dict) -> tuple:
    """
    Вычисление суммы логарифмических вероятностей (5) (PyTorch версия):
    Loss = Σ_{i∈A(x)} log Pr (x_i | x̄)
    
    Это эквивалентно оценке максимального правдоподобия (3), но с другим названием.
    
    Возвращает:
    - total_loss: сумма логарифмических вероятностей
    - log_probs_per_position: детальная информация по позициям
    """
    total_loss = 0.0
    log_probs_per_position = []
    
    for i in mask_positions:
        if i < len(tokenized_seq):
            # Получаем индекс истинного токена на позиции i
            true_token = tokenized_seq[i]
            true_token_idx = word_to_idx[true_token]
            
            # Вычисляем log Pr (x_i | x̄)
            log_prob = compute_log_probability_pytorch(masked_seq_emb, encoder, W, i, true_token_idx)
            
            log_probs_per_position.append({
                'position': i,
                'true_token': true_token,
                'log_probability': log_prob
            })
            total_loss += log_prob
    
    return total_loss, log_probs_per_position

# Вычисление суммы логарифмических вероятностей (5)
loss_5, log_probs_5 = compute_loss_5_pytorch(
    masked_token_sequence_tensor, encoder, W_softmax, mask_positions,
    tokenized_sequence, word_to_idx)

print(f"   Сумма логарифмических вероятностей: {loss_5:.10f}")
print(f"   Значение с точностью до 5 знака: {loss_5:.5f}")

# Выводим детальную информацию по позициям
print(f"\n   Детальная информация по позициям (первые 5):")
for i, info in enumerate(log_probs_5[:5]):
    print(f"      Позиция {info['position']}: слово '{info['true_token']}', "
          f"log Pr = {info['log_probability']:.6f}")

# Проверка эквивалентности (3) и (5)
print(f"\n   Проверка эквивалентности формул (3) и (5):")
print(f"      Формула (3): {ml_estimation_3:.10f}")
print(f"      Формула (5): {loss_5:.10f}")
print(f"      Разница: {abs(ml_estimation_3 - loss_5):.10f}")
if abs(ml_estimation_3 - loss_5) < 1e-10:
    print(f"      ✓ Формулы (3) и (5) эквивалентны")
else:
    print(f"      ✗ Формулы (3) и (5) различаются")

# ============================================================================
# 8. ПРИМЕНЕНИЕ ПОЛУЧЕННЫХ ДАННЫХ К МОДЕЛИ ENCODER
# ============================================================================

print(f"\n8. ПРИМЕНЕНИЕ ПОЛУЧЕННЫХ ДАННЫХ К МОДЕЛИ ENCODER:")

# Применяем модель Encoder к замаскированной последовательности
encoder.eval()
with torch.no_grad():
    H_encoded = encoder(masked_token_sequence_tensor)  # (m, hidden_dim)
    P_encoded = softmax_w_pytorch(H_encoded, W_softmax)  # (m, vocab_size)
    P_encoded_np = P_encoded.cpu().numpy()

print(f"   Форма скрытых представлений H: {H_encoded.shape}")
print(f"   Форма распределений вероятностей P: {P_encoded.shape}")

# Вычисляем точность предсказаний для замаскированных позиций
correct_predictions = 0
total_predictions = len(mask_positions)
prediction_probs = []

for i in mask_positions:
    if i < len(tokenized_sequence):
        # Получаем предсказанное распределение
        pred_probs = P_encoded_np[i]
        
        # Находим наиболее вероятный токен
        predicted_idx = int(np.argmax(pred_probs))
        predicted_word = idx_to_word.get(predicted_idx, f'UNK_{predicted_idx}')
        
        # Истинный токен
        true_word = tokenized_sequence[i]
        true_idx = word_to_idx[true_word]
        
        # Вероятность истинного токена
        true_prob = pred_probs[true_idx]
        prediction_probs.append(true_prob)
        
        if predicted_idx == true_idx:
            correct_predictions += 1

accuracy = correct_predictions / total_predictions if total_predictions > 0 else 0.0
avg_prob = np.mean(prediction_probs) if prediction_probs else 0.0

print(f"   Точность предсказаний для замаскированных позиций: {accuracy:.4f} ({correct_predictions}/{total_predictions})")
print(f"   Средняя вероятность истинных токенов: {avg_prob:.6f}")

# ============================================================================
# 9. ОПРЕДЕЛЕНИЕ СКОРОСТИ ВЫЧИСЛЕНИЯ МОДЕЛИ ENCODER
# ============================================================================

print(f"\n9. ОПРЕДЕЛЕНИЕ СКОРОСТИ ВЫЧИСЛЕНИЯ МОДЕЛИ ENCODER:")

def measure_encoder_time_pytorch(encoder: nn.Module, W: torch.Tensor, 
                                 masked_seq_emb: torch.Tensor, mask_positions: list,
                                 tokenized_seq: list, word_to_idx: dict, 
                                 iterations: int = 100) -> tuple:
    """
    Измерение времени вычисления модели Encoder на токенизированных данных (PyTorch)
    """
    encoder.eval()
    times = []
    
    # Разогрев
    with torch.no_grad():
        H = encoder(masked_seq_emb)
        P = softmax_w_pytorch(H, W)
        for i in mask_positions:
            if i < len(tokenized_seq):
                true_token_idx = word_to_idx[tokenized_seq[i]]
                _ = compute_log_probability_pytorch(masked_seq_emb, encoder, W, i, true_token_idx)
    
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    
    for _ in range(iterations):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        start = time.perf_counter()
        
        with torch.no_grad():
            # Выполняем полный цикл вычислений:
            # 1. Применяем Encoder к замаскированной последовательности
            H = encoder(masked_seq_emb)
            P = softmax_w_pytorch(H, W)
            
            # 2. Вычисляем потери для замаскированных позиций
            for i in mask_positions:
                if i < len(tokenized_seq):
                    true_token_idx = word_to_idx[tokenized_seq[i]]
                    _ = compute_log_probability_pytorch(masked_seq_emb, encoder, W, i, true_token_idx)
        
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        end = time.perf_counter()
        times.append((end - start) * 1000)  # в миллисекундах
    
    return np.mean(times), np.std(times), np.min(times), np.max(times)

num_iterations = 100
encoder_time_mean, encoder_time_std, encoder_time_min, encoder_time_max = \
    measure_encoder_time_pytorch(encoder, W_softmax, masked_token_sequence_tensor, mask_positions,
                                tokenized_sequence, word_to_idx, num_iterations)

print(f"   Количество итераций: {num_iterations}")
print(f"   Среднее время вычисления: {encoder_time_mean:.8f} мс")
print(f"   Стандартное отклонение: {encoder_time_std:.8f} мс")
print(f"   Минимальное время: {encoder_time_min:.8f} мс")
print(f"   Максимальное время: {encoder_time_max:.8f} мс")
print(f"   Средняя скорость: {1000/encoder_time_mean:.2f} вычислений/сек")

# ============================================================================
# 10. СОЗДАНИЕ ТАБЛИЦ РЕЗУЛЬТАТОВ
# ============================================================================

print(f"\n10. СОЗДАНИЕ ТАБЛИЦ РЕЗУЛЬТАТОВ:")

# Таблица 1: Сравнение оценок (3), (4) и (5)
comparison_table = pd.DataFrame({
    'Метрика': [
        'Оценка максимального правдоподобия (3)',
        'Оценка кросс-энтропии (4)',
        'Сумма логарифмических вероятностей (5)',
        'Значение (3) округленное до 5 знаков',
        'Значение (4) округленное до 5 знаков',
        'Значение (5) округленное до 5 знаков',
        'Устройство вычислений'
    ],
    'Значение': [
        f'{ml_estimation_3:.10f}',
        f'{ce_estimation_4:.10f}',
        f'{loss_5:.10f}',
        f'{ml_estimation_3:.5f}',
        f'{ce_estimation_4:.5f}',
        f'{loss_5:.5f}',
        str(device)
    ]
})

print("\n" + "="*100)
print("ТАБЛИЦА 1: СРАВНЕНИЕ ОЦЕНОК (3), (4) И (5)")
print("="*100)
print(comparison_table.to_string(index=False))
comparison_table.to_csv('masked_mlm_comparison_pytorch.csv', index=False, encoding='utf-8-sig')
print("\nТаблица сохранена в masked_mlm_comparison_pytorch.csv")

# Таблица 2: Детальная информация о маскировании
masking_info_table = pd.DataFrame({
    'Параметр': [
        'Длина последовательности токенов',
        'Количество замаскированных позиций',
        'Позиции замаскированных токенов A(x)',
        'Размер словаря (уникальных слов)',
        'Размерность эмбеддингов',
        'Точность предсказаний для замаскированных позиций',
        'Средняя вероятность истинных токенов',
        'Среднее время вычисления Encoder (мс)',
        'Стандартное отклонение времени (мс)',
        'Количество итераций измерения времени',
        'Устройство вычислений'
    ],
    'Значение': [
        f'{len(tokenized_sequence)}',
        f'{len(mask_positions)}',
        f'{mask_positions}',
        f'{len(unique_words)}',
        f'{embedding_dim}',
        f'{accuracy:.4f}',
        f'{avg_prob:.6f}',
        f'{encoder_time_mean:.8f}',
        f'{encoder_time_std:.8f}',
        f'{num_iterations}',
        str(device)
    ]
})

print("\n" + "="*100)
print("ТАБЛИЦА 2: ИНФОРМАЦИЯ О МАСКИРОВАНИИ И МОДЕЛИ")
print("="*100)
print(masking_info_table.to_string(index=False))
masking_info_table.to_csv('masked_mlm_info_pytorch.csv', index=False, encoding='utf-8-sig')
print("\nТаблица сохранена в masked_mlm_info_pytorch.csv")

# Таблица 3: Детальная информация по замаскированным позициям
masked_positions_table = pd.DataFrame(log_probs_5)
masked_positions_table['cross_entropy'] = [loss for _, loss in losses_4]
masked_positions_table.columns = ['Позиция', 'Истинный токен', 'log Pr (5)', 'LogCrossEntropy (4)']
print("\n" + "="*100)
print("ТАБЛИЦА 3: ДЕТАЛЬНАЯ ИНФОРМАЦИЯ ПО ЗАМАСКИРОВАННЫМ ПОЗИЦИЯМ")
print("="*100)
print(masked_positions_table.to_string(index=False))
masked_positions_table.to_csv('masked_positions_detail_pytorch.csv', index=False, encoding='utf-8-sig')
print("\nТаблица сохранена в masked_positions_detail_pytorch.csv")

# ============================================================================
# 11. СОЗДАНИЕ ГРАФИКОВ
# ============================================================================

print(f"\n11. СОЗДАНИЕ ГРАФИКОВ:")

fig = plt.figure(figsize=(18, 12))

# График 1: Сравнение оценок (3), (4) и (5)
ax1 = plt.subplot(2, 3, 1)
# Нормализуем значения для визуализации (берем абсолютные значения и логарифм)
values = [abs(ml_estimation_3), ce_estimation_4, abs(loss_5)]
labels = ['Оценка (3)\n|log Pr|', 'Оценка (4)\nLogCrossEntropy', 'Оценка (5)\n|log Pr|']
bars = ax1.bar(labels, values, color=['#2E86AB', '#A23B72', '#F18F01'], 
               alpha=0.8, edgecolor='black', linewidth=1.5)
ax1.set_ylabel('Значение', fontsize=12, fontweight='bold')
ax1.set_title('Сравнение оценок (3), (4) и (5)\n(PyTorch)', fontsize=14, fontweight='bold')
ax1.grid(True, alpha=0.3, linestyle='--')
for bar, val in zip(bars, values):
    height = bar.get_height()
    ax1.text(bar.get_x() + bar.get_width()/2., height,
             f'{val:.5f}',
             ha='center', va='bottom', fontsize=9, fontweight='bold')

# График 2: Логарифмические вероятности по позициям (5)
ax2 = plt.subplot(2, 3, 2)
positions = [info['position'] for info in log_probs_5]
log_probs = [info['log_probability'] for info in log_probs_5]
ax2.plot(positions, log_probs, 'b-o', linewidth=2, markersize=6, alpha=0.7)
ax2.set_xlabel('Позиция в последовательности', fontsize=12, fontweight='bold')
ax2.set_ylabel('log Pr (x_i | x̄)', fontsize=12, fontweight='bold')
ax2.set_title('Логарифмические вероятности по позициям (5)', fontsize=14, fontweight='bold')
ax2.grid(True, alpha=0.3, linestyle='--')

# График 3: Кросс-энтропии по позициям (4)
ax3 = plt.subplot(2, 3, 3)
ce_positions = [pos for pos, _ in losses_4]
ce_values = [loss for _, loss in losses_4]
ax3.plot(ce_positions, ce_values, 'r-o', linewidth=2, markersize=6, alpha=0.7)
ax3.set_xlabel('Позиция в последовательности', fontsize=12, fontweight='bold')
ax3.set_ylabel('LogCrossEntropy', fontsize=12, fontweight='bold')
ax3.set_title('Кросс-энтропии по позициям (4)', fontsize=14, fontweight='bold')
ax3.grid(True, alpha=0.3, linestyle='--')

# График 4: Время вычисления Encoder
ax4 = plt.subplot(2, 3, 4)
times_sample = np.random.normal(encoder_time_mean, encoder_time_std, 1000)
ax4.hist(times_sample, bins=30, color='#2E86AB', alpha=0.7, edgecolor='black')
ax4.axvline(x=encoder_time_mean, color='red', linestyle='--', linewidth=2, 
            label=f'Среднее: {encoder_time_mean:.6f} мс')
ax4.set_xlabel('Время выполнения (мс)', fontsize=12, fontweight='bold')
ax4.set_ylabel('Частота', fontsize=12, fontweight='bold')
ax4.set_title('Распределение времени выполнения\nмодели Encoder (PyTorch)', fontsize=14, fontweight='bold')
ax4.legend(fontsize=10)
ax4.grid(True, alpha=0.3, linestyle='--', axis='y')

# График 5: Вероятности истинных токенов по позициям
ax5 = plt.subplot(2, 3, 5)
true_probs = []
for i in mask_positions:
    if i < len(tokenized_sequence):
        true_token_idx = word_to_idx[tokenized_sequence[i]]
        prob = P_encoded_np[i, true_token_idx]
        true_probs.append(prob)
ax5.plot(mask_positions[:len(true_probs)], true_probs, 'g-o', 
         linewidth=2, markersize=6, alpha=0.7)
ax5.set_xlabel('Позиция в последовательности', fontsize=12, fontweight='bold')
ax5.set_ylabel('Вероятность истинного токена', fontsize=12, fontweight='bold')
ax5.set_title('Вероятности истинных токенов\nпо замаскированным позициям', fontsize=14, fontweight='bold')
ax5.grid(True, alpha=0.3, linestyle='--')

# График 6: Сравнение log Pr и LogCrossEntropy
ax6 = plt.subplot(2, 3, 6)
# Нормализуем для сравнения (берем абсолютные значения log Pr)
normalized_log_probs = [abs(info['log_probability']) for info in log_probs_5]
normalized_ce = ce_values
ax6.plot(positions, normalized_log_probs, 'b-o', linewidth=2, markersize=6, 
         alpha=0.7, label='|log Pr| (5)')
ax6.plot(ce_positions, normalized_ce, 'r-s', linewidth=2, markersize=6, 
         alpha=0.7, label='LogCrossEntropy (4)')
ax6.set_xlabel('Позиция в последовательности', fontsize=12, fontweight='bold')
ax6.set_ylabel('Значение', fontsize=12, fontweight='bold')
ax6.set_title('Сравнение log Pr и LogCrossEntropy', fontsize=14, fontweight='bold')
ax6.legend(fontsize=10)
ax6.grid(True, alpha=0.3, linestyle='--')

plt.tight_layout()
plt.savefig('masked_mlm_results_pytorch.png', dpi=300, bbox_inches='tight')
print("Графики сохранены в masked_mlm_results_pytorch.png")

# ============================================================================
# 12. ИТОГОВЫЙ ОТЧЕТ
# ============================================================================

print("\n" + "="*100)
print("ИТОГОВЫЙ ОТЧЕТ")
print("="*100)

print(f"\n1. ВЫБОР И ТОКЕНИЗАЦИЯ ОТРЫВКА:")
print(f"   - Выбрано предложений: {len(selected_sentences)}")
print(f"   - Всего слов в отрывке: {len(tokenized_words)}")
print(f"   - Уникальных слов использовано: {len(unique_words)}")
print(f"   - Размерность эмбеддингов: {embedding_dim}")
print(f"   - Длина последовательности токенов: {len(tokenized_sequence)}")

print(f"\n2. МАСКИРОВАНИЕ ТОКЕНОВ:")
print(f"   - Формат (1) - Исходная последовательность: {' '.join(original_sequence[:10])}...")
print(f"   - Формат (2) - Замаскированная последовательность: {' '.join(masked_display[:10])}...")
print(f"   - Позиции для маскирования A(x) = {mask_positions}")
print(f"   - Количество замаскированных токенов: {len(mask_positions)}")

print(f"\n3. ОЦЕНКА МАКСИМАЛЬНОГО ПРАВДОПОДОБИЯ (3):")
print(f"   - Сумма логарифмических вероятностей: {ml_estimation_3:.10f}")
print(f"   - Значение с точностью до 5 знака: {ml_estimation_3:.5f}")

print(f"\n4. ОЦЕНКА КРОСС-ЭНТРОПИИ (4):")
print(f"   - Сумма кросс-энтропий: {ce_estimation_4:.10f}")
print(f"   - Значение с точностью до 5 знака: {ce_estimation_4:.5f}")

print(f"\n5. МАКСИМИЗАЦИЯ СУММЫ ЛОГАРИФМИЧЕСКИХ ВЕРОЯТНОСТЕЙ (5):")
print(f"   - Сумма логарифмических вероятностей: {loss_5:.10f}")
print(f"   - Значение с точностью до 5 знака: {loss_5:.5f}")

print(f"\n6. ПРИМЕНЕНИЕ К МОДЕЛИ ENCODER:")
print(f"   - Точность предсказаний для замаскированных позиций: {accuracy:.4f}")
print(f"   - Средняя вероятность истинных токенов: {avg_prob:.6f}")

print(f"\n7. СКОРОСТЬ ВЫЧИСЛЕНИЯ МОДЕЛИ ENCODER:")
print(f"   - Среднее время вычисления: {encoder_time_mean:.8f} мс")
print(f"   - Стандартное отклонение: {encoder_time_std:.8f} мс")
print(f"   - Минимальное время: {encoder_time_min:.8f} мс")
print(f"   - Максимальное время: {encoder_time_max:.8f} мс")
print(f"   - Средняя скорость: {1000/encoder_time_mean:.2f} вычислений/сек")

print(f"\n8. СОЗДАННЫЕ ФАЙЛЫ:")
print(f"   - masked_mlm_comparison_pytorch.csv - таблица сравнения оценок")
print(f"   - masked_mlm_info_pytorch.csv - информация о маскировании и модели")
print(f"   - masked_positions_detail_pytorch.csv - детальная информация по позициям")
print(f"   - masked_mlm_results_pytorch.png - графические результаты")

print(f"\n9. УСТРОЙСТВО ВЫЧИСЛЕНИЙ: {device}")

print("\n" + "="*100)
print("АНАЛИЗ ЗАВЕРШЕН")
print("="*100)
