"""
Лабораторная работа: Построение формулы самовнимания для языковой модели (PyTorch реализация)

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

import torch
import torch.nn as nn
import torch.nn.functional as F
import os
import sys
import matplotlib.pyplot as plt
import pandas as pd
import re
from collections import Counter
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
print("ЛАБОРАТОРНАЯ РАБОТА 9: ПОСТРОЕНИЕ ФОРМУЛЫ САМОВНИМАНИЯ (PYTORCH)")
print("ДЛЯ ЯЗЫКОВОЙ МОДЕЛИ")
print(f"Устройство: {device}")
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
pos_embeddings = create_positional_embeddings(len(tokenized_sequence), config.EMBEDDING_DIM)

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

# Создание последовательности эмбеддингов
# eᵢ = токен-эмбеддинг xᵢ + позиционный эмбеддинг i
token_embeddings = np.array([get_embedding(word, embeddings_dict, config.EMBEDDING_DIM) for word in tokenized_sequence])
sequence_embeddings = token_embeddings + pos_embeddings[:len(tokenized_sequence)]

print(f"\n   Эмбеддинги:")
print(f"   Форма токен-эмбеддингов: {token_embeddings.shape}")
print(f"   Форма позиционных эмбеддингов: {pos_embeddings[:len(tokenized_sequence)].shape}")
print(f"   Форма последовательности эмбеддингов: {sequence_embeddings.shape}")
print(f"   (m = {sequence_embeddings.shape[0]}, d = {sequence_embeddings.shape[1]})")

# Преобразование в PyTorch тензоры
sequence_embeddings_tensor = torch.FloatTensor(sequence_embeddings).to(device)

# ============================================================================
# 3. ПОСТРОЕНИЕ РАСПРЕДЕЛЕНИЯ СОГЛАСНО ФОРМУЛЕ (1) НА PYTORCH
# ============================================================================

class LanguageModel(nn.Module):
    """
    Языковая модель для вычисления распределения вероятностей (PyTorch версия)
    """
    def __init__(self, vocab_size: int, embedding_dim: int, hidden_dim: int = config.HIDDEN_DIM):
        super(LanguageModel, self).__init__()
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        
        # Параметры для обработки контекста
        self.context_layer = nn.Linear(embedding_dim, hidden_dim, bias=True)
        
        # Параметры для предсказания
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
    
    def compute_distribution(self, context_embeddings: torch.Tensor) -> torch.Tensor:
        """
        Вычисляет распределение вероятностей Pr(* | x₀, ..., xᵢ₋₁)
        
        Формула (1): Pr(* | x₀, ..., xᵢ₋₁)
        
        Args:
            context_embeddings: Эмбеддинги контекста (n, embedding_dim)
            
        Returns:
            Распределение вероятностей (vocab_size,)
        """
        self.eval()
        with torch.no_grad():
            # Усредняем эмбеддинги контекста
            if len(context_embeddings.shape) > 1:
                context = torch.mean(context_embeddings, dim=0)
            else:
                context = context_embeddings
            
            # Преобразование контекста
            h = torch.tanh(self.context_layer(context))
            
            # Вычисление логитов
            logits = self.output_layer(h)
            
            # Применение softmax для получения вероятностей
            probs = F.softmax(logits, dim=-1)
            
            return probs

# Создание модели
# ============================================================================
# ФУНКЦИИ ДЛЯ СОХРАНЕНИЯ И ЗАГРУЗКИ МОДЕЛЕЙ
# ============================================================================

def save_models_lab9(model: nn.Module, unique_words: list, embeddings_dict: dict,
                     word_to_idx: dict, models_dir: str = None) -> None:
    """Сохранение модели и данных для lab 9"""
    if models_dir is None:
        models_dir = os.path.join(script_dir, 'models', 'lab9')
    os.makedirs(models_dir, exist_ok=True)
    
    torch.save(model.state_dict(), os.path.join(models_dir, 'model.pth'))
    
    data_dict = {
        'unique_words': unique_words,
        'word_to_idx': word_to_idx,
        'vocab_size': len(unique_words),
        'embedding_dim': config.EMBEDDING_DIM,
        'hidden_dim': config.HIDDEN_DIM
    }
    torch.save(data_dict, os.path.join(models_dir, 'auxiliary_data.pth'))
    print(f"   Модель и данные сохранены в {models_dir}")

def load_models_lab9(models_dir: str = None) -> tuple:
    """Загрузка модели и данных для lab 9"""
    if models_dir is None:
        models_dir = os.path.join(script_dir, 'models', 'lab9')
    
    data_path = os.path.join(models_dir, 'auxiliary_data.pth')
    if not os.path.exists(data_path):
        return None, None, None, None
    
    data_dict = torch.load(data_path, map_location=device, weights_only=False)
    
    model = LanguageModel(data_dict['vocab_size'], data_dict['embedding_dim'], 
                          data_dict['hidden_dim']).to(device)
    model.load_state_dict(torch.load(os.path.join(models_dir, 'model.pth'), map_location=device, weights_only=False))
    model.eval()
    
    print(f"   Модель и данные загружены из {models_dir}")
    return model, data_dict['unique_words'], data_dict['word_to_idx'], data_dict

def models_exist_lab9(models_dir: str = None) -> bool:
    """Проверка существования сохраненных моделей для lab 9"""
    if models_dir is None:
        models_dir = os.path.join(script_dir, 'models', 'lab9')
    
    return os.path.exists(os.path.join(models_dir, 'model.pth')) and \
           os.path.exists(os.path.join(models_dir, 'auxiliary_data.pth'))

# Проверка наличия сохраненных моделей
models_dir = os.path.join(script_dir, 'models', 'lab9')
if models_exist_lab9(models_dir):
    print("\nНайдены сохраненные модели. Загрузка...")
    model, unique_words, word_to_idx, saved_data = load_models_lab9(models_dir)
    if model is not None:
        print("Модель успешно загружена. Пропускаем создание.")
        skip_training = True
    else:
        skip_training = False
else:
    skip_training = False

if not skip_training:
    model = LanguageModel(len(unique_words), config.EMBEDDING_DIM, config.HIDDEN_DIM).to(device)
    
    # Сохранение модели
    print("Сохранение модели...")
    save_models_lab9(model, unique_words, embeddings_dict, word_to_idx, models_dir)

# Вычисление распределений для каждой позиции
distributions = []
for i in range(len(tokenized_sequence)):
    # Контекст: e₀, ..., e_{i-1}
    if i == 0:
        # Для первого токена контекст пустой (или только x₀)
        context = sequence_embeddings_tensor[0:1]
    else:
        context = sequence_embeddings_tensor[:i]
    
    # Вычисляем распределение Pr(* | x₀, ..., xᵢ₋₁)
    dist = model.compute_distribution(context)
    distributions.append(dist)

print(f"\n3. ФОРМУЛА (1) - РАСПРЕДЕЛЕНИЕ ВЕРОЯТНОСТЕЙ:")
print(f"   Pr(* | x₀, ..., xᵢ₋₁) #(1)")
print(f"   Вычислено распределений: {len(distributions)}")
print(f"   Пример распределения для позиции 0:")
dist_0_np = distributions[0].cpu().numpy()
print(f"     Форма: {dist_0_np.shape}")
print(f"     Сумма вероятностей: {np.sum(dist_0_np):.6f}")
print(f"     Максимальная вероятность: {np.max(dist_0_np):.6f}")
print(f"     Токен с максимальной вероятностью: '{idx_to_word[np.argmax(dist_0_np)]}'")

# ============================================================================
# 4. ПОСТРОЕНИЕ ВЫРАЖЕНИЯ МАКСИМИЗАЦИИ ПРАВДОПОДОБИЯ (2)
# ============================================================================

def compute_log_likelihood_pytorch(
    tokenized_sequence: List[str],
    sequence_embeddings: torch.Tensor,
    model: nn.Module,
    word_to_idx: Dict[str, int]
) -> Tuple[float, List[float]]:
    """
    Вычисляет логарифм правдоподобия согласно формуле (2) (PyTorch версия)
    
    Формула (2): Σ (from i=1 to m) log Pr(xᵢ | x₀, ..., xᵢ₋₁)
    
    Args:
        tokenized_sequence: Токенизированная последовательность
        sequence_embeddings: Эмбеддинги последовательности (тензор) (m, d)
        model: Языковая модель
        word_to_idx: Словарь для преобразования слов в индексы
        
    Returns:
        Кортеж (общий логарифм правдоподобия, список логарифмов по позициям)
    """
    model.eval()
    total_log_likelihood = 0.0
    log_likelihoods = []
    
    with torch.no_grad():
        # Начинаем с i=1 (первый токен x₀ не учитывается в сумме)
        for i in range(1, len(tokenized_sequence)):
            # Контекст: e₀, ..., e_{i-1}
            context = sequence_embeddings[:i]
            
            # Вычисляем распределение Pr(* | x₀, ..., xᵢ₋₁)
            dist = model.compute_distribution(context)
            
            # Получаем индекс истинного токена xᵢ
            token_idx = int(word_to_idx.get(tokenized_sequence[i], 0))
            
            # Вероятность истинного токена
            token_prob = dist[token_idx].item()
            
            # Логарифм вероятности (используем PyTorch для численной стабильности)
            token_prob_tensor = torch.tensor(token_prob, dtype=torch.float32)
            log_prob = torch.log(token_prob_tensor + config.EPSILON).item()
            
            log_likelihoods.append(log_prob)
            total_log_likelihood += log_prob
    
    return total_log_likelihood, log_likelihoods

# Вычисление логарифма правдоподобия
total_log_likelihood, log_likelihoods = compute_log_likelihood_pytorch(
    tokenized_sequence, sequence_embeddings_tensor, model, word_to_idx
)

print(f"\n4. ФОРМУЛА (2) - МАКСИМИЗАЦИЯ ЛОГАРИФМА ПРАВДОПОДОБИЯ:")
print(f"   Σ (from i=1 to m) log Pr(xᵢ | x₀, ..., xᵢ₋₁) #(2)")
print(f"   Общий логарифм правдоподобия: {total_log_likelihood:.6f}")
print(f"   Количество слагаемых: {len(log_likelihoods)}")
print(f"   Средний логарифм правдоподобия: {np.mean(log_likelihoods):.6f}")
print(f"   Минимальный логарифм: {np.min(log_likelihoods):.6f}")
print(f"   Максимальный логарифм: {np.max(log_likelihoods):.6f}")

# ============================================================================
# 5. РЕАЛИЗАЦИЯ ФОРМУЛ (3) И (4) - НОРМАЛИЗАЦИЯ НА PYTORCH
# ============================================================================

class FeedForwardNetwork(nn.Module):
    """
    Feed-Forward Network (FFN) (PyTorch версия)
    """
    def __init__(self, embedding_dim: int, hidden_dim: int = config.HIDDEN_DIM):
        super(FeedForwardNetwork, self).__init__()
        self.layer1 = nn.Linear(embedding_dim, hidden_dim, bias=True)
        self.layer2 = nn.Linear(hidden_dim, embedding_dim, bias=True)
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Инициализация весов"""
        torch.manual_seed(44)
        nn.init.normal_(self.layer1.weight, mean=0.0, std=0.1)
        nn.init.zeros_(self.layer1.bias)
        nn.init.normal_(self.layer2.weight, mean=0.0, std=0.1)
        nn.init.zeros_(self.layer2.bias)
    
    def forward(self, input_data: torch.Tensor) -> torch.Tensor:
        """
        Args:
            input_data: Входная матрица (m, d)
            
        Returns:
            Выходная матрица (m, d)
        """
        # Первый слой
        h = torch.tanh(self.layer1(input_data))
        
        # Второй слой
        output = self.layer2(h)
        
        return output

def post_normalization_pytorch(input_data: torch.Tensor, F_func: nn.Module) -> torch.Tensor:
    """
    Формула (3): Постнормализация (PyTorch версия)
    output = LNorm(F(input) + input)
    
    Args:
        input_data: Входная матрица (m, d)
        F_func: Функция под-слоя (nn.Module)
        
    Returns:
        Выходная матрица (m, d)
    """
    F_func.eval()
    with torch.no_grad():
        # F(input) + input
        F_output = F_func(input_data)
        residual = F_output + input_data
        
        # LNorm(...) - используем nn.LayerNorm
        layer_norm = nn.LayerNorm(input_data.shape[-1], eps=config.EPSILON).to(device)
        output = layer_norm(residual)
    
    return output

def pre_normalization_pytorch(input_data: torch.Tensor, F_func: nn.Module) -> torch.Tensor:
    """
    Формула (4): Предварительная нормализация (PyTorch версия)
    output = LNorm(F(input)) + input
    
    Args:
        input_data: Входная матрица (m, d)
        F_func: Функция под-слоя (nn.Module)
        
    Returns:
        Выходная матрица (m, d)
    """
    F_func.eval()
    with torch.no_grad():
        # LNorm(F(input))
        F_output = F_func(input_data)
        layer_norm = nn.LayerNorm(input_data.shape[-1], eps=config.EPSILON).to(device)
        normalized = layer_norm(F_output)
        
        # ... + input
        output = normalized + input_data
    
    return output

# Создание FFN
ffn = FeedForwardNetwork(config.EMBEDDING_DIM, config.HIDDEN_DIM).to(device)

# Применение нормализации
if USE_PRE_NORMALIZATION:
    normalized_output = pre_normalization_pytorch(sequence_embeddings_tensor, ffn)
    normalization_formula = "Формула (4): output = LNorm(F(input)) + input"
else:
    normalized_output = post_normalization_pytorch(sequence_embeddings_tensor, ffn)
    normalization_formula = "Формула (3): output = LNorm(F(input) + input)"

normalized_output_np = normalized_output.cpu().numpy()
sequence_embeddings_np = sequence_embeddings_tensor.cpu().numpy()

print(f"\n5. НОРМАЛИЗАЦИЯ:")
print(f"   {normalization_formula}")
print(f"   Форма входной матрицы: {sequence_embeddings_np.shape} (m × d)")
print(f"   Форма выходной матрицы: {normalized_output_np.shape} (m × d)")
print(f"   Среднее значение входной матрицы: {np.mean(sequence_embeddings_np):.6f}")
print(f"   Среднее значение выходной матрицы: {np.mean(normalized_output_np):.6f}")

# ============================================================================
# 6. РЕАЛИЗАЦИЯ ФОРМУЛЫ (5) - САМОВНИМАНИЕ QKV НА PYTORCH
# ============================================================================

def scaled_dot_product_attention_pytorch(
    Q: torch.Tensor,
    K: torch.Tensor,
    V: torch.Tensor,
    mask: Optional[torch.Tensor] = None
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Формула (5): Самовнимание QKV (PyTorch версия)
    Att_qkv (Q, K, V) = Softmax ( (QK^T / sqrt(d)) + Mask ) V
    
    Args:
        Q: Матрица запросов (m, d)
        K: Матрица ключей (m, d)
        V: Матрица значений (m, d)
        mask: Маска внимания (m, m) или None
        
    Returns:
        Кортеж (выходная матрица внимания, веса внимания)
    """
    m, d = Q.shape
    
    # QK^T / sqrt(d)
    scores = (Q @ K.T) / np.sqrt(d)
    
    # Добавляем маску, если она есть
    if mask is not None:
        scores = scores + mask
    
    # Softmax
    attention_weights = F.softmax(scores, dim=-1)
    
    # Умножаем на V
    output = attention_weights @ V
    
    return output, attention_weights

def create_causal_mask_pytorch(m: int, device: torch.device) -> torch.Tensor:
    """
    Создает каузальную маску для предотвращения внимания к будущим токенам (PyTorch версия)
    
    Args:
        m: Длина последовательности
        device: Устройство для тензора
        
    Returns:
        Маска (m, m), где -inf для будущих позиций, 0 для прошлых и текущей
    """
    mask = torch.triu(torch.ones((m, m), device=device) * float('-inf'), diagonal=1)
    return mask

# Создание матриц Q, K, V из эмбеддингов
class QKVProjection(nn.Module):
    """
    Проекции для создания Q, K, V из эмбеддингов
    """
    def __init__(self, embedding_dim: int, d_model: int = config.EMBEDDING_DIM):
        super(QKVProjection, self).__init__()
        self.W_q = nn.Linear(embedding_dim, d_model, bias=False)
        self.W_k = nn.Linear(embedding_dim, d_model, bias=False)
        self.W_v = nn.Linear(embedding_dim, d_model, bias=False)
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Инициализация весов"""
        torch.manual_seed(45)
        nn.init.normal_(self.W_q.weight, mean=0.0, std=0.1)
        nn.init.normal_(self.W_k.weight, mean=0.0, std=0.1)
        nn.init.normal_(self.W_v.weight, mean=0.0, std=0.1)
    
    def forward(self, embeddings: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Создает матрицы Q, K, V из эмбеддингов
        
        Args:
            embeddings: Эмбеддинги последовательности (m, d)
            
        Returns:
            Кортеж (Q, K, V) - все матрицы формы (m, d)
        """
        Q = self.W_q(embeddings)
        K = self.W_k(embeddings)
        V = self.W_v(embeddings)
        return Q, K, V

# Создание Q, K, V
qkv_projection = QKVProjection(config.EMBEDDING_DIM, config.EMBEDDING_DIM).to(device)
qkv_projection.eval()
with torch.no_grad():
    Q, K, V = qkv_projection(sequence_embeddings_tensor)

print(f"\n6. ФОРМУЛА (5) - САМОВНИМАНИЕ QKV:")
print(f"   Att_qkv (Q, K, V) = Softmax ( (QK^T / sqrt(d)) + Mask ) V #(5)")
print(f"   Форма Q: {Q.shape} (m × d)")
print(f"   Форма K: {K.shape} (m × d)")
print(f"   Форма V: {V.shape} (V.shape) (m × d)")
print(f"   где m = {Q.shape[0]}, d = {Q.shape[1]}")

# Создание каузальной маски
causal_mask = create_causal_mask_pytorch(len(tokenized_sequence), device)

# Вычисление самовнимания
attention_output, attention_weights = scaled_dot_product_attention_pytorch(Q, K, V, causal_mask)

attention_output_np = attention_output.cpu().numpy()
attention_weights_np = attention_weights.cpu().numpy()

print(f"\n   Результаты самовнимания:")
print(f"   Форма выходной матрицы: {attention_output_np.shape} (m × d)")
print(f"   Форма весов внимания: {attention_weights_np.shape} (m × m)")
print(f"   Среднее значение выходной матрицы: {np.mean(attention_output_np):.6f}")
print(f"   Среднее значение весов внимания: {np.mean(attention_weights_np):.6f}")

# ============================================================================
# 7. ИНТЕГРАЦИЯ САМОВНИМАНИЯ С НОРМАЛИЗАЦИЕЙ
# ============================================================================

class SelfAttentionLayer(nn.Module):
    """
    Слой самовнимания с нормализацией (PyTorch версия)
    """
    def __init__(self, embedding_dim: int, use_pre_norm: bool = USE_PRE_NORMALIZATION):
        super(SelfAttentionLayer, self).__init__()
        self.embedding_dim = embedding_dim
        self.use_pre_norm = use_pre_norm
        self.qkv_projection = QKVProjection(embedding_dim, embedding_dim)
        self.layer_norm = nn.LayerNorm(embedding_dim, eps=config.EPSILON)
    
    def forward(self, input_data: torch.Tensor, mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Слой самовнимания с нормализацией
        
        Args:
            input_data: Входная матрица (m, d)
            mask: Маска внимания (опционально)
            
        Returns:
            Кортеж (выходная матрица, веса внимания)
        """
        def F_attention(x):
            """Функция самовнимания для под-слоя"""
            Q, K, V = self.qkv_projection(x)
            output, weights = scaled_dot_product_attention_pytorch(Q, K, V, mask)
            return output
        
        if self.use_pre_norm:
            # Формула (4): output = LNorm(F(input)) + input
            F_output = F_attention(input_data)
            normalized = self.layer_norm(F_output)
            output = normalized + input_data
        else:
            # Формула (3): output = LNorm(F(input) + input)
            F_output = F_attention(input_data)
            residual = F_output + input_data
            output = self.layer_norm(residual)
        
        # Получаем веса внимания для визуализации
        Q, K, V = self.qkv_projection(input_data)
        _, attention_weights = scaled_dot_product_attention_pytorch(Q, K, V, mask)
        
        return output, attention_weights

# Применение слоя самовнимания с нормализацией
self_attention_layer = SelfAttentionLayer(config.EMBEDDING_DIM, USE_PRE_NORMALIZATION).to(device)
self_attention_layer.eval()
with torch.no_grad():
    final_output, final_attention_weights = self_attention_layer(sequence_embeddings_tensor, causal_mask)

final_output_np = final_output.cpu().numpy()
final_attention_weights_np = final_attention_weights.cpu().numpy()

print(f"\n7. ИНТЕГРАЦИЯ САМОВНИМАНИЯ С НОРМАЛИЗАЦИЕЙ:")
print(f"   Используемая архитектура: {'Предварительная нормализация (4)' if USE_PRE_NORMALIZATION else 'Постнормализация (3)'}")
print(f"   Форма входной матрицы: {sequence_embeddings_np.shape}")
print(f"   Форма выходной матрицы: {final_output_np.shape}")
print(f"   Форма весов внимания: {final_attention_weights_np.shape}")

# ============================================================================
# 8. ВИЗУАЛИЗАЦИЯ И АНАЛИЗ
# ============================================================================

# Визуализация весов внимания
fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# График 1: Веса внимания (первые 20x20)
attention_subset = final_attention_weights_np[:20, :20]
im1 = axes[0, 0].imshow(attention_subset, cmap='Blues', aspect='auto')
axes[0, 0].set_title('Веса внимания (первые 20x20 токенов)\n(PyTorch)', fontsize=12, fontweight='bold')
axes[0, 0].set_xlabel('Позиция ключа', fontsize=10)
axes[0, 0].set_ylabel('Позиция запроса', fontsize=10)
plt.colorbar(im1, ax=axes[0, 0])

# График 2: Распределение вероятностей для нескольких позиций
positions_to_show = [0, 5, 10, 15]
for pos in positions_to_show:
    if pos < len(distributions):
        dist_np = distributions[pos].cpu().numpy()
        top_10_indices = np.argsort(dist_np)[-10:][::-1]
        top_10_probs = dist_np[top_10_indices]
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
mean_attention = np.mean(final_attention_weights_np, axis=0)
axes[1, 1].bar(range(len(mean_attention)), mean_attention, alpha=0.7, color='green')
axes[1, 1].set_xlabel('Позиция', fontsize=10)
axes[1, 1].set_ylabel('Средний вес внимания', fontsize=10)
axes[1, 1].set_title('Средние веса внимания по позициям', fontsize=12, fontweight='bold')
axes[1, 1].grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig('self_attention_analysis_pytorch.png', dpi=300, bbox_inches='tight')
print(f"\n8. ВИЗУАЛИЗАЦИЯ:")
print(f"   Графики сохранены в self_attention_analysis_pytorch.png")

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
        'Среднее значение выходной матрицы',
        'Устройство вычислений'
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
        f'{np.mean(final_attention_weights_np):.6f}',
        f'{np.mean(final_output_np):.6f}',
        str(device)
    ]
})

results_df.to_csv('self_attention_results_pytorch.csv', index=False, encoding='utf-8-sig')
print(f"   Результаты сохранены в self_attention_results_pytorch.csv")

# Сохранение распределений вероятностей
distributions_df = pd.DataFrame({
    'Позиция': list(range(len(distributions))),
    'Токен': tokenized_sequence,
    'Вероятность_истинного_токена': [distributions[i][int(word_to_idx.get(tokenized_sequence[i], 0))].item() 
                                      for i in range(len(distributions))],
    'Максимальная_вероятность': [torch.max(distributions[i]).item() for i in range(len(distributions))],
    'Токен_с_макс_вероятностью': [idx_to_word[torch.argmax(distributions[i]).item()] 
                                  for i in range(len(distributions))]
})

distributions_df.to_csv('probability_distributions_pytorch.csv', index=False, encoding='utf-8-sig')
print(f"   Распределения вероятностей сохранены в probability_distributions_pytorch.csv")

# Сохранение логарифмов правдоподобия
log_likelihood_df = pd.DataFrame({
    'Позиция_i': list(range(1, len(log_likelihoods) + 1)),
    'Токен_x_i': tokenized_sequence[1:],
    'log_Pr_x_i': log_likelihoods
})

log_likelihood_df.to_csv('log_likelihoods_pytorch.csv', index=False, encoding='utf-8-sig')
print(f"   Логарифмы правдоподобия сохранены в log_likelihoods_pytorch.csv")

print(f"\n" + "="*100)
print("АНАЛИЗ ЗАВЕРШЕН")
print("="*100)
print(f"\nИтоговые результаты:")
print(f"1. Формула (1): Построено {len(distributions)} распределений Pr(* | x₀, ..., xᵢ₋₁)")
print(f"2. Формула (2): Логарифм правдоподобия = {total_log_likelihood:.6f}")
print(f"3. Формула (3/4): Использована {'предварительная нормализация (4)' if USE_PRE_NORMALIZATION else 'постнормализация (3)'}")
print(f"4. Формула (5): Самовнимание QKV реализовано")
print(f"5. Интеграция: Самовнимание + нормализация применены к последовательности")
print(f"6. Устройство вычислений: {device}")
