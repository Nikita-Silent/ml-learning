"""
Лабораторная работа: Построение модели с перестановками (PyTorch реализация)

Формула (1): Стандартный порядок генерации
Pr(x) = Pr(x₀) * Pr(x₁|x₀) * Pr(x₂|x₀, x₁) * Pr(x₃|x₀, x₁, x₂) * Pr(x₄|x₀, x₁, x₂, x₃)
      = Pr(x₀) * Pr(x₁|e₀) * Pr(x₂|e₀, e₁) * Pr(x₃|e₀, e₁, e₂) * Pr(x₄|e₀, e₁, e₂, e₃) #(1)

Формула (2): Порядок с перестановками
Pr(x) = Pr(x₀) * Pr(x₄|e₀) * Pr(x₂|e₀, e₄) * Pr(x₁|e₀, e₄, e₂) * Pr(x₃|e₀, e₄, e₂, e₁) #(2)

где:
- x - последовательность токенов
- e_i - эмбеддинг токена x_i
- Порядок генерации в (2): x₀ → x₄ → x₂ → x₁ → x₃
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
from typing import List, Tuple, Dict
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
print("ЛАБОРАТОРНАЯ РАБОТА 6: ПОСТРОЕНИЕ МОДЕЛИ С ПЕРЕСТАНОВКАМИ (PYTORCH)")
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
    SEQUENCE_LENGTH = 500
    NUM_ITERATIONS = 1000  # Количество итераций для измерения времени

config = Config()

# ============================================================================
# 1. ВЫБОР И ТОКЕНИЗАЦИЯ НОВОГО ОТРЫВКА ТЕКСТА (НЕ МЕНЕЕ 50 ПРЕДЛОЖЕНИЙ)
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

# Выбираем новый отрывок (не менее 50 предложений)
# Используем среднюю часть текста для нового отрывка
start_idx = len(sentences) // 3
end_idx = start_idx + max(config.MIN_SENTENCES, 60)  # Берем минимум 60 для надежности
selected_sentences = sentences[start_idx:end_idx]
selected_text = ' '.join(selected_sentences)

print(f"   Выбрано предложений для анализа: {len(selected_sentences)}")
print(f"   Первое предложение: {selected_sentences[0][:80]}...")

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
print(f"   Используем {len(unique_words)} уникальных слов для эмбеддингов")

# ============================================================================
# 2. СОЗДАНИЕ ЭМБЕДДИНГОВ И ПОСЛЕДОВАТЕЛЬНОСТИ
# ============================================================================

def create_embeddings(words_list: List[str], dim: int = config.EMBEDDING_DIM) -> Dict[str, np.ndarray]:
    """
    Создает эмбеддинги для списка слов
    Использует детерминированный подход на основе хеша слова
    
    Args:
        words_list: Список слов
        dim: Размерность эмбеддинга
        
    Returns:
        Словарь {слово: эмбеддинг}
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
embeddings_dict = create_embeddings(unique_words, config.EMBEDDING_DIM)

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

# Создание словаря для преобразования слов в индексы
word_to_idx = {word: idx for idx, word in enumerate(unique_words)}
idx_to_word = {idx: word for word, idx in word_to_idx.items()}

# Создание последовательности токенов
sequence_length = min(config.SEQUENCE_LENGTH, len(tokenized_words))
tokenized_sequence = tokenized_words[:sequence_length]

# Создаем последовательность эмбеддингов для этих токенов
token_sequence = np.array([get_embedding(word, embeddings_dict, config.EMBEDDING_DIM) for word in tokenized_sequence])

print(f"\n2. ЭМБЕДДИНГИ И ПОСЛЕДОВАТЕЛЬНОСТЬ:")
print(f"   Размерность эмбеддингов: {config.EMBEDDING_DIM}")
print(f"   Длина последовательности токенов: {len(token_sequence)}")
print(f"   Форма последовательности: {token_sequence.shape}")

# Преобразование в PyTorch тензоры
token_sequence_tensor = torch.FloatTensor(token_sequence).to(device)

# ============================================================================
# 3. РЕАЛИЗАЦИЯ МОДЕЛЕЙ ДЛЯ ФОРМУЛ (1) И (2) НА PYTORCH
# ============================================================================

class LanguageModel(nn.Module):
    """
    Базовая модель языкового моделирования (PyTorch версия)
    """
    def __init__(self, vocab_size: int, embedding_dim: int, hidden_dim: int = 256):
        super(LanguageModel, self).__init__()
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
    
    def compute_context_embedding(self, context_embeddings: torch.Tensor) -> torch.Tensor:
        """
        Вычисляет представление контекста из эмбеддингов
        
        Args:
            context_embeddings: Массив эмбеддингов контекста (n, embedding_dim)
            
        Returns:
            Вектор контекста (embedding_dim,)
        """
        # Усредняем эмбеддинги контекста
        if len(context_embeddings.shape) > 1:
            context = torch.mean(context_embeddings, dim=0)
        else:
            context = context_embeddings
        return context
    
    def predict_next_token(self, context_embeddings: torch.Tensor) -> torch.Tensor:
        """
        Предсказывает распределение вероятностей следующего токена
        
        Args:
            context_embeddings: Эмбеддинги контекста (n, embedding_dim)
            
        Returns:
            Распределение вероятностей (vocab_size,)
        """
        self.eval()
        with torch.no_grad():
            # Вычисляем представление контекста
            context = self.compute_context_embedding(context_embeddings)
            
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

def save_models_lab6(model: nn.Module, unique_words: list, embeddings_dict: dict,
                     word_to_idx: dict, models_dir: str = None) -> None:
    """Сохранение модели и данных для lab 6"""
    if models_dir is None:
        models_dir = os.path.join(script_dir, 'models', 'lab6')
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

def load_models_lab6(models_dir: str = None) -> tuple:
    """Загрузка модели и данных для lab 6"""
    if models_dir is None:
        models_dir = os.path.join(script_dir, 'models', 'lab6')
    
    data_path = os.path.join(models_dir, 'auxiliary_data.pth')
    if not os.path.exists(data_path):
        return None, None, None, None
    
    data_dict = torch.load(data_path, map_location=device, weights_only=False)
    
    model = LanguageModel(
        vocab_size=data_dict['vocab_size'],
        embedding_dim=data_dict['embedding_dim'],
        hidden_dim=data_dict['hidden_dim']
    ).to(device)
    model.load_state_dict(torch.load(os.path.join(models_dir, 'model.pth'), map_location=device, weights_only=False))
    model.eval()
    
    print(f"   Модель и данные загружены из {models_dir}")
    return model, data_dict['unique_words'], data_dict['word_to_idx'], data_dict

def models_exist_lab6(models_dir: str = None) -> bool:
    """Проверка существования сохраненных моделей для lab 6"""
    if models_dir is None:
        models_dir = os.path.join(script_dir, 'models', 'lab6')
    
    return os.path.exists(os.path.join(models_dir, 'model.pth')) and \
           os.path.exists(os.path.join(models_dir, 'auxiliary_data.pth'))

# Проверка наличия сохраненных моделей
models_dir = os.path.join(script_dir, 'models', 'lab6')
if models_exist_lab6(models_dir):
    print("\n3. МОДЕЛЬ ЯЗЫКОВОГО МОДЕЛИРОВАНИЯ:")
    print("   Найдены сохраненные модели. Загрузка...")
    model, unique_words, word_to_idx, saved_data = load_models_lab6(models_dir)
    if model is not None:
        print("   Модель успешно загружена. Пропускаем создание.")
        skip_training = True
    else:
        skip_training = False
else:
    skip_training = False

if not skip_training:
    # Создание модели
    model = LanguageModel(
        vocab_size=len(unique_words),
        embedding_dim=config.EMBEDDING_DIM,
        hidden_dim=config.HIDDEN_DIM
    ).to(device)
    
    print(f"\n3. МОДЕЛЬ ЯЗЫКОВОГО МОДЕЛИРОВАНИЯ:")
    print(f"   Размер словаря: {model.vocab_size}")
    print(f"   Размерность эмбеддингов: {model.embedding_dim}")
    print(f"   Размерность скрытого слоя: {model.hidden_dim}")
    
    # Сохранение модели
    print("   Сохранение модели...")
    save_models_lab6(model, unique_words, embeddings_dict, word_to_idx, models_dir)
else:
    print(f"   Размер словаря: {model.vocab_size}")
    print(f"   Размерность эмбеддингов: {model.embedding_dim}")
    print(f"   Размерность скрытого слоя: {model.hidden_dim}")

# ============================================================================
# 4. РЕАЛИЗАЦИЯ ФОРМУЛЫ (1) - СТАНДАРТНЫЙ ПОРЯДОК
# ============================================================================

def compute_probability_formula_1_pytorch(
    token_sequence: torch.Tensor,
    embeddings_dict: Dict[str, np.ndarray],
    tokenized_sequence: List[str],
    model: nn.Module,
    word_to_idx: Dict[str, int]
) -> Tuple[float, List[float], List[int]]:
    """
    Вычисляет вероятность последовательности по формуле (1) (PyTorch версия)
    Pr(x) = Pr(x₀) * Pr(x₁|e₀) * Pr(x₂|e₀, e₁) * Pr(x₃|e₀, e₁, e₂) * Pr(x₄|e₀, e₁, e₂, e₃)
    
    Порядок генерации: x₀ → x₁ → x₂ → x₃ → x₄
    
    Args:
        token_sequence: Последовательность эмбеддингов токенов (тензор)
        embeddings_dict: Словарь эмбеддингов
        tokenized_sequence: Токенизированная последовательность слов
        model: Модель языкового моделирования
        word_to_idx: Словарь для преобразования слов в индексы
        
    Returns:
        Кортеж (общая вероятность, список вероятностей по позициям, список предсказанных индексов)
    """
    # Создаем специальный токен x₀
    np.random.seed(41)
    x0_embedding = np.random.randn(config.EMBEDDING_DIM)
    x0_embedding = x0_embedding / np.linalg.norm(x0_embedding)
    x0_tensor = torch.FloatTensor(x0_embedding).to(device)
    
    # Начальная вероятность Pr(x₀) - равномерное распределение
    log_prob_x0 = np.log(1.0 / model.vocab_size)
    total_log_prob = log_prob_x0
    probabilities = [np.exp(log_prob_x0)]
    predicted_indices = []
    
    # Генерируем последовательность в стандартном порядке: x₀ → x₁ → x₂ → x₃ → x₄
    context_embeddings = [x0_tensor]
    
    for i in range(min(5, len(token_sequence))):  # Для демонстрации используем первые 5 токенов
        # Вычисляем распределение вероятностей следующего токена
        context_tensor = torch.stack(context_embeddings)
        probs = model.predict_next_token(context_tensor)
        probs_np = probs.cpu().numpy()
        
        # Получаем индекс истинного токена
        true_word = tokenized_sequence[i]
        true_idx = int(word_to_idx.get(true_word, 0))
        
        # Вероятность истинного токена
        prob_true = probs_np[true_idx]
        log_prob = np.log(prob_true + 1e-10)  # Добавляем малое значение для стабильности
        
        total_log_prob += log_prob
        probabilities.append(prob_true)
        predicted_indices.append(int(true_idx))
        
        # Добавляем текущий токен в контекст
        current_token = token_sequence[i]
        context_embeddings.append(current_token)
    
    return np.exp(total_log_prob), probabilities, predicted_indices

# Вычисление вероятности по формуле (1)
prob_1, probs_1, pred_indices_1 = compute_probability_formula_1_pytorch(
    token_sequence_tensor, embeddings_dict, tokenized_sequence, model, word_to_idx
)

print(f"\n4. ФОРМУЛА (1) - СТАНДАРТНЫЙ ПОРЯДОК:")
print(f"   Порядок генерации: x₀ → x₁ → x₂ → x₃ → x₄")
print(f"   Общая вероятность Pr(x): {prob_1:.10f}")
print(f"   Вероятности по позициям: {[f'{p:.6f}' for p in probs_1[:6]]}")

# ============================================================================
# 5. РЕАЛИЗАЦИЯ ФОРМУЛЫ (2) - ПОРЯДОК С ПЕРЕСТАНОВКАМИ
# ============================================================================

def compute_probability_formula_2_pytorch(
    token_sequence: torch.Tensor,
    embeddings_dict: Dict[str, np.ndarray],
    tokenized_sequence: List[str],
    model: nn.Module,
    word_to_idx: Dict[str, int]
) -> Tuple[float, List[float], List[int], List[int]]:
    """
    Вычисляет вероятность последовательности по формуле (2) (PyTorch версия)
    Pr(x) = Pr(x₀) * Pr(x₄|e₀) * Pr(x₂|e₀, e₄) * Pr(x₁|e₀, e₄, e₂) * Pr(x₃|e₀, e₄, e₂, e₁)
    
    Порядок генерации: x₀ → x₄ → x₂ → x₁ → x₃
    
    Args:
        token_sequence: Последовательность эмбеддингов токенов (тензор)
        embeddings_dict: Словарь эмбеддингов
        tokenized_sequence: Токенизированная последовательность слов
        model: Модель языкового моделирования
        word_to_idx: Словарь для преобразования слов в индексы
        
    Returns:
        Кортеж (общая вероятность, список вероятностей по позициям, 
                список предсказанных индексов, порядок генерации)
    """
    # Создаем специальный токен x₀
    np.random.seed(41)
    x0_embedding = np.random.randn(config.EMBEDDING_DIM)
    x0_embedding = x0_embedding / np.linalg.norm(x0_embedding)
    x0_tensor = torch.FloatTensor(x0_embedding).to(device)
    
    # Начальная вероятность Pr(x₀)
    log_prob_x0 = np.log(1.0 / model.vocab_size)
    total_log_prob = log_prob_x0
    probabilities = [np.exp(log_prob_x0)]
    predicted_indices = []
    generation_order = [0]  # x₀ - первый
    
    # Порядок генерации согласно формуле (2): x₀ → x₄ → x₂ → x₁ → x₃
    # Индексы в исходной последовательности: 0, 4, 2, 1, 3
    generation_indices = [0, 4, 2, 1, 3]
    
    context_embeddings = [x0_tensor]
    
    for gen_idx in generation_indices[1:]:  # Пропускаем x₀, так как он уже добавлен
        if gen_idx >= len(token_sequence):
            break
            
        # Вычисляем распределение вероятностей следующего токена
        context_tensor = torch.stack(context_embeddings)
        probs = model.predict_next_token(context_tensor)
        probs_np = probs.cpu().numpy()
        
        # Получаем индекс истинного токена
        true_word = tokenized_sequence[gen_idx]
        true_idx = int(word_to_idx.get(true_word, 0))
        
        # Вероятность истинного токена
        prob_true = probs_np[true_idx]
        log_prob = np.log(prob_true + 1e-10)
        
        total_log_prob += log_prob
        probabilities.append(prob_true)
        predicted_indices.append(int(true_idx))
        generation_order.append(int(gen_idx))
        
        # Добавляем текущий токен в контекст
        context_embeddings.append(token_sequence[gen_idx])
    
    return np.exp(total_log_prob), probabilities, predicted_indices, generation_order

# Вычисление вероятности по формуле (2)
prob_2, probs_2, pred_indices_2, gen_order_2 = compute_probability_formula_2_pytorch(
    token_sequence_tensor, embeddings_dict, tokenized_sequence, model, word_to_idx
)

print(f"\n5. ФОРМУЛА (2) - ПОРЯДОК С ПЕРЕСТАНОВКАМИ:")
print(f"   Порядок генерации: x₀ → x₄ → x₂ → x₁ → x₃")
print(f"   Фактический порядок индексов: {gen_order_2}")
print(f"   Общая вероятность Pr(x): {prob_2:.10f}")
print(f"   Вероятности по позициям: {[f'{p:.6f}' for p in probs_2[:6]]}")

# ============================================================================
# 6. ГЕНЕРАЦИЯ И РАСШИФРОВКА ПОСЛЕДОВАТЕЛЬНОСТИ НА ОСНОВЕ НОВОГО ПОРЯДКА
# ============================================================================

def generate_sequence_with_permutation_pytorch(
    model: nn.Module,
    embeddings_dict: Dict[str, np.ndarray],
    word_to_idx: Dict[str, int],
    idx_to_word: Dict[int, str],
    start_token: str = None,
    length: int = 10
) -> Tuple[List[str], List[int]]:
    """
    Генерирует последовательность токенов на основе нового порядка (формула 2) (PyTorch версия)
    
    Args:
        model: Модель языкового моделирования
        embeddings_dict: Словарь эмбеддингов
        word_to_idx: Словарь для преобразования слов в индексы
        idx_to_word: Словарь для преобразования индексов в слова
        start_token: Начальный токен (если None, используется случайный)
        length: Длина генерируемой последовательности
        
    Returns:
        Кортеж (список сгенерированных слов, список индексов)
    """
    # Создаем специальный токен x₀
    np.random.seed(41)
    x0_embedding = np.random.randn(config.EMBEDDING_DIM)
    x0_embedding = x0_embedding / np.linalg.norm(x0_embedding)
    x0_tensor = torch.FloatTensor(x0_embedding).to(device)
    
    context_embeddings = [x0_tensor]
    generated_words = []
    generated_indices = []
    
    # Порядок генерации согласно формуле (2): x₀ → x₄ → x₂ → x₁ → x₃ → ...
    # Для более длинной последовательности повторяем паттерн
    generation_pattern = [0, 4, 2, 1, 3]
    
    for i in range(length):
        # Определяем позицию для генерации
        if i < len(generation_pattern):
            target_pos = generation_pattern[i]
        else:
            # Продолжаем паттерн циклически
            target_pos = generation_pattern[i % len(generation_pattern)]
        
        # Вычисляем распределение вероятностей следующего токена
        context_tensor = torch.stack(context_embeddings)
        probs = model.predict_next_token(context_tensor)
        probs_np = probs.cpu().numpy()
        
        # Выбираем токен с максимальной вероятностью (greedy)
        predicted_idx = np.argmax(probs_np)
        predicted_word = idx_to_word[predicted_idx]
        
        generated_words.append(predicted_word)
        generated_indices.append(predicted_idx)
        
        # Добавляем эмбеддинг предсказанного токена в контекст
        pred_embedding = torch.FloatTensor(get_embedding(predicted_word, embeddings_dict, config.EMBEDDING_DIM)).to(device)
        context_embeddings.append(pred_embedding)
    
    return generated_words, generated_indices

# Генерация последовательности
generated_words, generated_indices = generate_sequence_with_permutation_pytorch(
    model, embeddings_dict, word_to_idx, idx_to_word, length=15
)

# Расшифровка последовательности
decoded_text = ' '.join(generated_words)

print(f"\n6. ГЕНЕРАЦИЯ И РАСШИФРОВКА ПОСЛЕДОВАТЕЛЬНОСТИ:")
print(f"   Сгенерированные слова: {generated_words[:10]}")
print(f"   Расшифрованный текст (первые 50 символов): {decoded_text[:50]}...")
print(f"   Полный расшифрованный текст:")
print(f"   {decoded_text}")

# Анализ сгенерированного текста
print(f"\n   Анализ сгенерированного текста:")
print(f"   - Количество уникальных слов: {len(set(generated_words))}")
print(f"   - Средняя длина слова: {np.mean([len(w) for w in generated_words]):.2f}")
print(f"   - Наиболее частые слова: {Counter(generated_words).most_common(5)}")

# ============================================================================
# 7. СРАВНЕНИЕ СКОРОСТИ ВЫЧИСЛЕНИЯ ДЛЯ РАЗЛИЧНЫХ МЕТОДОВ
# ============================================================================

def compute_causal_language_modeling_pytorch(
    token_sequence: torch.Tensor,
    model: nn.Module,
    iterations: int = config.NUM_ITERATIONS
) -> Tuple[float, float, float, float]:
    """
    Вычисляет скорость каузального языкового моделирования (PyTorch версия)
    (стандартный порядок: x₀ → x₁ → x₂ → ...)
    
    Args:
        token_sequence: Последовательность эмбеддингов (тензор)
        model: Модель языкового моделирования
        iterations: Количество итераций для измерения
        
    Returns:
        Кортеж (среднее время, стандартное отклонение, минимум, максимум)
    """
    np.random.seed(41)
    x0_embedding = np.random.randn(config.EMBEDDING_DIM)
    x0_embedding = x0_embedding / np.linalg.norm(x0_embedding)
    x0_tensor = torch.FloatTensor(x0_embedding).to(device)
    
    model.eval()
    times = []
    seq_length = min(10, len(token_sequence))
    
    # Разогрев
    context_embeddings = [x0_tensor]
    for i in range(seq_length):
        context_tensor = torch.stack(context_embeddings)
        _ = model.predict_next_token(context_tensor)
        if i < len(token_sequence):
            context_embeddings.append(token_sequence[i])
    
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    
    for _ in range(iterations):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        start = time.perf_counter()
        
        with torch.no_grad():
            context_embeddings = [x0_tensor]
            for i in range(seq_length):
                context_tensor = torch.stack(context_embeddings)
                _ = model.predict_next_token(context_tensor)
                if i < len(token_sequence):
                    context_embeddings.append(token_sequence[i])
        
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        end = time.perf_counter()
        times.append((end - start) * 1000)  # в миллисекундах
    
    return np.mean(times), np.std(times), np.min(times), np.max(times)

def compute_masked_language_modeling_pytorch(
    token_sequence: torch.Tensor,
    model: nn.Module,
    mask_positions: List[int],
    iterations: int = config.NUM_ITERATIONS
) -> Tuple[float, float, float, float]:
    """
    Вычисляет скорость маскированного языкового моделирования (PyTorch версия)
    (маскирование некоторых позиций)
    
    Args:
        token_sequence: Последовательность эмбеддингов (тензор)
        model: Модель языкового моделирования
        mask_positions: Позиции для маскирования
        iterations: Количество итераций для измерения
        
    Returns:
        Кортеж (среднее время, стандартное отклонение, минимум, максимум)
    """
    np.random.seed(42)
    mask_embedding = np.random.randn(config.EMBEDDING_DIM)
    mask_embedding = mask_embedding / np.linalg.norm(mask_embedding)
    mask_tensor = torch.FloatTensor(mask_embedding).to(device)
    
    model.eval()
    times = []
    
    # Разогрев
    masked_sequence = token_sequence.clone()
    for pos in mask_positions:
        if pos < len(masked_sequence):
            masked_sequence[pos] = mask_tensor
    for pos in mask_positions:
        if pos < len(masked_sequence):
            context = torch.stack([masked_sequence[i] for i in range(len(masked_sequence)) if i != pos])
            _ = model.predict_next_token(context)
    
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    
    for _ in range(iterations):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        start = time.perf_counter()
        
        with torch.no_grad():
            # Создаем замаскированную последовательность
            masked_sequence = token_sequence.clone()
            for pos in mask_positions:
                if pos < len(masked_sequence):
                    masked_sequence[pos] = mask_tensor
            
            # Вычисляем вероятности для замаскированных позиций
            for pos in mask_positions:
                if pos < len(masked_sequence):
                    # Контекст - все остальные токены
                    context = torch.stack([masked_sequence[i] for i in range(len(masked_sequence)) if i != pos])
                    _ = model.predict_next_token(context)
        
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        end = time.perf_counter()
        times.append((end - start) * 1000)
    
    return np.mean(times), np.std(times), np.min(times), np.max(times)

def compute_permutation_language_modeling_pytorch(
    token_sequence: torch.Tensor,
    model: nn.Module,
    generation_order: List[int],
    iterations: int = config.NUM_ITERATIONS
) -> Tuple[float, float, float, float]:
    """
    Вычисляет скорость языкового моделирования с перестановками (PyTorch версия)
    (порядок генерации: x₀ → x₄ → x₂ → x₁ → x₃)
    
    Args:
        token_sequence: Последовательность эмбеддингов (тензор)
        model: Модель языкового моделирования
        generation_order: Порядок генерации токенов
        iterations: Количество итераций для измерения
        
    Returns:
        Кортеж (среднее время, стандартное отклонение, минимум, максимум)
    """
    np.random.seed(41)
    x0_embedding = np.random.randn(config.EMBEDDING_DIM)
    x0_embedding = x0_embedding / np.linalg.norm(x0_embedding)
    x0_tensor = torch.FloatTensor(x0_embedding).to(device)
    
    model.eval()
    times = []
    
    # Разогрев
    context_embeddings = [x0_tensor]
    for gen_idx in generation_order[1:]:  # Пропускаем x₀
        if gen_idx < len(token_sequence):
            context_tensor = torch.stack(context_embeddings)
            _ = model.predict_next_token(context_tensor)
            context_embeddings.append(token_sequence[gen_idx])
    
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    
    for _ in range(iterations):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        start = time.perf_counter()
        
        with torch.no_grad():
            context_embeddings = [x0_tensor]
            for gen_idx in generation_order[1:]:  # Пропускаем x₀
                if gen_idx < len(token_sequence):
                    context_tensor = torch.stack(context_embeddings)
                    _ = model.predict_next_token(context_tensor)
                    context_embeddings.append(token_sequence[gen_idx])
        
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        end = time.perf_counter()
        times.append((end - start) * 1000)
    
    return np.mean(times), np.std(times), np.min(times), np.max(times)

# Измерение скорости для каузального моделирования
print(f"\n7. СРАВНЕНИЕ СКОРОСТИ ВЫЧИСЛЕНИЯ:")
print(f"   Измерение производительности для {config.NUM_ITERATIONS} итераций...")

causal_mean, causal_std, causal_min, causal_max = compute_causal_language_modeling_pytorch(
    token_sequence_tensor, model
)

# Измерение скорости для маскированного моделирования
mask_positions = [2, 5, 8]  # Маскируем позиции 2, 5, 8
masked_mean, masked_std, masked_min, masked_max = compute_masked_language_modeling_pytorch(
    token_sequence_tensor, model, mask_positions
)

# Измерение скорости для моделирования с перестановками
permutation_order = [0, 4, 2, 1, 3, 7, 5, 6, 9, 8]  # Расширенный порядок
perm_mean, perm_std, perm_min, perm_max = compute_permutation_language_modeling_pytorch(
    token_sequence_tensor, model, permutation_order
)

print(f"\n   Каузальное моделирование языка:")
print(f"   - Среднее время: {causal_mean:.8f} мс")
print(f"   - Стандартное отклонение: {causal_std:.8f} мс")
print(f"   - Минимум: {causal_min:.8f} мс")
print(f"   - Максимум: {causal_max:.8f} мс")

print(f"\n   Моделирование языка с маскированием:")
print(f"   - Среднее время: {masked_mean:.8f} мс")
print(f"   - Стандартное отклонение: {masked_std:.8f} мс")
print(f"   - Минимум: {masked_min:.8f} мс")
print(f"   - Максимум: {masked_max:.8f} мс")

print(f"\n   Моделирование языка с перестановками:")
print(f"   - Среднее время: {perm_mean:.8f} мс")
print(f"   - Стандартное отклонение: {perm_std:.8f} мс")
print(f"   - Минимум: {perm_min:.8f} мс")
print(f"   - Максимум: {perm_max:.8f} мс")

# Создание таблицы результатов
speed_comparison = pd.DataFrame({
    'Метод': [
        'Каузальное моделирование',
        'Моделирование с маскированием',
        'Моделирование с перестановками'
    ],
    'Среднее время (мс)': [
        f'{causal_mean:.8f}',
        f'{masked_mean:.8f}',
        f'{perm_mean:.8f}'
    ],
    'Стандартное отклонение (мс)': [
        f'{causal_std:.8f}',
        f'{masked_std:.8f}',
        f'{perm_std:.8f}'
    ],
    'Минимум (мс)': [
        f'{causal_min:.8f}',
        f'{masked_min:.8f}',
        f'{perm_min:.8f}'
    ],
    'Максимум (мс)': [
        f'{causal_max:.8f}',
        f'{masked_max:.8f}',
        f'{perm_max:.8f}'
    ],
    'Относительная скорость': [
        '1.000x',
        f'{causal_mean/masked_mean:.4f}x' if masked_mean > 0 else 'N/A',
        f'{causal_mean/perm_mean:.4f}x' if perm_mean > 0 else 'N/A'
    ],
    'Устройство вычислений': [
        str(device),
        str(device),
        str(device)
    ]
})

print(f"\n" + "="*100)
print("ТАБЛИЦА СРАВНЕНИЯ СКОРОСТИ")
print("="*100)
print(speed_comparison.to_string(index=False))

# Сохранение таблицы
speed_comparison.to_csv('permutation_speed_comparison_pytorch.csv', index=False, encoding='utf-8-sig')
print(f"\nТаблица сохранена в permutation_speed_comparison_pytorch.csv")

# ============================================================================
# 8. ВИЗУАЛИЗАЦИЯ РЕЗУЛЬТАТОВ
# ============================================================================

fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# График 1: Сравнение вероятностей формул (1) и (2)
axes[0, 0].bar(['Формула (1)', 'Формула (2)'], [prob_1, prob_2],
               color=['#2E86AB', '#A23B72'], alpha=0.8, edgecolor='black', linewidth=1.5)
axes[0, 0].set_ylabel('Вероятность Pr(x)', fontsize=12, fontweight='bold')
axes[0, 0].set_title('Сравнение вероятностей для формул (1) и (2)\n(PyTorch)', fontsize=14, fontweight='bold')
axes[0, 0].grid(True, alpha=0.3, linestyle='--')
axes[0, 0].set_yscale('log')
for i, (label, prob) in enumerate(zip(['Формула (1)', 'Формула (2)'], [prob_1, prob_2])):
    axes[0, 0].text(i, prob, f'{prob:.6e}', ha='center', va='bottom', fontsize=9, fontweight='bold')

# График 2: Сравнение скорости вычисления
methods = ['Каузальное', 'Маскированное', 'Перестановки']
means = [causal_mean, masked_mean, perm_mean]
stds = [causal_std, masked_std, perm_std]
bars = axes[0, 1].bar(methods, means, yerr=stds, capsize=10,
                      color=['#2E86AB', '#A23B72', '#F18F01'], alpha=0.8,
                      edgecolor='black', linewidth=1.5)
axes[0, 1].set_ylabel('Время выполнения (мс)', fontsize=12, fontweight='bold')
axes[0, 1].set_title('Сравнение скорости вычисления методов (PyTorch)', fontsize=14, fontweight='bold')
axes[0, 1].grid(True, alpha=0.3, linestyle='--')
for bar, mean, std in zip(bars, means, stds):
    height = bar.get_height()
    axes[0, 1].text(bar.get_x() + bar.get_width()/2., height,
                   f'{mean:.6f}\n±{std:.6f}',
                   ha='center', va='bottom', fontsize=9, fontweight='bold')

# График 3: Вероятности по позициям для формул (1) и (2)
positions = list(range(len(probs_1)))
axes[1, 0].plot(positions, probs_1, 'b-o', label='Формула (1)', markersize=6, linewidth=2)
axes[1, 0].plot(positions[:len(probs_2)], probs_2, 'r-s', label='Формула (2)', markersize=6, linewidth=2)
axes[1, 0].set_xlabel('Позиция в последовательности', fontsize=12, fontweight='bold')
axes[1, 0].set_ylabel('Вероятность', fontsize=12, fontweight='bold')
axes[1, 0].set_title('Вероятности по позициям', fontsize=14, fontweight='bold')
axes[1, 0].legend(fontsize=10, loc='best')
axes[1, 0].grid(True, alpha=0.3, linestyle='--')

# График 4: Порядок генерации для формулы (2)
axes[1, 1].plot(gen_order_2, 'g-o', markersize=8, linewidth=2, label='Порядок генерации')
axes[1, 1].set_xlabel('Шаг генерации', fontsize=12, fontweight='bold')
axes[1, 1].set_ylabel('Индекс токена', fontsize=12, fontweight='bold')
axes[1, 1].set_title('Порядок генерации для формулы (2)\n(x₀ → x₄ → x₂ → x₁ → x₃)', fontsize=14, fontweight='bold')
axes[1, 1].grid(True, alpha=0.3, linestyle='--')
axes[1, 1].legend(fontsize=10, loc='best')
for i, idx in enumerate(gen_order_2):
    axes[1, 1].text(i, idx, f'x_{idx}', ha='center', va='bottom', fontsize=9, fontweight='bold')

plt.tight_layout()
plt.savefig('permutation_analysis_results_pytorch.png', dpi=300, bbox_inches='tight')
print(f"\nГрафики сохранены в permutation_analysis_results_pytorch.png")

# Создание детальной таблицы результатов
detailed_results = pd.DataFrame({
    'Метрика': [
        'Вероятность Pr(x) - Формула (1)',
        'Вероятность Pr(x) - Формула (2)',
        'Разница вероятностей',
        'Среднее время - Каузальное (мс)',
        'Среднее время - Маскированное (мс)',
        'Среднее время - Перестановки (мс)',
        'Количество предложений',
        'Размер словаря',
        'Длина последовательности',
        'Количество итераций измерения',
        'Устройство вычислений'
    ],
    'Значение': [
        f'{prob_1:.10f}',
        f'{prob_2:.10f}',
        f'{abs(prob_1 - prob_2):.10f}',
        f'{causal_mean:.8f}',
        f'{masked_mean:.8f}',
        f'{perm_mean:.8f}',
        f'{len(selected_sentences)}',
        f'{len(unique_words)}',
        f'{len(token_sequence)}',
        f'{config.NUM_ITERATIONS}',
        str(device)
    ]
})

detailed_results.to_csv('permutation_detailed_results_pytorch.csv', index=False, encoding='utf-8-sig')
print(f"Детальная таблица сохранена в permutation_detailed_results_pytorch.csv")

# Сохранение информации о сгенерированной последовательности
generation_info = pd.DataFrame({
    'Позиция': list(range(len(generated_words))),
    'Слово': generated_words,
    'Индекс': generated_indices
})

generation_info.to_csv('permutation_generated_sequence_pytorch.csv', index=False, encoding='utf-8-sig')
print(f"Информация о сгенерированной последовательности сохранена в permutation_generated_sequence_pytorch.csv")

print(f"\n" + "="*100)
print("АНАЛИЗ ЗАВЕРШЕН")
print("="*100)
print(f"\nИтоговые результаты:")
print(f"1. Формула (1) - стандартный порядок: Pr(x) = {prob_1:.10f}")
print(f"2. Формула (2) - порядок с перестановками: Pr(x) = {prob_2:.10f}")
print(f"3. Каузальное моделирование: {causal_mean:.8f} мс")
print(f"4. Маскированное моделирование: {masked_mean:.8f} мс")
print(f"5. Моделирование с перестановками: {perm_mean:.8f} мс")
print(f"6. Сгенерированный текст: {decoded_text[:100]}...")
print(f"7. Устройство вычислений: {device}")
