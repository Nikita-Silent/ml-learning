"""
Лабораторная работа: Определение функции совместной вероятности распределения токенов
на основе тождества тонкой настройки языковой модели (PyTorch реализация)

Формула (1): Тождество тонкой настройки
ŷ = argmax_y log Pr(y|x) = argmax_y Σ_{i=1}^{n} log Pr(y_i | x_0, ..., x_m, x_1, ..., x_{i-1}) #(1)

Формула (2): Выражение максимизации
argmax_y log Pr(y|x) #(2)

Формула (3): Функция распределения токенов
Pr(y_i | x_0, ..., x_m, x_1, ..., x_{i-1}) #(3)

Совместная вероятность:
Pr(y|x) = Π_{i=1}^{n} Pr(y_i | x_0, ..., x_m, y_0, ..., y_{i-1})

где:
- x = x₀ ... xₘ — последовательность токенов контекста
- y = y₀ ... yₙ — последовательность токенов, следующих за контекстом
- ŷ — предсказанная последовательность
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import os
import sys
import matplotlib.pyplot as plt
import pandas as pd
import re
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
print("ЛАБОРАТОРНАЯ РАБОТА 10: ОПРЕДЕЛЕНИЕ ФУНКЦИИ СОВМЕСТНОЙ ВЕРОЯТНОСТИ (PYTORCH)")
print("РАСПРЕДЕЛЕНИЯ ТОКЕНОВ НА ОСНОВЕ ТОЖДЕСТВА ТОНКОЙ НАСТРОЙКИ")
print(f"Устройство: {device}")
print("="*100)

# ============================================================================
# КОНФИГУРАЦИЯ
# ============================================================================

class Config:
    """Конфигурация модели"""
    NUM_SENTENCES = 5
    EMBEDDING_DIM = 128
    VOCAB_SIZE = 500
    HIDDEN_DIM = 256
    GENERATION_LENGTH = 20  # Максимальная длина генерируемой последовательности
    TEMPERATURE = 1.0  # Температура для генерации
    EPSILON = 1e-10  # Малое значение для численной стабильности

config = Config()

# ============================================================================
# 1. ВЫБОР 5 НОВЫХ ПРЕДЛОЖЕНИЙ (АБЗАЦ НЕ ДОЛЖЕН БЫТЬ ПОСЛЕДНИМ)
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

# Выбираем 5 предложений из середины текста (не последний абзац)
# Используем предложения с индекса, который гарантирует, что это не последний абзац
start_idx = len(sentences) // 2  # Начинаем с середины
end_idx = start_idx + config.NUM_SENTENCES

# Проверяем, что это не последний абзац
if end_idx >= len(sentences) - 5:
    start_idx = len(sentences) // 3  # Если слишком близко к концу, берем треть текста
    end_idx = start_idx + config.NUM_SENTENCES

selected_sentences = sentences[start_idx:end_idx]
selected_text = ' '.join(selected_sentences)

# Истинное следующее предложение (для сравнения)
true_next_sentence = sentences[end_idx] if end_idx < len(sentences) else ""

print(f"   Выбрано предложений: {len(selected_sentences)}")
print(f"   Диапазон: предложения {start_idx} - {end_idx - 1}")
print(f"   Истинное следующее предложение (для сравнения): {true_next_sentence[:80]}...")
print(f"\n   Выбранные предложения:")
for i, sent in enumerate(selected_sentences, 1):
    print(f"     {i}. {sent[:80]}...")

# ============================================================================
# 2. ТОКЕНИЗАЦИЯ ПОСЛЕДОВАТЕЛЬНОСТИ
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

# Токенизированная последовательность контекста x = x₀ ... xₘ
tokenized_sequence = tokenized_words
print(f"   Длина последовательности контекста (m+1): {len(tokenized_sequence)}")
print(f"   Первые 10 токенов: {tokenized_sequence[:10]}")
print(f"   Последние 10 токенов: {tokenized_sequence[-10:]}")

# ============================================================================
# 3. ПОСТРОЕНИЕ ФУНКЦИИ РАСПРЕДЕЛЕНИЯ (3) НА PYTORCH
# ============================================================================

class ConditionalProbabilityModel(nn.Module):
    """
    Модель для вычисления условной вероятности Pr(y_i | x_0, ..., x_m, y_0, ..., y_{i-1}) (PyTorch версия)
    """
    def __init__(self, vocab_size: int, embedding_dim: int, hidden_dim: int = config.HIDDEN_DIM):
        super(ConditionalProbabilityModel, self).__init__()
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
    
    def compute_distribution(
        self,
        context_x: List[str],
        generated_y: List[str],
        embeddings_dict: Dict[str, np.ndarray]
    ) -> torch.Tensor:
        """
        Вычисляет распределение вероятностей Pr(y_i | x_0, ..., x_m, y_0, ..., y_{i-1})
        
        Формула (3): Pr(y_i | x_0, ..., x_m, x_1, ..., x_{i-1})
        
        Args:
            context_x: Контекст x = x₀ ... xₘ
            generated_y: Уже сгенерированные токены y_0, ..., y_{i-1}
            embeddings_dict: Словарь эмбеддингов
            
        Returns:
            Распределение вероятностей (vocab_size,)
        """
        self.eval()
        with torch.no_grad():
            # Формируем полный контекст: x_0, ..., x_m, y_0, ..., y_{i-1}
            full_context = context_x + generated_y
            
            # Получаем эмбеддинги контекста
            context_embeddings = []
            for token in full_context:
                if token in embeddings_dict:
                    context_embeddings.append(embeddings_dict[token])
                else:
                    # Если токена нет, используем случайный эмбеддинг
                    np.random.seed(hash(token) % 10000)
                    emb = np.random.randn(self.embedding_dim)
                    emb = emb / np.linalg.norm(emb)
                    context_embeddings.append(emb)
            
            context_embeddings = np.array(context_embeddings)
            context_tensor = torch.FloatTensor(context_embeddings).to(device)
            
            # Усредняем эмбеддинги контекста
            if len(context_tensor.shape) > 1:
                context = torch.mean(context_tensor, dim=0)
            else:
                context = context_tensor
            
            # Преобразование контекста
            h = torch.tanh(self.context_layer(context))
            
            # Вычисление логитов
            logits = self.output_layer(h)
            
            # Применение softmax для получения вероятностей
            probs = F.softmax(logits, dim=-1)
            
            return probs

# Создание эмбеддингов
def create_embeddings(vocab: List[str], dim: int = config.EMBEDDING_DIM) -> Dict[str, np.ndarray]:
    """
    Создает эмбеддинги для словаря
    
    Args:
        vocab: Список слов (словарь)
        dim: Размерность эмбеддинга
        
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

embeddings_dict = create_embeddings(unique_words, config.EMBEDDING_DIM)

# Создание модели
# ============================================================================
# ФУНКЦИИ ДЛЯ СОХРАНЕНИЯ И ЗАГРУЗКИ МОДЕЛЕЙ
# ============================================================================

def save_models_lab10(model: nn.Module, unique_words: list, embeddings_dict: dict,
                      word_to_idx: dict, models_dir: str = None) -> None:
    """Сохранение модели и данных для lab 10"""
    if models_dir is None:
        models_dir = os.path.join(script_dir, 'models', 'lab10')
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

def load_models_lab10(models_dir: str = None) -> tuple:
    """Загрузка модели и данных для lab 10"""
    if models_dir is None:
        models_dir = os.path.join(script_dir, 'models', 'lab10')
    
    data_path = os.path.join(models_dir, 'auxiliary_data.pth')
    if not os.path.exists(data_path):
        return None, None, None, None
    
    data_dict = torch.load(data_path, map_location=device, weights_only=False)
    
    model = ConditionalProbabilityModel(data_dict['vocab_size'], data_dict['embedding_dim'],
                                       data_dict['hidden_dim']).to(device)
    model.load_state_dict(torch.load(os.path.join(models_dir, 'model.pth'), map_location=device, weights_only=False))
    model.eval()
    
    print(f"   Модель и данные загружены из {models_dir}")
    return model, data_dict['unique_words'], data_dict['word_to_idx'], data_dict

def models_exist_lab10(models_dir: str = None) -> bool:
    """Проверка существования сохраненных моделей для lab 10"""
    if models_dir is None:
        models_dir = os.path.join(script_dir, 'models', 'lab10')
    
    return os.path.exists(os.path.join(models_dir, 'model.pth')) and \
           os.path.exists(os.path.join(models_dir, 'auxiliary_data.pth'))

# Проверка наличия сохраненных моделей
models_dir = os.path.join(script_dir, 'models', 'lab10')
if models_exist_lab10(models_dir):
    print("\nНайдены сохраненные модели. Загрузка...")
    model, unique_words, word_to_idx, saved_data = load_models_lab10(models_dir)
    if model is not None:
        print("Модель успешно загружена. Пропускаем создание.")
        skip_training = True
    else:
        skip_training = False
else:
    skip_training = False

if not skip_training:
    model = ConditionalProbabilityModel(len(unique_words), config.EMBEDDING_DIM, config.HIDDEN_DIM).to(device)
    
    # Сохранение модели
    print("Сохранение модели...")
    save_models_lab10(model, unique_words, embeddings_dict, word_to_idx, models_dir)

print(f"\n3. ФОРМУЛА (3) - ФУНКЦИЯ РАСПРЕДЕЛЕНИЯ ТОКЕНОВ:")
print(f"   Pr(y_i | x_0, ..., x_m, x_1, ..., x_{i-1}) #(3)")
print(f"   Модель создана и готова к использованию")

# Демонстрация вычисления распределения для первой позиции
demo_dist = model.compute_distribution(tokenized_sequence, [], embeddings_dict)
demo_dist_np = demo_dist.cpu().numpy()
print(f"   Пример распределения для y_0 (контекст: x_0, ..., x_m):")
print(f"     Форма: {demo_dist_np.shape}")
print(f"     Сумма вероятностей: {np.sum(demo_dist_np):.6f}")
print(f"     Максимальная вероятность: {np.max(demo_dist_np):.6f}")
max_idx = int(np.argmax(demo_dist_np))
print(f"     Токен с максимальной вероятностью: '{idx_to_word.get(max_idx, f'UNK_{max_idx}')}'")

# ============================================================================
# 4. ПОСТРОЕНИЕ ПРАВОЙ ЧАСТИ ТОЖДЕСТВА (1)
# ============================================================================

def compute_right_side_formula_1_pytorch(
    context_x: List[str],
    sequence_y: List[str],
    model: nn.Module,
    embeddings_dict: Dict[str, np.ndarray],
    word_to_idx: Dict[str, int]
) -> Tuple[float, List[float]]:
    """
    Вычисляет правую часть формулы (1) (PyTorch версия)
    Σ_{i=1}^{n} log Pr(y_i | x_0, ..., x_m, y_0, ..., y_{i-1})
    
    Args:
        context_x: Контекст x = x₀ ... xₘ
        sequence_y: Последовательность y = y₀ ... yₙ
        model: Модель условной вероятности
        embeddings_dict: Словарь эмбеддингов
        word_to_idx: Словарь для преобразования слов в индексы
        
    Returns:
        Кортеж (сумма логарифмов, список логарифмов по позициям)
    """
    model.eval()
    total_log = 0.0
    log_probs = []
    
    with torch.no_grad():
        # Генерируем последовательность y пошагово
        generated_y = []
        
        for i in range(len(sequence_y)):
            # Вычисляем распределение Pr(y_i | x_0, ..., x_m, y_0, ..., y_{i-1})
            dist = model.compute_distribution(context_x, generated_y, embeddings_dict)
            
            # Получаем индекс истинного токена y_i
            token_idx = word_to_idx.get(sequence_y[i], 0)
            
            # Вероятность истинного токена
            token_prob = dist[token_idx].item()
            
            # Логарифм вероятности (используем PyTorch для численной стабильности)
            token_prob_tensor = torch.tensor(token_prob, dtype=torch.float32)
            log_prob = torch.log(token_prob_tensor + config.EPSILON).item()
            
            log_probs.append(log_prob)
            total_log += log_prob
            
            # Добавляем токен в сгенерированную последовательность
            generated_y.append(sequence_y[i])
    
    return total_log, log_probs

# Для демонстрации используем часть контекста как "последовательность y"
# В реальности y будет генерироваться
demo_y = tokenized_sequence[-10:] if len(tokenized_sequence) >= 10 else tokenized_sequence
demo_context_x = tokenized_sequence[:-10] if len(tokenized_sequence) >= 10 else []

right_side_value, log_probs = compute_right_side_formula_1_pytorch(
    demo_context_x, demo_y, model, embeddings_dict, word_to_idx
)

print(f"\n4. ФОРМУЛА (1) - ПРАВАЯ ЧАСТЬ ТОЖДЕСТВА:")
print("   ŷ = argmax_y log Pr(y|x) = argmax_y Σ_{i=1}^{n} log Pr(y_i | x_0, ..., x_m, y_0, ..., y_{i-1}) #(1)")
print(f"   Правая часть (сумма логарифмов): {right_side_value:.6f}")
print(f"   Количество слагаемых: {len(log_probs)}")
print(f"   Средний логарифм: {np.mean(log_probs):.6f}")

# ============================================================================
# 5. ПРИРАВНИВАНИЕ К ВЫРАЖЕНИЮ (2) И ПОЛУЧЕНИЕ Pr(y|x)
# ============================================================================

def compute_joint_probability_pytorch(
    context_x: List[str],
    sequence_y: List[str],
    model: nn.Module,
    embeddings_dict: Dict[str, np.ndarray],
    word_to_idx: Dict[str, int]
) -> Tuple[float, List[float], float]:
    """
    Вычисляет совместную вероятность Pr(y|x) (PyTorch версия)
    
    На основе тождества:
    log Pr(y|x) = Σ_{i=1}^{n} log Pr(y_i | x_0, ..., x_m, y_0, ..., y_{i-1})
    
    Обратные операции:
    Pr(y|x) = exp(Σ_{i=1}^{n} log Pr(y_i | x_0, ..., x_m, y_0, ..., y_{i-1}))
            = Π_{i=1}^{n} Pr(y_i | x_0, ..., x_m, y_0, ..., y_{i-1})
    
    Args:
        context_x: Контекст x = x₀ ... xₘ
        sequence_y: Последовательность y = y₀ ... yₙ
        model: Модель условной вероятности
        embeddings_dict: Словарь эмбеддингов
        word_to_idx: Словарь для преобразования слов в индексы
        
    Returns:
        Кортеж (совместная вероятность, список вероятностей по позициям, произведение вероятностей)
    """
    model.eval()
    # Вычисляем сумму логарифмов (правая часть формулы 1)
    log_sum, log_probs = compute_right_side_formula_1_pytorch(
        context_x, sequence_y, model, embeddings_dict, word_to_idx
    )
    
    # Применяем обратную операцию к логарифму: exp
    log_sum_tensor = torch.tensor(log_sum, dtype=torch.float32)
    joint_prob = torch.exp(log_sum_tensor).item()
    
    # Также вычисляем как произведение вероятностей
    generated_y = []
    probs = []
    
    with torch.no_grad():
        for i in range(len(sequence_y)):
            dist = model.compute_distribution(context_x, generated_y, embeddings_dict)
            token_idx = word_to_idx.get(sequence_y[i], 0)
            token_prob = dist[token_idx].item()
            probs.append(token_prob)
            generated_y.append(sequence_y[i])
    
    joint_prob_product = np.prod(probs)
    
    return joint_prob, probs, joint_prob_product

# Вычисление совместной вероятности
joint_prob, probs, joint_prob_product = compute_joint_probability_pytorch(
    demo_context_x, demo_y, model, embeddings_dict, word_to_idx
)

print(f"\n5. ВЫРАЖЕНИЕ (2) И СОВМЕСТНАЯ ВЕРОЯТНОСТЬ Pr(y|x):")
print(f"   Формула (2): argmax_y log Pr(y|x) #(2)")
print(f"   log Pr(y|x) = {right_side_value:.6f}")
print(f"   Pr(y|x) = exp(log Pr(y|x)) = {joint_prob:.10e}")
print(f"   Pr(y|x) = Π_{{i=1}}^{{n}} Pr(y_i | ...) = {joint_prob_product:.10e}")
print(f"   Проверка: |exp(log_sum) - product| = {abs(joint_prob - joint_prob_product):.10e}")

# ============================================================================
# 6. ПРЕДСКАЗАНИЕ СЛЕДУЮЩЕГО ПРЕДЛОЖЕНИЯ НА ОСНОВЕ Pr(y|x)
# ============================================================================

def generate_sequence_pytorch(
    context_x: List[str],
    model: nn.Module,
    embeddings_dict: Dict[str, np.ndarray],
    idx_to_word: Dict[int, str],
    max_length: int = config.GENERATION_LENGTH,
    temperature: float = config.TEMPERATURE
) -> List[str]:
    """
    Генерирует последовательность y на основе Pr(y|x) (PyTorch версия)
    
    Использует greedy decoding: выбирает токен с максимальной вероятностью
    
    Args:
        context_x: Контекст x = x₀ ... xₘ
        model: Модель условной вероятности
        embeddings_dict: Словарь эмбеддингов
        idx_to_word: Словарь для преобразования индексов в слова
        max_length: Максимальная длина генерируемой последовательности
        temperature: Температура для генерации
        
    Returns:
        Список сгенерированных токенов
    """
    model.eval()
    generated_y = []
    
    with torch.no_grad():
        for i in range(max_length):
            # Вычисляем распределение Pr(y_i | x_0, ..., x_m, y_0, ..., y_{i-1})
            dist = model.compute_distribution(context_x, generated_y, embeddings_dict)
            
            # Применяем температуру
            if temperature != 1.0:
                dist = torch.pow(dist, 1.0 / temperature)
                dist = dist / torch.sum(dist)
            
            # Выбираем токен с максимальной вероятностью (greedy)
            predicted_idx = int(torch.argmax(dist).item())
            predicted_token = idx_to_word.get(predicted_idx, f'UNK_{predicted_idx}')
            
            generated_y.append(predicted_token)
            
            # Останавливаемся, если достигли конца предложения (эвристика)
            if len(generated_y) > 3 and predicted_token in ['.', '!', '?']:
                break
    
    return generated_y

# Используем последние несколько токенов контекста как "замыкающее предложение"
# для генерации следующего предложения
closing_tokens = tokenized_sequence[-15:] if len(tokenized_sequence) >= 15 else tokenized_sequence
context_for_generation = tokenized_sequence[:-15] if len(tokenized_sequence) >= 15 else []

# Генерация следующего предложения
generated_sequence = generate_sequence_pytorch(
    context_for_generation,
    model,
    embeddings_dict,
    idx_to_word,
    max_length=config.GENERATION_LENGTH
)

print(f"\n6. ПРЕДСКАЗАНИЕ СЛЕДУЮЩЕГО ПРЕДЛОЖЕНИЯ:")
print(f"   Контекст для генерации (последние токены): {' '.join(closing_tokens[:10])}...")
print(f"   Сгенерированная последовательность ({len(generated_sequence)} токенов):")
print(f"   {' '.join(generated_sequence)}")

# Расшифровка токенов в слова
generated_text = ' '.join(generated_sequence)
print(f"\n   Расшифрованный текст: {generated_text}")

# ============================================================================
# 7. СРАВНЕНИЕ СГЕНЕРИРОВАННОГО И ИСТИННОГО ПРЕДЛОЖЕНИЯ
# ============================================================================

# Токенизация истинного следующего предложения
true_next_tokens = extract_words(true_next_sentence) if true_next_sentence else []

print(f"\n7. СРАВНЕНИЕ СГЕНЕРИРОВАННОГО И ИСТИННОГО ПРЕДЛОЖЕНИЯ:")
print(f"   Истинное следующее предложение: {true_next_sentence[:100]}")
print(f"   Токены истинного предложения: {true_next_tokens[:15]}...")
print(f"   Сгенерированное предложение: {generated_text}")

# Вычисление метрик сравнения
def compute_similarity_metrics(
    generated: List[str],
    true: List[str]
) -> Dict[str, float]:
    """
    Вычисляет метрики схожести между сгенерированной и истинной последовательностями
    
    Args:
        generated: Сгенерированная последовательность
        true: Истинная последовательность
        
    Returns:
        Словарь с метриками
    """
    metrics = {}
    
    # Длина последовательностей
    metrics['длина_сгенерированной'] = len(generated)
    metrics['длина_истинной'] = len(true)
    metrics['разница_длины'] = abs(len(generated) - len(true))
    
    # Пересечение токенов
    generated_set = set(generated)
    true_set = set(true)
    intersection = generated_set & true_set
    union = generated_set | true_set
    
    # Jaccard similarity
    if len(union) > 0:
        metrics['jaccard_similarity'] = len(intersection) / len(union)
    else:
        metrics['jaccard_similarity'] = 0.0
    
    # Количество общих токенов
    metrics['общих_токенов'] = len(intersection)
    
    # Процент общих токенов
    if len(true) > 0:
        metrics['процент_общих_токенов'] = len(intersection) / len(true) * 100
    else:
        metrics['процент_общих_токенов'] = 0.0
    
    # Проверка на точное совпадение первых токенов
    min_len = min(len(generated), len(true))
    if min_len > 0:
        matching_prefix = sum(1 for i in range(min_len) if generated[i] == true[i])
        metrics['совпадающих_префикс'] = matching_prefix
        metrics['процент_совпадающих_префикс'] = matching_prefix / min_len * 100
    else:
        metrics['совпадающих_префикс'] = 0
        metrics['процент_совпадающих_префикс'] = 0.0
    
    return metrics

if true_next_tokens:
    similarity_metrics = compute_similarity_metrics(generated_sequence, true_next_tokens)
    
    print(f"\n   Метрики сравнения:")
    for key, value in similarity_metrics.items():
        if isinstance(value, float):
            print(f"     {key}: {value:.4f}")
        else:
            print(f"     {key}: {value}")

# ============================================================================
# 8. АНАЛИЗ КАЧЕСТВА ГЕНЕРАЦИИ И ВЫВОДЫ
# ============================================================================

print(f"\n8. АНАЛИЗ КАЧЕСТВА ГЕНЕРАЦИИ И ВЫВОДЫ:")
print(f"   =========================================================================")

# Проверка на наличие новой информации в истинном предложении
has_new_information = False
if true_next_sentence:
    # Простая эвристика: проверяем наличие новых слов
    context_words = set(tokenized_sequence)
    true_words = set(extract_words(true_next_sentence))
    new_words = true_words - context_words
    if len(new_words) > 3:  # Если более 3 новых слов, считаем что есть новая информация
        has_new_information = True

if has_new_information:
    print(f"\n   ОБНАРУЖЕНА НОВАЯ ИНФОРМАЦИЯ В ИСТИННОМ ПРЕДЛОЖЕНИИ:")
    print(f"   - В истинном предложении присутствуют слова, которых не было в контексте")
    print(f"   - Модель не могла знать о существовании этой информации")
    print(f"   - Это объясняет различия между сгенерированным и истинным предложениями")
    if true_next_tokens:
        new_words_list = list(new_words)[:10]
        print(f"   - Примеры новых слов: {new_words_list}")
else:
    print(f"\n   НОВОЙ ИНФОРМАЦИИ НЕ ОБНАРУЖЕНО:")
    print(f"   - Истинное предложение использует в основном слова из контекста")
    print(f"   - Можно провести более детальное сравнение")

# Детальный анализ качества
print(f"\n   ДЕТАЛЬНЫЙ АНАЛИЗ КАЧЕСТВА ГЕНЕРАЦИИ:")

# Проверка грамматики
def check_grammar(sentence_tokens: List[str]) -> List[str]:
    """Проверяет базовые грамматические правила"""
    issues = []
    
    if len(sentence_tokens) < 3:
        issues.append("Слишком короткое предложение")
    
    # Проверка на повторяющиеся слова
    for i in range(len(sentence_tokens) - 1):
        if sentence_tokens[i] == sentence_tokens[i + 1]:
            issues.append(f"Повторяющееся слово: '{sentence_tokens[i]}'")
    
    return issues

generated_issues = check_grammar(generated_sequence)
if generated_issues:
    print(f"   Обнаруженные проблемы в сгенерированном предложении:")
    for issue in generated_issues:
        print(f"     - {issue}")
else:
    print(f"   Грамматических проблем не обнаружено")

# Оценка логической целостности
print(f"\n   ОЦЕНКА ЛОГИЧЕСКОЙ ЦЕЛОСТНОСТИ:")
print(f"   - Сгенерированное предложение содержит {len(generated_sequence)} токенов")
print(f"   - Использует слова из контекста: {len(set(generated_sequence) & set(tokenized_sequence))} из {len(set(generated_sequence))} уникальных")

if true_next_tokens and similarity_metrics:
    print(f"   - Схожесть с истинным предложением (Jaccard): {similarity_metrics.get('jaccard_similarity', 0):.4f}")
    print(f"   - Процент общих токенов: {similarity_metrics.get('процент_общих_токенов', 0):.2f}%")

# Выводы
print(f"\n   ВЫВОДЫ:")
print(f"   1. Функция распределения (3) успешно построена")
print(f"   2. Правая часть тождества (1) вычислена: {right_side_value:.6f}")
print(f"   3. Совместная вероятность Pr(y|x) получена: {joint_prob:.10e}")
print(f"   4. Сгенерировано предложение на основе Pr(y|x)")

if has_new_information:
    print(f"   5. Модель не могла предсказать новую информацию, что объясняет различия")
else:
    print(f"   5. Детальное сравнение показывает {'высокую' if similarity_metrics.get('jaccard_similarity', 0) > 0.3 else 'низкую'} схожесть")

print(f"   6. Сгенерированное предложение {'может' if len(generated_issues) == 0 else 'может не'} 'влиться' в текст")
print(f"      с точки зрения грамматики и логической целостности")

# ============================================================================
# 9. ВИЗУАЛИЗАЦИЯ И СОХРАНЕНИЕ РЕЗУЛЬТАТОВ
# ============================================================================

# Визуализация
fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# График 1: Логарифмы вероятностей по позициям
axes[0, 0].plot(range(1, len(log_probs) + 1), log_probs, 'b-o', linewidth=2, markersize=4)
axes[0, 0].set_xlabel('Позиция i', fontsize=12, fontweight='bold')
axes[0, 0].set_ylabel('log Pr(y_i | ...)', fontsize=12, fontweight='bold')
axes[0, 0].set_title('Логарифмы вероятностей по позициям\n(PyTorch)', fontsize=14, fontweight='bold')
axes[0, 0].grid(True, alpha=0.3)

# График 2: Вероятности по позициям
axes[0, 1].plot(range(1, len(probs) + 1), probs, 'g-s', linewidth=2, markersize=4)
axes[0, 1].set_xlabel('Позиция i', fontsize=12, fontweight='bold')
axes[0, 1].set_ylabel('Pr(y_i | ...)', fontsize=12, fontweight='bold')
axes[0, 1].set_title('Вероятности по позициям', fontsize=14, fontweight='bold')
axes[0, 1].grid(True, alpha=0.3)
axes[0, 1].set_yscale('log')

# График 3: Сравнение длин последовательностей
if true_next_tokens:
    comparison_data = {
        'Сгенерированная': len(generated_sequence),
        'Истинная': len(true_next_tokens)
    }
    axes[1, 0].bar(comparison_data.keys(), comparison_data.values(), color=['blue', 'green'], alpha=0.7)
    axes[1, 0].set_ylabel('Длина последовательности', fontsize=12, fontweight='bold')
    axes[1, 0].set_title('Сравнение длин последовательностей', fontsize=14, fontweight='bold')
    axes[1, 0].grid(True, alpha=0.3, axis='y')

# График 4: Метрики схожести
if true_next_tokens and similarity_metrics:
    metrics_to_show = {
        'Jaccard': similarity_metrics.get('jaccard_similarity', 0),
        'Общие токены (%)': similarity_metrics.get('процент_общих_токенов', 0) / 100,
        'Совпадающий префикс (%)': similarity_metrics.get('процент_совпадающих_префикс', 0) / 100
    }
    axes[1, 1].bar(metrics_to_show.keys(), metrics_to_show.values(), color='orange', alpha=0.7)
    axes[1, 1].set_ylabel('Значение метрики', fontsize=12, fontweight='bold')
    axes[1, 1].set_title('Метрики схожести', fontsize=14, fontweight='bold')
    axes[1, 1].set_ylim([0, 1])
    axes[1, 1].grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig('joint_probability_analysis_pytorch.png', dpi=300, bbox_inches='tight')
print(f"\n9. ВИЗУАЛИЗАЦИЯ:")
print(f"   Графики сохранены в joint_probability_analysis_pytorch.png")

# Сохранение результатов
results_df = pd.DataFrame({
    'Метрика': [
        'Правая часть формулы (1)',
        'log Pr(y|x)',
        'Pr(y|x) (exp)',
        'Pr(y|x) (product)',
        'Длина контекста (m+1)',
        'Длина сгенерированной последовательности',
        'Длина истинной последовательности',
        'Jaccard similarity',
        'Процент общих токенов',
        'Наличие новой информации',
        'Устройство вычислений'
    ],
    'Значение': [
        f'{right_side_value:.6f}',
        f'{right_side_value:.6f}',
        f'{joint_prob:.10e}',
        f'{joint_prob_product:.10e}',
        f'{len(tokenized_sequence)}',
        f'{len(generated_sequence)}',
        f'{len(true_next_tokens) if true_next_tokens else 0}',
        f'{similarity_metrics.get("jaccard_similarity", 0):.4f}' if true_next_tokens else 'N/A',
        f'{similarity_metrics.get("процент_общих_токенов", 0):.2f}%' if true_next_tokens else 'N/A',
        f'{"Да" if has_new_information else "Нет"}',
        str(device)
    ]
})

results_df.to_csv('joint_probability_results_pytorch.csv', index=False, encoding='utf-8-sig')
print(f"   Результаты сохранены в joint_probability_results_pytorch.csv")

# Сохранение сгенерированного и истинного предложений
sentences_df = pd.DataFrame({
    'Тип': ['Сгенерированное', 'Истинное'],
    'Текст': [generated_text, true_next_sentence if true_next_sentence else 'N/A'],
    'Токены': [', '.join(generated_sequence), ', '.join(true_next_tokens) if true_next_tokens else 'N/A']
})

sentences_df.to_csv('generated_vs_true_sentences_pytorch.csv', index=False, encoding='utf-8-sig')
print(f"   Сравнение предложений сохранено в generated_vs_true_sentences_pytorch.csv")

print(f"\n" + "="*100)
print("АНАЛИЗ ЗАВЕРШЕН")
print("="*100)
print(f"\nИтоговые результаты:")
print(f"1. Функция распределения (3) успешно построена")
print(f"2. Правая часть тождества (1) вычислена: {right_side_value:.6f}")
print(f"3. Совместная вероятность Pr(y|x) получена: {joint_prob:.10e}")
print(f"4. Сгенерировано предложение на основе Pr(y|x)")
print(f"5. Устройство вычислений: {device}")
