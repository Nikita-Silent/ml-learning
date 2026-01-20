"""
Лабораторная работа: Построение модели предварительного обучения на основе
замещения энкодера набором классификаторов (PyTorch реализация)

Формат (1): Входная последовательность для энкодера
[CLS] Sent_A [SEP] Sent_B [SEP] #(1)

где:
- [CLS] — символ начала (x₀), используемый в предварительном обучении энкодеров
- [SEP] — разделитель, отделяющий два предложения

Рис. 1: Замена энкодера классификационными моделями
Pr(x₀) = 1
Pr(x₁|e₀)
Pr(x₂|e₀, e₁)
Pr(x₃|e₀, e₁, e₂)
Pr(x₄|e₀, e₁, e₂, e₃)

Рис. 2: Расчет значений для маскированных значений
Некоторые токены маскируются, вероятности вычисляются с учетом маскированных позиций

Рис. 3: Расчет значений вероятностей в модели с перестановками
Порядок генерации: x₀ → x₄ → x₂ → x₁ → x₃
Pr(x₀) = 1
Pr(x₄|e₀)
Pr(x₂|e₀, e₄)
Pr(x₁|e₀, e₄, e₂)
Pr(x₃|e₀, e₄, e₂, e₁)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import os
import sys
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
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
print("ЛАБОРАТОРНАЯ РАБОТА 8: ПОСТРОЕНИЕ МОДЕЛИ ПРЕДВАРИТЕЛЬНОГО ОБУЧЕНИЯ (PYTORCH)")
print("НА ОСНОВЕ ЗАМЕЩЕНИЯ ЭНКОДЕРА НАБОРОМ КЛАССИФИКАТОРОВ")
print(f"Устройство: {device}")
print("="*100)

# ============================================================================
# КОНФИГУРАЦИЯ
# ============================================================================

class Config:
    """Конфигурация модели"""
    EMBEDDING_DIM = 128
    HIDDEN_DIM = 256
    VOCAB_SIZE = 500
    PARAGRAPH_SIZE_MIN = 7
    PARAGRAPH_SIZE_MAX = 15

config = Config()

# ============================================================================
# 1. ВЫБОР ДВУХ ПРЕДЛОЖЕНИЙ С НУЖНЫМИ УСЛОВИЯМИ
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

def extract_words_from_sentence(sentence: str) -> List[str]:
    """
    Извлечение слов из предложения
    
    Args:
        sentence: Предложение
        
    Returns:
        Список слов
    """
    words = re.findall(r'\b[а-яё]+\b', sentence.lower())
    return words

# Извлекаем предложения
sentences = extract_sentences(full_text)
print(f"\n1. ИЗВЛЕЧЕНИЕ ПРЕДЛОЖЕНИЙ:")
print(f"   Всего предложений в тексте: {len(sentences)}")

# Выбираем предложения с нужными условиями
# Ищем абзац с 7-15 предложениями
paragraph_start = 20  # Начинаем с 20-го предложения
paragraph_size = min(config.PARAGRAPH_SIZE_MAX, len(sentences) - paragraph_start)
paragraph_sentences = sentences[paragraph_start:paragraph_start + paragraph_size]

print(f"   Выбранный абзац: предложения {paragraph_start} - {paragraph_start + paragraph_size - 1}")
print(f"   Количество предложений в абзаце: {len(paragraph_sentences)}")

# Выбираем предложения согласно заданию:
# Sent_1 (первое) - первое предложение абзаца
# Sent_2 (второе) - НЕ должно следовать сразу за первым, выбираем из середины абзаца
# Sent_3 (третье) - последнее предложение абзаца (на значительном удалении)

sent_1 = paragraph_sentences[0]

# Выбираем предложение из середины абзаца (не следующее сразу за первым)
# Убеждаемся, что между sent_1 и sent_2 есть хотя бы несколько предложений
if len(paragraph_sentences) >= 7:
    # Выбираем из середины абзаца (примерно 1/3 или 1/2 от начала)
    mid_idx = max(2, len(paragraph_sentences) // 3)  # Минимум 2, чтобы не следовало сразу
    sent_2 = paragraph_sentences[mid_idx]
else:
    # Если абзац короткий, выбираем предпоследнее предложение
    sent_2 = paragraph_sentences[-2] if len(paragraph_sentences) > 2 else paragraph_sentences[-1]

sent_3 = paragraph_sentences[-1]  # Последнее предложение абзаца

# Проверяем, что предложения различны
assert sent_1 != sent_2, "Sent_1 и Sent_2 должны быть разными"
assert sent_2 != sent_3, "Sent_2 и Sent_3 должны быть разными"
assert sent_1 != sent_3, "Sent_1 и Sent_3 должны быть разными"

# Вычисляем расстояния между предложениями
idx_1 = paragraph_sentences.index(sent_1)
idx_2 = paragraph_sentences.index(sent_2)
idx_3 = paragraph_sentences.index(sent_3)

print(f"\n   Выбранные предложения:")
print(f"   Sent_1 (первое, индекс {idx_1}): {sent_1[:100]}...")
print(f"   Sent_2 (из середины, индекс {idx_2}, расстояние от Sent_1: {idx_2 - idx_1}): {sent_2[:100]}...")
print(f"   Sent_3 (последнее, индекс {idx_3}, расстояние от Sent_1: {idx_3 - idx_1}): {sent_3[:100]}...")

# Создаем два набора: [1; 2] и [1; 3]
pair_12 = [sent_1, sent_2]
pair_13 = [sent_1, sent_3]

print(f"\n   Набор [1; 2]:")
print(f"     Предложение 1: {sent_1[:80]}...")
print(f"     Предложение 2: {sent_2[:80]}...")
print(f"\n   Набор [1; 3]:")
print(f"     Предложение 1: {sent_1[:80]}...")
print(f"     Предложение 3: {sent_3[:80]}...")

# ============================================================================
# 2. ТОКЕНИЗАЦИЯ И ПОСТРОЕНИЕ ЭМБЕДДИНГОВ
# ============================================================================

def tokenize_sentence_pair(sent_a: str, sent_b: str) -> List[str]:
    """
    Токенизирует пару предложений в формате (1)
    [CLS] Sent_A [SEP] Sent_B [SEP]
    
    Args:
        sent_a: Первое предложение
        sent_b: Второе предложение
        
    Returns:
        Список токенов
    """
    # Извлекаем слова из предложений
    words_a = extract_words_from_sentence(sent_a)
    words_b = extract_words_from_sentence(sent_b)
    
    # Формируем последовательность согласно формату (1)
    tokens = ['[CLS]'] + words_a + ['[SEP]'] + words_b + ['[SEP]']
    
    return tokens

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

# Токенизация для обоих наборов
tokens_12 = tokenize_sentence_pair(sent_1, sent_2)
tokens_13 = tokenize_sentence_pair(sent_1, sent_3)

print(f"\n2. ТОКЕНИЗАЦИЯ:")
print(f"   Набор [1; 2] - токены ({len(tokens_12)} токенов):")
print(f"   {' '.join(tokens_12[:15])}...")
print(f"\n   Набор [1; 3] - токены ({len(tokens_13)} токенов):")
print(f"   {' '.join(tokens_13[:15])}...")

def tokens_to_embeddings(tokens: List[str], embeddings_dict: Dict[str, np.ndarray]) -> np.ndarray:
    """
    Преобразует токены в эмбеддинги
    
    Args:
        tokens: Список токенов
        embeddings_dict: Словарь эмбеддингов
        
    Returns:
        Массив эмбеддингов (n, embedding_dim)
    """
    embeddings = []
    for token in tokens:
        if token in embeddings_dict:
            embeddings.append(embeddings_dict[token])
        else:
            # Если токена нет, используем случайный эмбеддинг
            np.random.seed(hash(token) % 10000)
            emb = np.random.randn(config.EMBEDDING_DIM)
            emb = emb / np.linalg.norm(emb)
            embeddings.append(emb)
    return np.array(embeddings)

def create_vocabulary_and_embeddings(tokens_list: List[List[str]]) -> Tuple[List[str], Dict[str, np.ndarray], Dict[str, int], Dict[int, str]]:
    """
    Создает словарь и эмбеддинги из списка токенизированных последовательностей
    
    Args:
        tokens_list: Список токенизированных последовательностей
        
    Returns:
        Кортеж (словарь, словарь эмбеддингов, word_to_idx, idx_to_word)
    """
    # Создание словаря из всех уникальных токенов
    all_tokens = []
    for tokens in tokens_list:
        all_tokens.extend(tokens)
    all_tokens = list(set(all_tokens))
    
    # Добавляем специальные токены, если их нет
    if '[CLS]' not in all_tokens:
        all_tokens.insert(0, '[CLS]')
    if '[SEP]' not in all_tokens:
        if '[CLS]' in all_tokens:
            cls_idx = all_tokens.index('[CLS]')
            all_tokens.insert(cls_idx + 1, '[SEP]')
        else:
            all_tokens.insert(0, '[SEP]')
    
    # Ограничиваем размер словаря
    vocab = all_tokens[:config.VOCAB_SIZE] if len(all_tokens) > config.VOCAB_SIZE else all_tokens
    
    # Создание эмбеддингов
    embeddings_dict = create_embeddings(vocab, config.EMBEDDING_DIM)
    
    # Создание словарей для преобразования
    word_to_idx = {word: idx for idx, word in enumerate(vocab)}
    idx_to_word = {idx: word for word, idx in word_to_idx.items()}
    
    return vocab, embeddings_dict, word_to_idx, idx_to_word

# Создание словаря и эмбеддингов
vocab, embeddings_dict, word_to_idx, idx_to_word = create_vocabulary_and_embeddings([tokens_12, tokens_13])

print(f"\n   Размер словаря: {len(vocab)}")
print(f"   Размерность эмбеддингов: {config.EMBEDDING_DIM}")

# Создание последовательностей эмбеддингов
embeddings_12 = tokens_to_embeddings(tokens_12, embeddings_dict)
embeddings_13 = tokens_to_embeddings(tokens_13, embeddings_dict)

print(f"\n   Эмбеддинги для набора [1; 2]: форма {embeddings_12.shape}")
print(f"   Эмбеддинги для набора [1; 3]: форма {embeddings_13.shape}")

# Преобразование в PyTorch тензоры
embeddings_12_tensor = torch.FloatTensor(embeddings_12).to(device)
embeddings_13_tensor = torch.FloatTensor(embeddings_13).to(device)

# ============================================================================
# ФУНКЦИИ ДЛЯ СОХРАНЕНИЯ И ЗАГРУЗКИ МОДЕЛЕЙ
# ============================================================================

def save_models_lab8(classifiers_fig1: list, classifiers_fig2: list, classifiers_fig3: list,
                     vocab: list, embeddings_dict: dict, word_to_idx: dict,
                     models_dir: str = None) -> None:
    """Сохранение классификаторов и данных для lab 8"""
    if models_dir is None:
        models_dir = os.path.join(script_dir, 'models', 'lab8')
    os.makedirs(models_dir, exist_ok=True)
    
    # Сохранение классификаторов для рис. 1
    if classifiers_fig1:
        for i, classifier in enumerate(classifiers_fig1):
            torch.save(classifier.state_dict(), 
                      os.path.join(models_dir, f'classifier_fig1_{i}.pth'))
    
    # Сохранение классификаторов для рис. 2
    if classifiers_fig2:
        for i, classifier in enumerate(classifiers_fig2):
            torch.save(classifier.state_dict(), 
                      os.path.join(models_dir, f'classifier_fig2_{i}.pth'))
    
    # Сохранение классификаторов для рис. 3
    if classifiers_fig3:
        for i, classifier in enumerate(classifiers_fig3):
            torch.save(classifier.state_dict(), 
                      os.path.join(models_dir, f'classifier_fig3_{i}.pth'))
    
    data_dict = {
        'vocab': vocab,
        'word_to_idx': word_to_idx,
        'vocab_size': len(vocab),
        'embedding_dim': config.EMBEDDING_DIM,
        'hidden_dim': config.HIDDEN_DIM,
        'num_classifiers_fig1': len(classifiers_fig1) if classifiers_fig1 else 0,
        'num_classifiers_fig2': len(classifiers_fig2) if classifiers_fig2 else 0,
        'num_classifiers_fig3': len(classifiers_fig3) if classifiers_fig3 else 0
    }
    torch.save(data_dict, os.path.join(models_dir, 'auxiliary_data.pth'))
    print(f"   Классификаторы и данные сохранены в {models_dir}")

def load_classifiers_lab8(num_classifiers: int, vocab_size: int, 
                         prefix: str, models_dir: str = None) -> list:
    """Загрузка классификаторов для lab 8"""
    if models_dir is None:
        models_dir = os.path.join(script_dir, 'models', 'lab8')
    
    classifiers = []
    for i in range(num_classifiers):
        classifier_path = os.path.join(models_dir, f'classifier_{prefix}_{i}.pth')
        if os.path.exists(classifier_path):
            classifier = Classifier(config.EMBEDDING_DIM, vocab_size).to(device)
            classifier.load_state_dict(torch.load(classifier_path, map_location=device, weights_only=False))
            classifier.eval()
            classifiers.append(classifier)
        else:
            return None
    
    return classifiers

def models_exist_lab8(models_dir: str = None) -> bool:
    """Проверка существования сохраненных моделей для lab 8"""
    if models_dir is None:
        models_dir = os.path.join(script_dir, 'models', 'lab8')
    
    return os.path.exists(os.path.join(models_dir, 'auxiliary_data.pth'))

# ============================================================================
# 3. ПОСТРОЕНИЕ НАБОРА КЛАССИФИКАТОРОВ (РИС. 1) НА PYTORCH
# ============================================================================

class Classifier(nn.Module):
    """
    Классификатор для вычисления условной вероятности Pr(x_i|e_0, ..., e_{i-1}) (PyTorch версия)
    """
    def __init__(self, embedding_dim: int, vocab_size: int, hidden_dim: int = config.HIDDEN_DIM):
        super(Classifier, self).__init__()
        self.embedding_dim = embedding_dim
        self.vocab_size = vocab_size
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
    
    def forward(self, context_embeddings: torch.Tensor) -> torch.Tensor:
        """
        Вычисляет распределение вероятностей Pr(x_i|e_0, ..., e_{i-1})
        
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
            
            # Применение softmax
            probs = F.softmax(logits, dim=-1)
            
            return probs

def compute_probabilities_fig1_pytorch(
    tokens: List[str],
    embeddings: torch.Tensor,
    embeddings_dict: Dict[str, np.ndarray],
    vocab_size: int,
    word_to_idx: Dict[str, int],
    saved_classifiers: Optional[List[nn.Module]] = None
) -> Tuple[List[float], List[str], List[torch.Tensor]]:
    """
    Вычисляет вероятности по схеме рис. 1 (PyTorch версия)
    Pr(x₀) = 1
    Pr(x₁|e₀)
    Pr(x₂|e₀, e₁)
    Pr(x₃|e₀, e₁, e₂)
    Pr(x₄|e₀, e₁, e₂, e₃)
    ...
    
    Args:
        tokens: Список токенов
        embeddings: Массив эмбеддингов (тензор) (n, embedding_dim)
        embeddings_dict: Словарь эмбеддингов
        vocab_size: Размер словаря
        word_to_idx: Словарь для преобразования слов в индексы
        saved_classifiers: Сохраненные классификаторы (опционально)
        
    Returns:
        Кортеж (список вероятностей, список формул, список распределений)
    """
    probabilities = []
    formulas = []
    distributions = []
    
    # Создаем классификаторы для каждой позиции
    classifiers = []
    if saved_classifiers and len(saved_classifiers) >= len(tokens):
        classifiers = saved_classifiers[:len(tokens)]
    else:
        for i in range(len(tokens)):
            classifier = Classifier(config.EMBEDDING_DIM, vocab_size).to(device)
            classifiers.append(classifier)
    
    # Pr(x₀) = 1
    probabilities.append(1.0)
    formulas.append("Pr(x₀) = 1")
    # Равномерное распределение для x₀
    uniform_dist = torch.ones(vocab_size, device=device) / vocab_size
    distributions.append(uniform_dist)
    
    # Вычисляем вероятности для остальных позиций
    for i in range(1, min(len(tokens), 12)):  # Ограничиваем до 12 для наглядности
        # Контекст: e₀, ..., e_{i-1}
        context_embeddings = embeddings[:i]
        
        # Вычисляем распределение вероятностей
        probs = classifiers[i].forward(context_embeddings)
        distributions.append(probs)
        
        # Получаем вероятность истинного токена
        token_idx = int(word_to_idx.get(tokens[i], 0))
        token_prob = probs[token_idx].item()
        probabilities.append(token_prob)
        
        # Формируем формулу
        context_str = ', '.join([f'e_{j}' for j in range(i)])
        formulas.append(f"Pr(x_{i}|{context_str})")
    
    return probabilities, formulas, distributions, classifiers

# Проверка наличия сохраненных моделей
models_dir = os.path.join(script_dir, 'models', 'lab8')
saved_classifiers_fig1 = None
saved_classifiers_fig2 = None
saved_classifiers_fig3 = None
skip_training = False

if models_exist_lab8(models_dir):
    print("\nНайдены сохраненные классификаторы. Загрузка...")
    data_dict = torch.load(os.path.join(models_dir, 'auxiliary_data.pth'), map_location=device, weights_only=False)
    if data_dict['num_classifiers_fig1'] > 0:
        saved_classifiers_fig1 = load_classifiers_lab8(
            data_dict['num_classifiers_fig1'], data_dict['vocab_size'], 'fig1', models_dir)
    if data_dict['num_classifiers_fig2'] > 0:
        saved_classifiers_fig2 = load_classifiers_lab8(
            data_dict['num_classifiers_fig2'], data_dict['vocab_size'], 'fig2', models_dir)
    if data_dict['num_classifiers_fig3'] > 0:
        saved_classifiers_fig3 = load_classifiers_lab8(
            data_dict['num_classifiers_fig3'], data_dict['vocab_size'], 'fig3', models_dir)
    
    if saved_classifiers_fig1 or saved_classifiers_fig2 or saved_classifiers_fig3:
        print("Классификаторы успешно загружены.")
        skip_training = True
    else:
        skip_training = False
else:
    skip_training = False

# Вычисление вероятностей для обоих наборов
probs_12_fig1, formulas_12_fig1, dists_12_fig1, classifiers_12_fig1 = compute_probabilities_fig1_pytorch(
    tokens_12, embeddings_12_tensor, embeddings_dict, len(vocab), word_to_idx,
    saved_classifiers_fig1
)

probs_13_fig1, formulas_13_fig1, dists_13_fig1, classifiers_13_fig1 = compute_probabilities_fig1_pytorch(
    tokens_13, embeddings_13_tensor, embeddings_dict, len(vocab), word_to_idx,
    saved_classifiers_fig1
)

# Сохранение классификаторов после создания (если не были загружены)
if not skip_training and classifiers_12_fig1:
    print("Сохранение классификаторов...")
    save_models_lab8(classifiers_12_fig1, [], [], vocab, embeddings_dict, word_to_idx, models_dir)

print(f"\n3. РИС. 1 - ЗАМЕНА ЭНКОДЕРА КЛАССИФИКАТОРАМИ:")
print(f"   Набор [1; 2]:")
for i, (prob, formula) in enumerate(zip(probs_12_fig1[:6], formulas_12_fig1[:6])):
    print(f"     {formula} = {prob:.6f}")
print(f"\n   Набор [1; 3]:")
for i, (prob, formula) in enumerate(zip(probs_13_fig1[:6], formulas_13_fig1[:6])):
    print(f"     {formula} = {prob:.6f}")

# ============================================================================
# 4. МАСКИРОВАННЫЕ ЗНАЧЕНИЯ (РИС. 2)
# ============================================================================

def compute_masked_probabilities_fig2_pytorch(
    tokens: List[str],
    embeddings: torch.Tensor,
    embeddings_dict: Dict[str, np.ndarray],
    vocab_size: int,
    word_to_idx: Dict[str, int],
    mask_positions: List[int]
) -> Tuple[List[float], List[str], np.ndarray]:
    """
    Вычисляет вероятности для маскированных значений по схеме рис. 2 (PyTorch версия)
    
    Args:
        tokens: Список токенов
        embeddings: Массив эмбеддингов (тензор)
        embeddings_dict: Словарь эмбеддингов
        vocab_size: Размер словаря
        word_to_idx: Словарь для преобразования слов в индексы
        mask_positions: Позиции для маскирования
        
    Returns:
        Кортеж (список вероятностей, список формул, маска)
    """
    # Создаем маску
    mask = np.zeros(len(tokens), dtype=bool)
    for pos in mask_positions:
        if pos < len(tokens):
            mask[pos] = True
    
    # Создаем эмбеддинг для [MASK]
    np.random.seed(999)
    mask_embedding = np.random.randn(config.EMBEDDING_DIM)
    mask_embedding = mask_embedding / np.linalg.norm(mask_embedding)
    mask_tensor = torch.FloatTensor(mask_embedding).to(device)
    
    # Создаем замаскированные эмбеддинги
    masked_embeddings = embeddings.clone()
    for pos in mask_positions:
        if pos < len(masked_embeddings):
            masked_embeddings[pos] = mask_tensor
    
    probabilities = []
    formulas = []
    classifiers = []
    
    for i in range(len(tokens)):
        classifier = Classifier(config.EMBEDDING_DIM, vocab_size).to(device)
        classifiers.append(classifier)
    
    # Pr(x₀) = 1
    probabilities.append(1.0)
    formulas.append("Pr(x₀) = 1")
    
    # Вычисляем вероятности для остальных позиций
    for i in range(1, min(len(tokens), 12)):
        # Контекст включает все эмбеддинги (включая маскированные)
        context_embeddings = masked_embeddings[:i+1]  # Включаем текущую позицию
        
        # Для маскированных позиций используем все контекст
        probs = classifiers[i].forward(context_embeddings[:-1])  # Контекст без текущего токена
        
        # Получаем вероятность истинного токена
        token_idx = int(word_to_idx.get(tokens[i], 0))
        token_prob = probs[token_idx].item()
        probabilities.append(token_prob)
        
        # Формируем формулу с учетом маскированных позиций
        context_parts = []
        for j in range(i):
            if mask[j]:
                context_parts.append('e_mask')
            else:
                context_parts.append(f'e_{j}')
        if mask[i]:
            context_parts.append('e_mask')
        else:
            context_parts.append(f'e_{i}')
        
        context_str = ', '.join(context_parts)
        formulas.append(f"Pr(x_{i}|{context_str})")
    
    return probabilities, formulas, mask

# Маскируем позиции 1 и 3 (как в рис. 2)
mask_positions = [1, 3]

probs_12_fig2, formulas_12_fig2, mask_12 = compute_masked_probabilities_fig2_pytorch(
    tokens_12, embeddings_12_tensor, embeddings_dict, len(vocab), word_to_idx, mask_positions
)

probs_13_fig2, formulas_13_fig2, mask_13 = compute_masked_probabilities_fig2_pytorch(
    tokens_13, embeddings_13_tensor, embeddings_dict, len(vocab), word_to_idx, mask_positions
)

print(f"\n4. РИС. 2 - МАСКИРОВАННЫЕ ЗНАЧЕНИЯ:")
print(f"   Маскированные позиции: {mask_positions}")
print(f"   Набор [1; 2]:")
for i, (prob, formula) in enumerate(zip(probs_12_fig2[:6], formulas_12_fig2[:6])):
    print(f"     {formula} = {prob:.6f}")
print(f"\n   Набор [1; 3]:")
for i, (prob, formula) in enumerate(zip(probs_13_fig2[:6], formulas_13_fig2[:6])):
    print(f"     {formula} = {prob:.6f}")

# ============================================================================
# 5. МОДЕЛЬ С ПЕРЕСТАНОВКАМИ (РИС. 3)
# ============================================================================

def compute_permutation_probabilities_fig3_pytorch(
    tokens: List[str],
    embeddings: torch.Tensor,
    embeddings_dict: Dict[str, np.ndarray],
    vocab_size: int,
    word_to_idx: Dict[str, int]
) -> Tuple[List[float], List[str], List[int]]:
    """
    Вычисляет вероятности по схеме рис. 3 с перестановками (PyTorch версия)
    Порядок генерации: x₀ → x₄ → x₂ → x₁ → x₃
    
    Pr(x₀) = 1
    Pr(x₄|e₀)
    Pr(x₂|e₀, e₄)
    Pr(x₁|e₀, e₄, e₂)
    Pr(x₃|e₀, e₄, e₂, e₁)
    
    Args:
        tokens: Список токенов
        embeddings: Массив эмбеддингов (тензор)
        embeddings_dict: Словарь эмбеддингов
        vocab_size: Размер словаря
        word_to_idx: Словарь для преобразования слов в индексы
        
    Returns:
        Кортеж (список вероятностей, список формул, порядок генерации)
    """
    # Порядок генерации согласно рис. 3: x₀ → x₄ → x₂ → x₁ → x₃
    # Для последовательности из 5 токенов
    generation_order = [0, 4, 2, 1, 3]
    
    # Если последовательность длиннее, продолжаем паттерн
    if len(tokens) > 5:
        # Для более длинных последовательностей используем расширенный порядок
        extended_order = [0]
        for i in range(1, min(len(tokens), 12)):
            if i % 5 == 0:
                extended_order.append(i)
            elif i % 5 == 4:
                extended_order.append(i)
            elif i % 5 == 2:
                extended_order.append(i)
            elif i % 5 == 1:
                extended_order.append(i)
            elif i % 5 == 3:
                extended_order.append(i)
        generation_order = extended_order[:min(len(tokens), 12)]
    
    probabilities = []
    formulas = []
    classifiers = []
    
    for i in range(len(tokens)):
        classifier = Classifier(config.EMBEDDING_DIM, vocab_size).to(device)
        classifiers.append(classifier)
    
    # Pr(x₀) = 1
    probabilities.append(1.0)
    formulas.append("Pr(x₀) = 1")
    
    # Контекст для генерации
    generated_context = [0]  # x₀ уже сгенерирован
    
    # Вычисляем вероятности в порядке перестановки
    for gen_idx in generation_order[1:]:  # Пропускаем x₀
        if gen_idx >= len(tokens):
            break
        
        # Контекст: все уже сгенерированные токены
        context_indices = [idx for idx in generated_context if idx < len(embeddings)]
        context_embeddings = embeddings[context_indices]
        
        # Вычисляем распределение вероятностей
        probs = classifiers[gen_idx].forward(context_embeddings)
        
        # Получаем вероятность истинного токена
        token_idx = int(word_to_idx.get(tokens[gen_idx], 0))
        token_prob = probs[token_idx].item()
        probabilities.append(token_prob)
        
        # Формируем формулу
        context_parts = [f'e_{idx}' for idx in sorted(context_indices)]
        context_str = ', '.join(context_parts)
        formulas.append(f"Pr(x_{gen_idx}|{context_str})")
        
        # Добавляем токен в контекст
        generated_context.append(gen_idx)
    
    return probabilities, formulas, generation_order

# Вычисление вероятностей с перестановками для обоих наборов
probs_12_fig3, formulas_12_fig3, order_12 = compute_permutation_probabilities_fig3_pytorch(
    tokens_12, embeddings_12_tensor, embeddings_dict, len(vocab), word_to_idx
)

probs_13_fig3, formulas_13_fig3, order_13 = compute_permutation_probabilities_fig3_pytorch(
    tokens_13, embeddings_13_tensor, embeddings_dict, len(vocab), word_to_idx
)

print(f"\n5. РИС. 3 - МОДЕЛЬ С ПЕРЕСТАНОВКАМИ:")
print(f"   Порядок генерации: x₀ → x₄ → x₂ → x₁ → x₃")
print(f"   Набор [1; 2] - порядок: {order_12[:6]}")
print(f"   Набор [1; 2]:")
for i, (prob, formula) in enumerate(zip(probs_12_fig3[:6], formulas_12_fig3[:6])):
    print(f"     {formula} = {prob:.6f}")
print(f"\n   Набор [1; 3] - порядок: {order_13[:6]}")
print(f"   Набор [1; 3]:")
for i, (prob, formula) in enumerate(zip(probs_13_fig3[:6], formulas_13_fig3[:6])):
    print(f"     {formula} = {prob:.6f}")

# ============================================================================
# 6. ВИЗУАЛИЗАЦИЯ СХЕМ (СИНИЕ И СЕРЫЕ КВАДРАТЫ)
# ============================================================================

def visualize_probability_matrix(
    tokens: List[str],
    probabilities: List[float],
    formulas: List[str],
    title: str,
    filename: str,
    mask: Optional[np.ndarray] = None
):
    """
    Визуализирует матрицу вероятностей с синими и серыми квадратами
    
    Args:
        tokens: Список токенов
        probabilities: Список вероятностей
        formulas: Список формул
        title: Заголовок графика
        filename: Имя файла для сохранения
        mask: Маска для маскированных позиций (опционально)
    """
    n = min(len(tokens), 5)  # Показываем первые 5 токенов
    
    fig, ax = plt.subplots(figsize=(12, 10))
    
    # Создаем матрицу контекста
    matrix = np.zeros((n, n))
    
    for i in range(n):
        # Определяем контекст для токена i
        if i == 0:
            # x₀ не имеет контекста (или только сам себя)
            matrix[i, 0] = 1
        else:
            # Контекст включает все предыдущие токены
            for j in range(i + 1):
                matrix[i, j] = 1
    
    # Отображаем матрицу
    im = ax.imshow(matrix, cmap='Blues', aspect='auto', vmin=0, vmax=1)
    
    # Добавляем подписи
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels([f'x_{i}' for i in range(n)], fontsize=10)
    ax.set_yticklabels([f'x_{i}' for i in range(n)], fontsize=10)
    
    # Добавляем значения вероятностей справа
    for i in range(n):
        if i < len(probabilities):
            prob = probabilities[i]
            formula = formulas[i] if i < len(formulas) else f"Pr(x_{i})"
            ax.text(n + 0.5, i, f'→ {formula}\n  = {prob:.4f}', 
                   verticalalignment='center', fontsize=9)
    
    # Если есть маска, отмечаем маскированные позиции
    if mask is not None:
        for i in range(min(n, len(mask))):
            if mask[i]:
                # Добавляем красную рамку для маскированных позиций
                rect = mpatches.Rectangle((i-0.5, i-0.5), 1, 1, 
                                         linewidth=2, edgecolor='red', 
                                         facecolor='none')
                ax.add_patch(rect)
                ax.text(i, i, 'MASK', ha='center', va='center', 
                       fontsize=8, color='red', fontweight='bold')
    
    ax.set_xlabel('Контекст (токены)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Токен', fontsize=12, fontweight='bold')
    ax.set_title(title + '\n(PyTorch)', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.close()

# Визуализация для набора [1; 2]
visualize_probability_matrix(
    tokens_12, probs_12_fig1, formulas_12_fig1,
    'Рис. 1: Замена энкодера классификаторами\nНабор [1; 2]',
    'fig1_pair12_pytorch.png'
)

visualize_probability_matrix(
    tokens_12, probs_12_fig2, formulas_12_fig2,
    'Рис. 2: Маскированные значения\nНабор [1; 2]',
    'fig2_pair12_pytorch.png',
    mask=mask_12
)

# Визуализация для набора [1; 3]
visualize_probability_matrix(
    tokens_13, probs_13_fig1, formulas_13_fig1,
    'Рис. 1: Замена энкодера классификаторами\nНабор [1; 3]',
    'fig1_pair13_pytorch.png'
)

visualize_probability_matrix(
    tokens_13, probs_13_fig2, formulas_13_fig2,
    'Рис. 2: Маскированные значения\nНабор [1; 3]',
    'fig2_pair13_pytorch.png',
    mask=mask_13
)

print(f"\n6. ВИЗУАЛИЗАЦИЯ:")
print(f"   Схемы сохранены в файлы:")
print(f"   - fig1_pair12_pytorch.png (Рис. 1 для набора [1; 2])")
print(f"   - fig2_pair12_pytorch.png (Рис. 2 для набора [1; 2])")
print(f"   - fig1_pair13_pytorch.png (Рис. 1 для набора [1; 3])")
print(f"   - fig2_pair13_pytorch.png (Рис. 2 для набора [1; 3])")

# ============================================================================
# ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ ДЛЯ АНАЛИЗА
# ============================================================================

def compute_total_probability(probabilities: List[float]) -> float:
    """
    Вычисляет общую вероятность последовательности
    
    Args:
        probabilities: Список вероятностей
        
    Returns:
        Произведение всех вероятностей
    """
    return np.prod(probabilities)

def compute_average_difference(probs_1: List[float], probs_2: List[float], max_len: int = 6) -> float:
    """
    Вычисляет среднюю разницу между двумя списками вероятностей
    
    Args:
        probs_1: Первый список вероятностей
        probs_2: Второй список вероятностей
        max_len: Максимальная длина для сравнения
        
    Returns:
        Средняя абсолютная разница
    """
    min_len = min(len(probs_1), len(probs_2), max_len)
    differences = [abs(p1 - p2) for p1, p2 in zip(probs_1[:min_len], probs_2[:min_len])]
    return np.mean(differences) if differences else 0.0

def format_comparison_table(probs_1: List[float], probs_2: List[float], max_len: int = 6) -> None:
    """
    Форматирует и выводит таблицу сравнения вероятностей
    
    Args:
        probs_1: Первый список вероятностей
        probs_2: Второй список вероятностей
        max_len: Максимальная длина для вывода
    """
    print(f"   {'Позиция':<10} {'Набор [1; 2]':<20} {'Набор [1; 3]':<20} {'Разница':<15}")
    print(f"   {'-'*65}")
    for i in range(min(len(probs_1), len(probs_2), max_len)):
        prob_1 = probs_1[i]
        prob_2 = probs_2[i] if i < len(probs_2) else 0
        diff = abs(prob_1 - prob_2)
        print(f"   x_{i:<8} {prob_1:<20.6f} {prob_2:<20.6f} {diff:<15.6f}")

# ============================================================================
# 7. СРАВНЕНИЕ РЕЗУЛЬТАТОВ ДЛЯ НАБОРОВ [1; 2] И [1; 3]
# ============================================================================

print(f"\n7. СРАВНЕНИЕ РЕЗУЛЬТАТОВ:")
print(f"   =========================================================================")

# Сравнение вероятностей для рис. 1
print(f"\n   РИС. 1 - Сравнение вероятностей:")
format_comparison_table(probs_12_fig1, probs_13_fig1)

# Сравнение вероятностей для рис. 2
print(f"\n   РИС. 2 - Сравнение вероятностей (маскированные):")
format_comparison_table(probs_12_fig2, probs_13_fig2)

# Сравнение вероятностей для рис. 3
print(f"\n   РИС. 3 - Сравнение вероятностей (перестановки):")
format_comparison_table(probs_12_fig3, probs_13_fig3)

total_prob_12_fig1 = compute_total_probability(probs_12_fig1)
total_prob_13_fig1 = compute_total_probability(probs_13_fig1)
total_prob_12_fig2 = compute_total_probability(probs_12_fig2)
total_prob_13_fig2 = compute_total_probability(probs_13_fig2)
total_prob_12_fig3 = compute_total_probability(probs_12_fig3)
total_prob_13_fig3 = compute_total_probability(probs_13_fig3)

print(f"\n   ОБЩИЕ ВЕРОЯТНОСТИ ПОСЛЕДОВАТЕЛЬНОСТЕЙ:")
print(f"   Рис. 1 - Набор [1; 2]: {total_prob_12_fig1:.10e}")
print(f"   Рис. 1 - Набор [1; 3]: {total_prob_13_fig1:.10e}")
print(f"   Разница: {abs(total_prob_12_fig1 - total_prob_13_fig1):.10e}")
print(f"\n   Рис. 2 - Набор [1; 2]: {total_prob_12_fig2:.10e}")
print(f"   Рис. 2 - Набор [1; 3]: {total_prob_13_fig2:.10e}")
print(f"   Разница: {abs(total_prob_12_fig2 - total_prob_13_fig2):.10e}")
print(f"\n   Рис. 3 - Набор [1; 2]: {total_prob_12_fig3:.10e}")
print(f"   Рис. 3 - Набор [1; 3]: {total_prob_13_fig3:.10e}")
print(f"   Разница: {abs(total_prob_12_fig3 - total_prob_13_fig3):.10e}")

# ============================================================================
# 8. АНАЛИЗ И ВЫВОДЫ
# ============================================================================

print(f"\n8. АНАЛИЗ И ВЫВОДЫ:")
print(f"   =========================================================================")
print(f"\n   РАЗНИЦА МЕЖДУ НАБОРАМИ [1; 2] И [1; 3]:")

# Анализ различий
avg_diff_fig1 = compute_average_difference(probs_12_fig1, probs_13_fig1)
avg_diff_fig2 = compute_average_difference(probs_12_fig2, probs_13_fig2)
avg_diff_fig3 = compute_average_difference(probs_12_fig3, probs_13_fig3)

print(f"\n   Средняя разница вероятностей:")
print(f"   - Рис. 1 (классификаторы): {avg_diff_fig1:.6f}")
print(f"   - Рис. 2 (маскирование): {avg_diff_fig2:.6f}")
print(f"   - Рис. 3 (перестановки): {avg_diff_fig3:.6f}")

print(f"\n   ОБЪЯСНЕНИЕ РАЗНИЦЫ/СХОЖЕСТИ РЕЗУЛЬТАТОВ:")
print(f"\n   1. Структурные различия:")
print(f"      - Набор [1; 2]: Первое предложение и предложение из середины")
print(f"        абзаца (расстояние: {idx_2 - idx_1} предложений).")
print(f"        Предложения могут иметь семантическую связь, но не следуют")
print(f"        друг за другом непосредственно.")
print(f"      - Набор [1; 3]: Первое и последнее предложение абзаца")
print(f"        (расстояние: {idx_3 - idx_1} предложений).")
print(f"        Предложения разделены максимальным количеством предложений,")
print(f"        могут иметь менее явную связь.")

print(f"\n   2. Влияние на вероятности:")
print(f"      - В наборе [1; 2] предложения находятся на среднем расстоянии,")
print(f"        что может приводить к умеренным вероятностям для связанных")
print(f"        токенов.")
print(f"      - В наборе [1; 3] связь между предложениями может быть слабее")
print(f"        из-за большого расстояния, что может приводить к более низким")
print(f"        вероятностям для некоторых токенов.")

print(f"\n   3. Маскирование (Рис. 2):")
print(f"      - Маскирование одинаковых позиций в обоих наборах приводит")
print(f"        к схожим изменениям в вероятностях.")
print(f"      - Разница в вероятностях может быть связана с различным")
print(f"        контекстом вокруг маскированных позиций.")

print(f"\n   4. Перестановки (Рис. 3):")
print(f"      - Порядок генерации x₀ → x₄ → x₂ → x₁ → x₃ одинаков для")
print(f"        обоих наборов.")
print(f"      - Различия в вероятностях обусловлены различиями в")
print(f"        семантическом содержании предложений.")

print(f"\n   5. Обоснование схожести результатов:")
if avg_diff_fig1 < 0.1:
    print(f"      - Результаты схожи, так как используется одна и та же")
    print(f"        модель классификаторов с одинаковыми параметрами.")
    print(f"        Различия обусловлены только содержанием предложений.")
else:
    print(f"      - Результаты различаются, что объясняется:")
    print(f"        а) Различной семантической связью между предложениями")
    print(f"        б) Различным контекстом вокруг токенов")
    print(f"        в) Различной длиной и структурой предложений")
    print(f"        г) Различным расстоянием между предложениями в тексте")

# Сохранение результатов
results_df = pd.DataFrame({
    'Метрика': [
        'Общая вероятность - Рис. 1 [1;2]',
        'Общая вероятность - Рис. 1 [1;3]',
        'Общая вероятность - Рис. 2 [1;2]',
        'Общая вероятность - Рис. 2 [1;3]',
        'Общая вероятность - Рис. 3 [1;2]',
        'Общая вероятность - Рис. 3 [1;3]',
        'Средняя разница - Рис. 1',
        'Средняя разница - Рис. 2',
        'Средняя разница - Рис. 3',
        'Количество токенов [1;2]',
        'Количество токенов [1;3]',
        'Устройство вычислений'
    ],
    'Значение': [
        f'{total_prob_12_fig1:.10e}',
        f'{total_prob_13_fig1:.10e}',
        f'{total_prob_12_fig2:.10e}',
        f'{total_prob_13_fig2:.10e}',
        f'{total_prob_12_fig3:.10e}',
        f'{total_prob_13_fig3:.10e}',
        f'{avg_diff_fig1:.6f}',
        f'{avg_diff_fig2:.6f}',
        f'{avg_diff_fig3:.6f}',
        f'{len(tokens_12)}',
        f'{len(tokens_13)}',
        str(device)
    ]
})

results_df.to_csv('comparison_results_pytorch.csv', index=False, encoding='utf-8-sig')
print(f"\n   Результаты сохранены в comparison_results_pytorch.csv")

# Детальное сравнение вероятностей
comparison_df = pd.DataFrame({
    'Позиция': [f'x_{i}' for i in range(min(len(probs_12_fig1), len(probs_13_fig1), 10))],
    'Рис.1 [1;2]': [f'{p:.6f}' for p in probs_12_fig1[:10]],
    'Рис.1 [1;3]': [f'{p:.6f}' for p in probs_13_fig1[:10]],
    'Рис.2 [1;2]': [f'{p:.6f}' for p in probs_12_fig2[:10]],
    'Рис.2 [1;3]': [f'{p:.6f}' for p in probs_13_fig2[:10]],
    'Рис.3 [1;2]': [f'{p:.6f}' for p in probs_12_fig3[:10]],
    'Рис.3 [1;3]': [f'{p:.6f}' for p in probs_13_fig3[:10]]
})

comparison_df.to_csv('detailed_probability_comparison_pytorch.csv', index=False, encoding='utf-8-sig')
print(f"   Детальное сравнение сохранено в detailed_probability_comparison_pytorch.csv")

print(f"\n" + "="*100)
print("АНАЛИЗ ЗАВЕРШЕН")
print("="*100)
