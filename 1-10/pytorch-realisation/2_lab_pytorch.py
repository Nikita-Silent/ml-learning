"""
Анализ токенизации и классификации текста на основе формул (PyTorch реализация)
Формула (1.1): H = Encode_θ(x)
Формула (1.2): Pr_{ω,θ̂}(* | x) = Classify_ω(H) = Classify_ω(Encode_θ̂(x))
Формула (1.3): F_{ω̃,ϑ}(x_new) = [Pr(positive|x_new) Pr(negative|x_new) Pr(neutral|x_new)]
"""

import sys

# Проверка зависимостей
try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    import torch.nn.functional as F
except ImportError as e:
    print("ОШИБКА: Не установлен PyTorch")
    print("Установите PyTorch командой: pip install torch")
    sys.exit(1)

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
    from sklearn.metrics import confusion_matrix
except ImportError as e:
    print("ОШИБКА: Не установлен scikit-learn")
    print("Установите scikit-learn командой: pip install scikit-learn")
    sys.exit(1)

import time
import re
import os
from collections import Counter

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
print("ЛАБОРАТОРНАЯ РАБОТА 2: АНАЛИЗ ТОКЕНИЗАЦИИ И КЛАССИФИКАЦИИ (PYTORCH)")
print(f"Устройство: {device}")
print("="*100)

# Чтение текста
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

# ============================================================================
# 1. ТОКЕНИЗАЦИЯ И СОЗДАНИЕ ЭМБЕДДИНГОВ
# ============================================================================

def extract_words(text: str) -> list:
    """Извлечение слов из текста"""
    words = re.findall(r'\b[а-яё]+\b', text.lower())
    return words

def tokenize_text(text: str) -> list:
    """Токенизация текста на слова"""
    words = extract_words(text)
    return words

def create_embeddings(words_list: list, dim: int = 250) -> dict:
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

# Берем ровно 250 уникальных слов
unique_words = unique_words[:250]
print(f"   Используем {len(unique_words)} уникальных слов для эмбеддингов")

# Создание эмбеддингов (размерность 250)
embedding_dim = 250
embeddings_dict = create_embeddings(unique_words, embedding_dim)

# Создание матрицы эмбеддингов H (согласно формуле 1.1)
# H имеет форму: (количество слов, размерность эмбеддинга) = (250, 250)
H_embeddings = np.array([embeddings_dict[word] for word in unique_words])
print(f"   Форма матрицы эмбеддингов H: {H_embeddings.shape}")

# Преобразование в PyTorch тензоры
H_embeddings_tensor = torch.FloatTensor(H_embeddings).to(device)

# ============================================================================
# ОПРЕДЕЛЕНИЕ КЛАССОВ МОДЕЛЕЙ
# ============================================================================

class EncoderModel(nn.Module):
    """
    Модель кодировщика Encoder_θ для формулы (1.1)
    """
    def __init__(self, input_dim: int, output_dim: int = 1):
        super(EncoderModel, self).__init__()
        self.linear = nn.Linear(input_dim, output_dim, bias=True)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Прямой проход кодировщика
        x: входные данные (batch_size, input_dim)
        Возвращает: выход (batch_size, output_dim)
        """
        return self.linear(x)

class ClassifierModel(nn.Module):
    """
    Классификатор Classify_ω для формулы (1.2)
    """
    def __init__(self, input_dim: int, num_classes: int = 3):
        super(ClassifierModel, self).__init__()
        self.linear = nn.Linear(input_dim, num_classes, bias=True)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Прямой проход классификатора
        x: входные данные (batch_size, input_dim)
        Возвращает: логиты (batch_size, num_classes)
        """
        return self.linear(x)

# ============================================================================
# ФУНКЦИИ ДЛЯ СОХРАНЕНИЯ И ЗАГРУЗКИ МОДЕЛЕЙ
# ============================================================================

def save_models(encoder_models: list, classifier_model: nn.Module,
                encoder_models_non_token: list, classifier_model_non_token: nn.Module,
                unique_words: list, H_embeddings: np.ndarray,
                y_encode_tensor: torch.Tensor, y_labels_tensor: torch.Tensor,
                non_tokenized_embeddings: np.ndarray,
                models_dir: str = None) -> None:
    """
    Сохранение всех обученных моделей и вспомогательных данных
    
    Параметры:
    - encoder_models: список моделей кодировщика для токенизированных данных
    - classifier_model: модель классификатора для токенизированных данных
    - encoder_models_non_token: список моделей кодировщика для нетокенизированных данных
    - classifier_model_non_token: модель классификатора для нетокенизированных данных
    - unique_words: список уникальных слов
    - H_embeddings: матрица эмбеддингов
    - y_encode_tensor: тензор целевых значений для кодировщика
    - y_labels_tensor: тензор меток классов
    - non_tokenized_embeddings: эмбеддинги нетокенизированных данных
    - models_dir: директория для сохранения (по умолчанию models/ в директории скрипта)
    """
    if models_dir is None:
        models_dir = os.path.join(script_dir, 'models')
    
    os.makedirs(models_dir, exist_ok=True)
    
    # Сохранение моделей кодировщика для токенизированных данных
    encoder_dir = os.path.join(models_dir, 'encoder_models')
    os.makedirs(encoder_dir, exist_ok=True)
    for i, model in enumerate(encoder_models):
        torch.save(model.state_dict(), os.path.join(encoder_dir, f'encoder_{i}.pth'))
    
    # Сохранение модели классификатора для токенизированных данных
    torch.save(classifier_model.state_dict(), 
               os.path.join(models_dir, 'classifier_model.pth'))
    
    # Сохранение моделей кодировщика для нетокенизированных данных
    encoder_non_token_dir = os.path.join(models_dir, 'encoder_models_non_token')
    os.makedirs(encoder_non_token_dir, exist_ok=True)
    for i, model in enumerate(encoder_models_non_token):
        torch.save(model.state_dict(), 
                  os.path.join(encoder_non_token_dir, f'encoder_non_token_{i}.pth'))
    
    # Сохранение модели классификатора для нетокенизированных данных
    torch.save(classifier_model_non_token.state_dict(),
               os.path.join(models_dir, 'classifier_model_non_token.pth'))
    
    # Сохранение вспомогательных данных
    data_dict = {
        'unique_words': unique_words,
        'H_embeddings': H_embeddings,
        'y_encode_tensor': y_encode_tensor.cpu(),
        'y_labels_tensor': y_labels_tensor.cpu(),
        'non_tokenized_embeddings': non_tokenized_embeddings,
        'embedding_dim': embedding_dim
    }
    torch.save(data_dict, os.path.join(models_dir, 'auxiliary_data.pth'))
    
    print(f"   Модели и данные сохранены в {models_dir}")

def load_models(embedding_dim: int, models_dir: str = None) -> tuple:
    """
    Загрузка всех обученных моделей и вспомогательных данных
    
    Параметры:
    - embedding_dim: размерность эмбеддинга
    - models_dir: директория с сохраненными моделями (по умолчанию models/ в директории скрипта)
    
    Возвращает:
    - encoder_models: список моделей кодировщика для токенизированных данных
    - classifier_model: модель классификатора для токенизированных данных
    - encoder_models_non_token: список моделей кодировщика для нетокенизированных данных
    - classifier_model_non_token: модель классификатора для нетокенизированных данных
    - data_dict: словарь с вспомогательными данными
    """
    if models_dir is None:
        models_dir = os.path.join(script_dir, 'models')
    
    # Загрузка вспомогательных данных
    data_path = os.path.join(models_dir, 'auxiliary_data.pth')
    if not os.path.exists(data_path):
        return None, None, None, None, None
    
    data_dict = torch.load(data_path, map_location=device, weights_only=False)
    loaded_embedding_dim = data_dict['embedding_dim']
    
    if loaded_embedding_dim != embedding_dim:
        print(f"   ВНИМАНИЕ: Размерность эмбеддинга не совпадает ({loaded_embedding_dim} != {embedding_dim})")
        return None, None, None, None, None
    
    # Загрузка моделей кодировщика для токенизированных данных
    encoder_dir = os.path.join(models_dir, 'encoder_models')
    encoder_models = []
    for i in range(embedding_dim):
        encoder_path = os.path.join(encoder_dir, f'encoder_{i}.pth')
        if not os.path.exists(encoder_path):
            return None, None, None, None, None
        model = EncoderModel(embedding_dim, 1).to(device)
        model.load_state_dict(torch.load(encoder_path, map_location=device, weights_only=False))
        model.eval()
        encoder_models.append(model)
    
    # Загрузка модели классификатора для токенизированных данных
    classifier_path = os.path.join(models_dir, 'classifier_model.pth')
    if not os.path.exists(classifier_path):
        return None, None, None, None, None
    classifier_model = ClassifierModel(embedding_dim, num_classes=3).to(device)
    classifier_model.load_state_dict(torch.load(classifier_path, map_location=device, weights_only=False))
    classifier_model.eval()
    
    # Загрузка моделей кодировщика для нетокенизированных данных
    encoder_non_token_dir = os.path.join(models_dir, 'encoder_models_non_token')
    encoder_models_non_token = []
    for i in range(embedding_dim):
        encoder_path = os.path.join(encoder_non_token_dir, f'encoder_non_token_{i}.pth')
        if not os.path.exists(encoder_path):
            return None, None, None, None, None
        model = EncoderModel(embedding_dim, 1).to(device)
        model.load_state_dict(torch.load(encoder_path, map_location=device, weights_only=False))
        model.eval()
        encoder_models_non_token.append(model)
    
    # Загрузка модели классификатора для нетокенизированных данных
    classifier_non_token_path = os.path.join(models_dir, 'classifier_model_non_token.pth')
    if not os.path.exists(classifier_non_token_path):
        return None, None, None, None, None
    classifier_model_non_token = ClassifierModel(embedding_dim, num_classes=3).to(device)
    classifier_model_non_token.load_state_dict(
        torch.load(classifier_non_token_path, map_location=device, weights_only=False))
    classifier_model_non_token.eval()
    
    # Преобразование тензоров обратно на устройство
    data_dict['y_encode_tensor'] = data_dict['y_encode_tensor'].to(device)
    data_dict['y_labels_tensor'] = data_dict['y_labels_tensor'].to(device)
    
    print(f"   Модели и данные загружены из {models_dir}")
    return encoder_models, classifier_model, encoder_models_non_token, \
           classifier_model_non_token, data_dict

def models_exist(models_dir: str = None) -> bool:
    """
    Проверка существования сохраненных моделей
    
    Параметры:
    - models_dir: директория с сохраненными моделями (по умолчанию models/ в директории скрипта)
    
    Возвращает:
    - True, если все модели существуют, False иначе
    """
    if models_dir is None:
        models_dir = os.path.join(script_dir, 'models')
    
    # Проверка вспомогательных данных
    data_path = os.path.join(models_dir, 'auxiliary_data.pth')
    if not os.path.exists(data_path):
        return False
    
    # Проверка моделей кодировщика для токенизированных данных
    encoder_dir = os.path.join(models_dir, 'encoder_models')
    if not os.path.exists(encoder_dir):
        return False
    
    # Загружаем embedding_dim из сохраненных данных
    data_dict = torch.load(data_path, map_location='cpu', weights_only=False)
    embedding_dim = data_dict['embedding_dim']
    
    for i in range(embedding_dim):
        encoder_path = os.path.join(encoder_dir, f'encoder_{i}.pth')
        if not os.path.exists(encoder_path):
            return False
    
    # Проверка модели классификатора для токенизированных данных
    classifier_path = os.path.join(models_dir, 'classifier_model.pth')
    if not os.path.exists(classifier_path):
        return False
    
    # Проверка моделей кодировщика для нетокенизированных данных
    encoder_non_token_dir = os.path.join(models_dir, 'encoder_models_non_token')
    if not os.path.exists(encoder_non_token_dir):
        return False
    
    for i in range(embedding_dim):
        encoder_path = os.path.join(encoder_non_token_dir, f'encoder_non_token_{i}.pth')
        if not os.path.exists(encoder_path):
            return False
    
    # Проверка модели классификатора для нетокенизированных данных
    classifier_non_token_path = os.path.join(models_dir, 'classifier_model_non_token.pth')
    if not os.path.exists(classifier_non_token_path):
        return False
    
    return True

# ============================================================================
# 2. РЕАЛИЗАЦИЯ ФОРМУЛ (1.1), (1.2), (1.3) НА PYTORCH
# ============================================================================

print(f"\n2. РЕАЛИЗАЦИЯ МОДЕЛЕЙ (PYTORCH):")

# EncoderModel и ClassifierModel уже определены выше

# Функция обучения Encoder
def train_encoder(X_data: torch.Tensor, y_data: torch.Tensor,
                  learning_rate: float = 0.01,
                  max_epochs: int = 1000,
                  random_seed: int = 42) -> nn.Module:
    """
    Обучение модели кодировщика
    
    Параметры:
    - X_data: входные данные (n_samples, input_dim)
    - y_data: целевые значения (n_samples, output_dim)
    - learning_rate: скорость обучения
    - max_epochs: максимальное количество эпох
    - random_seed: seed для воспроизводимости
    
    Возвращает:
    - model: обученная модель
    """
    torch.manual_seed(random_seed)
    
    input_dim = X_data.shape[1]
    output_dim = y_data.shape[1] if len(y_data.shape) > 1 else 1
    
    model = EncoderModel(input_dim, output_dim).to(device)
    
    # Функция потерь и оптимизатор
    criterion = nn.MSELoss()
    optimizer = optim.SGD(model.parameters(), lr=learning_rate)
    
    # Обучение
    model.train()
    for epoch in range(max_epochs):
        # Прямой проход
        y_pred = model(X_data)
        if output_dim == 1:
            y_pred = y_pred.squeeze(-1)
        loss = criterion(y_pred, y_data)
        
        # Обратный проход
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        # Проверка сходимости
        if epoch % 100 == 0 and epoch > 0:
            with torch.no_grad():
                current_loss = criterion(model(X_data).squeeze(-1) if output_dim == 1 else model(X_data), 
                                        y_data).item()
                if current_loss < 1e-6:
                    break
    
    return model

# Формула (1.1): H = Encode_θ(x)
# Обучение кодировщика Encode_θ
# Проверяем наличие сохраненных моделей
models_dir = os.path.join(script_dir, 'models')
if models_exist(models_dir):
    print("   Найдены сохраненные модели. Загрузка...")
    encoder_models, classifier_model, encoder_models_non_token, \
    classifier_model_non_token, saved_data = load_models(embedding_dim, models_dir)
    
    if saved_data is not None:
        # Используем загруженные данные
        unique_words = saved_data['unique_words']
        H_embeddings = saved_data['H_embeddings']
        H_embeddings_tensor = torch.FloatTensor(H_embeddings).to(device)
        y_encode_tensor = saved_data['y_encode_tensor']
        y_labels_tensor = saved_data['y_labels_tensor']
        non_tokenized_embeddings = saved_data['non_tokenized_embeddings']
        non_tokenized_embeddings_tensor = torch.FloatTensor(non_tokenized_embeddings).to(device)
        
        # Вычисляем H_encoded из загруженных моделей
        H_encoded_list = []
        for model in encoder_models:
            model.eval()
            with torch.no_grad():
                H_encoded_list.append(model(H_embeddings_tensor).squeeze(-1).cpu().numpy())
        H_encoded = np.array(H_encoded_list).T
        H_encoded_tensor = torch.FloatTensor(H_encoded).to(device)
        
        # Вычисляем H_encoded_non_token из загруженных моделей
        H_encoded_non_token_list = []
        for model in encoder_models_non_token:
            model.eval()
            with torch.no_grad():
                H_encoded_non_token_list.append(
                    model(non_tokenized_embeddings_tensor).squeeze(-1).cpu().numpy())
        H_encoded_non_token = np.array(H_encoded_non_token_list).T
        H_encoded_non_token_tensor = torch.FloatTensor(H_encoded_non_token).to(device)
        
        print("   Модели успешно загружены. Пропускаем обучение.")
        skip_training = True
    else:
        print("   Ошибка при загрузке моделей. Начинаем обучение...")
        skip_training = False
else:
    print("   Сохраненные модели не найдены. Начинаем обучение...")
    skip_training = False

if not skip_training:
    # Создаем целевую переменную для обучения кодировщика
    np.random.seed(42)
    y_encode = np.random.randn(len(unique_words), embedding_dim)
    
    # Преобразование в PyTorch тензоры
    y_encode_tensor = torch.FloatTensor(y_encode).to(device)
    
    # Обучение кодировщика (для каждого измерения эмбеддинга)
    print("   Обучение кодировщика...")
    encoder_models = []
    
    for dim in range(embedding_dim):
        y_dim_tensor = y_encode_tensor[:, dim]
        model = train_encoder(H_embeddings_tensor, y_dim_tensor,
                              learning_rate=0.01, max_epochs=1000,
                              random_seed=42+dim)
        encoder_models.append(model)

    # Применение формулы (1.1): H = Encode_θ̂(x)
    # Используем обученный кодировщик
    H_encoded_list = []
    for model in encoder_models:
        model.eval()
        with torch.no_grad():
            H_encoded_list.append(model(H_embeddings_tensor).squeeze(-1).cpu().numpy())
    
    H_encoded = np.array(H_encoded_list).T
    print("   Формула (1.1): H = Encode_θ̂(x)")
    print(f"   Форма H после кодирования: {H_encoded.shape}")
    
    # Преобразование в тензор для дальнейшего использования
    H_encoded_tensor = torch.FloatTensor(H_encoded).to(device)
else:
    print("   Формула (1.1): H = Encode_θ̂(x) (используем загруженные модели)")
    print(f"   Форма H после кодирования: {H_encoded.shape}")

# Формула (1.2): Pr_{ω,θ̂}(* | x) = Classify_ω(H) = Classify_ω(Encode_θ̂(x))
# Classify_ω - классификатор с параметрами ω
# Выход: распределение вероятностей по классам {положительная, отрицательная, нейтральная}

# ClassifierModel уже определен выше

def Classify_omega_pytorch(H: torch.Tensor, classifier_model: nn.Module) -> torch.Tensor:
    """
    Формула (1.2): Classify_ω(H) (PyTorch версия)
    H - скрытое представление (выход кодировщика)
    classifier_model - модель классификатора
    Возвращает распределение вероятностей по классам
    """
    classifier_model.eval()
    with torch.no_grad():
        logits = classifier_model(H)  # (batch_size, num_classes)
        # Применяем softmax для получения вероятностей
        probs = F.softmax(logits, dim=1)
    return probs

if not skip_training:
    # Обучение классификатора Classify_ω
    # Создаем метки классов для обучения (положительная, отрицательная, нейтральная)
    np.random.seed(43)
    # Генерируем метки классов (0 - положительная, 1 - отрицательная, 2 - нейтральная)
    y_labels = np.random.randint(0, 3, size=len(unique_words))
    
    # Создаем one-hot encoding для меток
    y_onehot = np.zeros((len(unique_words), 3))
    y_onehot[np.arange(len(unique_words)), y_labels] = 1
    
    # Преобразование в PyTorch тензоры
    y_onehot_tensor = torch.FloatTensor(y_onehot).to(device)
    y_labels_tensor = torch.LongTensor(y_labels).to(device)
    
    # Обучение классификатора
    print("   Обучение классификатора...")
    classifier_model = ClassifierModel(H_encoded.shape[1], num_classes=3).to(device)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(classifier_model.parameters(), lr=0.01)
    
    classifier_model.train()
    for epoch in range(1000):
        # Прямой проход
        logits = classifier_model(H_encoded_tensor)
        loss = criterion(logits, y_labels_tensor)
        
        # Обратный проход
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        # Проверка сходимости
        if epoch % 100 == 0 and epoch > 0:
            with torch.no_grad():
                current_loss = criterion(classifier_model(H_encoded_tensor), y_labels_tensor).item()
                if current_loss < 1e-6:
                    break
else:
    print("   Используем загруженный классификатор")

# Применение формулы (1.2)
probs_classify_tensor = Classify_omega_pytorch(H_encoded_tensor, classifier_model)
probs_classify = probs_classify_tensor.cpu().numpy()
print("   Формула (1.2): Pr_{ω,θ̂}(* | x) = Classify_ω(H)")
print(f"   Форма распределения вероятностей: {probs_classify.shape}")

# Формула (1.3): F_{ω̃,ϑ}(x_new) = [Pr(positive|x_new) Pr(negative|x_new) Pr(neutral|x_new)]
def F_model_pytorch(x_new: torch.Tensor, encoder_models: list, 
                    classifier_model: nn.Module) -> torch.Tensor:
    """
    Формула (1.3): F_{ω̃,ϑ}(x_new) (PyTorch версия)
    x_new - новая последовательность токенов
    encoder_models - модели кодировщика
    classifier_model - модель классификатора
    """
    # Применяем кодировщик (формула 1.1)
    H_new_list = []
    for model in encoder_models:
        model.eval()
        with torch.no_grad():
            H_new_list.append(model(x_new).squeeze(-1))
    
    H_new = torch.stack(H_new_list, dim=1)  # (batch_size, embedding_dim)
    
    # Применяем классификатор (формула 1.2)
    probs = Classify_omega_pytorch(H_new, classifier_model)
    return probs

# Применение формулы (1.3) к входным данным (всем эмбеддингам)
x_new_tensor = H_embeddings_tensor
probs_final_tensor = F_model_pytorch(x_new_tensor, encoder_models, classifier_model)
probs_final = probs_final_tensor.cpu().numpy()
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
def create_non_tokenized_data(text: str, num_samples: int = 250) -> np.ndarray:
    """Создание нетокенизированных данных на основе символов"""
    # Берем больше символов из текста для разнообразия
    chars = list(text[:num_samples*10])  # Берем больше символов для разнообразия
    # Создаем эмбеддинги для символов
    char_embeddings = {}
    np.random.seed(44)
    unique_chars = list(set(chars))
    
    # Если уникальных символов меньше num_samples, используем повторения
    if len(unique_chars) < num_samples:
        # Дополняем уникальные символы повторениями до num_samples
        chars_to_use = unique_chars * ((num_samples // len(unique_chars)) + 1)
        chars_to_use = chars_to_use[:num_samples]
    else:
        chars_to_use = unique_chars[:num_samples]
    
    # Создаем эмбеддинги для всех используемых символов
    for char in set(chars_to_use):
        hash_val = hash(char)
        np.random.seed(abs(hash_val) % 10000)
        embedding = np.random.randn(embedding_dim)
        embedding = embedding / np.linalg.norm(embedding)
        char_embeddings[char] = embedding
    
    # Создаем матрицу эмбеддингов для символов (гарантированно num_samples образцов)
    non_tokenized_data = np.array([char_embeddings[char] for char in chars_to_use])
    return non_tokenized_data

# Создание нетокенизированных данных (если еще не созданы при загрузке)
if 'non_tokenized_embeddings' not in locals() or skip_training is False:
    non_tokenized_embeddings = create_non_tokenized_data(text, num_samples=250)
    non_tokenized_embeddings_tensor = torch.FloatTensor(non_tokenized_embeddings).to(device)

print(f"   Форма токенизированных данных: {H_embeddings.shape}")
print(f"   Форма нетокенизированных данных: {non_tokenized_embeddings.shape}")

if not skip_training:
    
    # Обучение моделей для нетокенизированных данных
    # Кодировщик для нетокенизированных данных
    print("   Обучение кодировщика для нетокенизированных данных...")
    
    # Создаем целевую переменную для обучения кодировщика нетокенизированных данных
    # Размер должен соответствовать количеству нетокенизированных образцов
    num_non_token_samples = non_tokenized_embeddings_tensor.shape[0]
    np.random.seed(200)
    y_encode_non_token = np.random.randn(num_non_token_samples, embedding_dim)
    y_encode_non_token_tensor = torch.FloatTensor(y_encode_non_token).to(device)
    
    encoder_models_non_token = []
    
    for dim in range(embedding_dim):
        y_dim_tensor = y_encode_non_token_tensor[:, dim]
        model = train_encoder(non_tokenized_embeddings_tensor, y_dim_tensor,
                              learning_rate=0.01, max_epochs=1000,
                              random_seed=200+dim)
        encoder_models_non_token.append(model)
    
    H_encoded_non_token_list = []
    for model in encoder_models_non_token:
        model.eval()
        with torch.no_grad():
            H_encoded_non_token_list.append(
                model(non_tokenized_embeddings_tensor).squeeze(-1).cpu().numpy())
    
    H_encoded_non_token = np.array(H_encoded_non_token_list).T
    H_encoded_non_token_tensor = torch.FloatTensor(H_encoded_non_token).to(device)
    
    # Классификатор для нетокенизированных данных
    print("   Обучение классификатора для нетокенизированных данных...")
    
    # Создаем метки классов для нетокенизированных данных
    # Размер должен соответствовать количеству нетокенизированных образцов
    np.random.seed(43)
    y_labels_non_token = np.random.randint(0, 3, size=num_non_token_samples)
    y_labels_non_token_tensor = torch.LongTensor(y_labels_non_token).to(device)
    
    classifier_model_non_token = ClassifierModel(H_encoded_non_token.shape[1], num_classes=3).to(device)
    
    criterion = nn.CrossEntropyLoss()
    optimizer_non_token = optim.SGD(classifier_model_non_token.parameters(), lr=0.01)
    
    classifier_model_non_token.train()
    for epoch in range(1000):
        logits = classifier_model_non_token(H_encoded_non_token_tensor)
        loss = criterion(logits, y_labels_non_token_tensor)
        
        optimizer_non_token.zero_grad()
        loss.backward()
        optimizer_non_token.step()
        
        if epoch % 100 == 0 and epoch > 0:
            with torch.no_grad():
                current_loss = criterion(classifier_model_non_token(H_encoded_non_token_tensor), 
                                        y_labels_non_token_tensor).item()
                if current_loss < 1e-6:
                    break
    
    # Сохранение всех моделей после обучения
    print("   Сохранение обученных моделей...")
    save_models(encoder_models, classifier_model,
                encoder_models_non_token, classifier_model_non_token,
                unique_words, H_embeddings,
                y_encode_tensor, y_labels_tensor,
                non_tokenized_embeddings,
                models_dir)
    
    # Сохраняем также данные для нетокенизированных данных
    # (y_encode_non_token_tensor и y_labels_non_token_tensor не сохраняются,
    # так как они будут перегенерированы при загрузке с тем же seed)
else:
    print("   Используем загруженные модели для нетокенизированных данных")

# ============================================================================
# 4. ИЗМЕРЕНИЕ СКОРОСТИ ПРЕДСКАЗАНИЙ
# ============================================================================

print(f"\n4. ИЗМЕРЕНИЕ СКОРОСТИ ПРЕДСКАЗАНИЙ:")

def predict_tokenized_pytorch(x_data: torch.Tensor, encoder_models: list,
                              classifier_model: nn.Module) -> tuple:
    """Предсказание для токенизированных данных (PyTorch)"""
    # Кодирование
    H_list = []
    for model in encoder_models:
        model.eval()
        with torch.no_grad():
            H_list.append(model(x_data).squeeze(-1))
    
    H = torch.stack(H_list, dim=1)  # (batch_size, embedding_dim)
    
    # Классификация
    probs = Classify_omega_pytorch(H, classifier_model)
    
    # Выбор класса с максимальной вероятностью
    predictions = torch.argmax(probs, dim=1)
    return predictions.cpu().numpy(), probs.cpu().numpy()

def predict_non_tokenized_pytorch(x_data: torch.Tensor, encoder_models: list,
                                  classifier_model: nn.Module) -> tuple:
    """Предсказание для нетокенизированных данных (PyTorch)"""
    # Кодирование
    H_list = []
    for model in encoder_models:
        model.eval()
        with torch.no_grad():
            H_list.append(model(x_data).squeeze(-1))
    
    H = torch.stack(H_list, dim=1)  # (batch_size, embedding_dim)
    
    # Классификация
    probs = Classify_omega_pytorch(H, classifier_model)
    
    # Выбор класса с максимальной вероятностью
    predictions = torch.argmax(probs, dim=1)
    return predictions.cpu().numpy(), probs.cpu().numpy()

# Генерируем истинные метки для оценки
np.random.seed(45)
true_labels = np.random.randint(0, 3, size=len(unique_words))

# Предсказания для токенизированных данных
pred_tokenized, probs_tokenized = predict_tokenized_pytorch(
    H_embeddings_tensor, encoder_models, classifier_model)

# Предсказания для нетокенизированных данных
pred_non_tokenized, probs_non_tokenized = predict_non_tokenized_pytorch(
    non_tokenized_embeddings_tensor, encoder_models_non_token, classifier_model_non_token)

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

def measure_prediction_time_tokenized_pytorch(iterations: int = num_iterations) -> tuple:
    """Измерение времени предсказания для токенизированных данных (только TP) (PyTorch)"""
    # Фильтруем только TP случаи
    tp_mask = pred_tokenized == true_labels
    tp_indices = np.where(tp_mask)[0]
    
    if len(tp_indices) == 0:
        return 0, 0, 0, 0
    
    tp_data_tensor = H_embeddings_tensor[tp_indices]
    
    # Разогрев
    _ = predict_tokenized_pytorch(tp_data_tensor, encoder_models, classifier_model)
    
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    
    times = []
    for _ in range(iterations):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        start = time.perf_counter()
        
        _ = predict_tokenized_pytorch(tp_data_tensor, encoder_models, classifier_model)
        
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        end = time.perf_counter()
        times.append((end - start) * 1000)  # в миллисекундах
    
    return np.mean(times), np.std(times), np.min(times), np.max(times)

def measure_prediction_time_non_tokenized_pytorch(iterations: int = num_iterations) -> tuple:
    """Измерение времени предсказания для нетокенизированных данных (только TP) (PyTorch)"""
    # Фильтруем только TP случаи
    tp_mask = pred_non_tokenized == true_labels
    tp_indices = np.where(tp_mask)[0]
    
    if len(tp_indices) == 0:
        return 0, 0, 0, 0
    
    tp_data_tensor = non_tokenized_embeddings_tensor[tp_indices]
    
    # Разогрев
    _ = predict_non_tokenized_pytorch(tp_data_tensor, encoder_models_non_token, 
                                     classifier_model_non_token)
    
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    
    times = []
    for _ in range(iterations):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        start = time.perf_counter()
        
        _ = predict_non_tokenized_pytorch(tp_data_tensor, encoder_models_non_token,
                                         classifier_model_non_token)
        
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        end = time.perf_counter()
        times.append((end - start) * 1000)  # в миллисекундах
    
    return np.mean(times), np.std(times), np.min(times), np.max(times)

time_tokenized_mean, time_tokenized_std, time_tokenized_min, time_tokenized_max = \
    measure_prediction_time_tokenized_pytorch()
time_non_tokenized_mean, time_non_tokenized_std, time_non_tokenized_min, time_non_tokenized_max = \
    measure_prediction_time_non_tokenized_pytorch()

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
        'Количество итераций измерения',
        'Устройство вычислений'
    ],
    'Токенизированные данные': [
        f'{time_tokenized_mean:.8f}',
        f'{time_tokenized_std:.8f}',
        f'{time_tokenized_min:.8f}',
        f'{time_tokenized_max:.8f}',
        '-',
        '-',
        f'{(pred_tokenized == true_labels).sum()}',
        f'{num_iterations}',
        str(device)
    ],
    'Нетокенизированные данные': [
        f'{time_non_tokenized_mean:.8f}',
        f'{time_non_tokenized_std:.8f}',
        f'{time_non_tokenized_min:.8f}',
        f'{time_non_tokenized_max:.8f}',
        f'{time_diff:.8f}',
        f'{time_diff_percent:.4f}%',
        f'{(pred_non_tokenized == true_labels).sum()}',
        f'{num_iterations}',
        str(device)
    ]
})

print("\n" + "="*100)
print("ТАБЛИЦА 1: СРАВНЕНИЕ СКОРОСТИ ВЫПОЛНЕНИЯ (ТОЛЬКО TP)")
print("="*100)
print(results_speed_table.to_string(index=False))
results_speed_table.to_csv('speed_comparison_table_pytorch.csv', index=False, encoding='utf-8-sig')
print("\nТаблица сохранена в speed_comparison_table_pytorch.csv")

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
errors_table.to_csv('errors_table_pytorch.csv', index=False, encoding='utf-8-sig')
print("\nТаблица сохранена в errors_table_pytorch.csv")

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
detailed_errors_table.to_csv('detailed_errors_table_pytorch.csv', index=False, encoding='utf-8-sig')
print("\nТаблица сохранена в detailed_errors_table_pytorch.csv")

# Таблица 4: Разница результатов для TP случаев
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
    tp_differences_table.to_csv('tp_differences_table_pytorch.csv', index=False, encoding='utf-8-sig')
    print("\nТаблица сохранена в tp_differences_table_pytorch.csv")
    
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
ax1.set_title('Сравнение скорости выполнения\n(только True Positive, PyTorch)', 
              fontsize=14, fontweight='bold')
ax1.grid(True, alpha=0.3, linestyle='--')
for i, (bar, mean, std) in enumerate(zip(bars, [time_tokenized_mean, time_non_tokenized_mean],
                                          [time_tokenized_std, time_non_tokenized_std])):
    height = bar.get_height()
    ax1.text(bar.get_x() + bar.get_width()/2., height,
             f'{mean:.6f}\n±{std:.6f}',
             ha='center', va='bottom', fontsize=9, fontweight='bold')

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

# График 8: Матрица ошибок для токенизированных данных
ax8 = plt.subplot(3, 3, 8)
sns.heatmap(cm_tokenized, annot=True, fmt='d', cmap='Blues', ax=ax8,
            xticklabels=classes, yticklabels=classes)
ax8.set_title('Матрица ошибок (токенизированные)', fontsize=14, fontweight='bold')
ax8.set_xlabel('Предсказанный класс', fontsize=11)
ax8.set_ylabel('Истинный класс', fontsize=11)

# График 9: Матрица ошибок для нетокенизированных данных
ax9 = plt.subplot(3, 3, 9)
sns.heatmap(cm_non_tokenized, annot=True, fmt='d', cmap='Reds', ax=ax9,
            xticklabels=classes, yticklabels=classes)
ax9.set_title('Матрица ошибок (нетокенизированные)', fontsize=14, fontweight='bold')
ax9.set_xlabel('Предсказанный класс', fontsize=11)
ax9.set_ylabel('Истинный класс', fontsize=11)

plt.tight_layout()
plt.savefig('second_analysis_results_pytorch.png', dpi=300, bbox_inches='tight')
print("Основные графики сохранены в second_analysis_results_pytorch.png")

# Создаем дополнительную фигуру для графиков разницы результатов
if len(tp_differences_full['tp_indices']) > 0:
    fig2 = plt.figure(figsize=(16, 6))
    
    # График разницы результатов для TP случаев
    ax_diff = plt.subplot(1, 2, 1)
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
    ax_diff.set_title('Графическая зависимость разницы результатов\n(только True Positive, PyTorch)', 
                      fontsize=14, fontweight='bold')
    ax_diff.legend(fontsize=10)
    ax_diff.grid(True, alpha=0.3, linestyle='--')
    
    # Матрица ошибок для токенизированных данных (в дополнительной фигуре)
    ax_cm1 = plt.subplot(1, 2, 2)
    sns.heatmap(cm_tokenized, annot=True, fmt='d', cmap='Blues', ax=ax_cm1,
                xticklabels=classes, yticklabels=classes)
    ax_cm1.set_title('Матрица ошибок (токенизированные)', fontsize=14, fontweight='bold')
    ax_cm1.set_xlabel('Предсказанный класс', fontsize=11)
    ax_cm1.set_ylabel('Истинный класс', fontsize=11)
    
    plt.tight_layout()
    plt.savefig('tp_differences_results_pytorch.png', dpi=300, bbox_inches='tight')
    print("Графики разницы результатов сохранены в tp_differences_results_pytorch.png")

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

print(f"\n2. РЕАЛИЗАЦИЯ ФОРМУЛ (PYTORCH):")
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
print(f"   - speed_comparison_table_pytorch.csv - таблица сравнения скорости")
print(f"   - errors_table_pytorch.csv - таблица ошибок")
print(f"   - detailed_errors_table_pytorch.csv - детальная таблица ошибок по классам")
print(f"   - tp_differences_table_pytorch.csv - таблица разницы результатов для TP случаев")
print(f"   - second_analysis_results_pytorch.png - основные графические зависимости")
print(f"   - tp_differences_results_pytorch.png - график разницы результатов для TP случаев")

print(f"\n6. УСТРОЙСТВО ВЫЧИСЛЕНИЙ: {device}")

print("\n" + "="*100)
print("АНАЛИЗ ЗАВЕРШЕН")
print("="*100)
