"""
Разделение датасета на тренировочную, валидационную и тестовую выборки.

Скрипт демонстрирует три метода разделения данных:
1. Holdout (отложенная выборка) - простое разделение на train/test
2. Three-way split (трёхстороннее) - train/validation/test
3. K-Fold Cross-Validation (кросс-валидация) - разбиение на k фолдов

Входные данные: datasets/titanic.csv
"""

import random
import csv
from pathlib import Path
from typing import List, Tuple, Optional


# =============================================================================
# КОНСТАНТЫ
# =============================================================================

RANDOM_SEED = 42  # Для воспроизводимости результатов


# =============================================================================
# ФУНКЦИИ ЧТЕНИЯ ДАННЫХ
# =============================================================================

def read_csv_file(filepath: str) -> Tuple[List[str], List[List[str]]]:
    """
    Чтение CSV файла без внешних библиотек.
    
    Args:
        filepath: Путь к CSV файлу
        
    Returns:
        Кортеж (заголовок, данные)
    """
    with open(filepath, 'r', encoding='utf-8') as f:
        reader = csv.reader(f)
        header = next(reader)
        data = [row for row in reader]
    
    return header, data


# =============================================================================
# ФУНКЦИИ ПЕРЕМЕШИВАНИЯ И РАЗДЕЛЕНИЯ
# =============================================================================

def shuffle_data(data: List, random_state: Optional[int] = None) -> List:
    """
    Перемешивание данных с возможностью задать seed для воспроизводимости.
    
    Args:
        data: Список данных для перемешивания
        random_state: Seed для генератора случайных чисел (None = случайный)
        
    Returns:
        Копия данных в перемешанном порядке
    """
    if random_state is not None:
        random.seed(random_state)
    
    data_copy = data.copy()
    random.shuffle(data_copy)
    
    return data_copy


def holdout_split(data: List, test_size: float = 0.2, 
                  random_state: Optional[int] = None) -> Tuple[List, List]:
    """
    Отложенная выборка: разделение данных на train и test.
    
    Args:
        data: Исходные данные
        test_size: Доля данных для тестовой выборки (0.0 - 1.0)
        random_state: Seed для воспроизводимости
        
    Returns:
        Кортеж (train_data, test_data)
    """
    shuffled_data = shuffle_data(data, random_state)
    split_index = int(len(shuffled_data) * (1 - test_size))
    
    return shuffled_data[:split_index], shuffled_data[split_index:]


def holdout_split_three_way(data: List, test_size: float = 0.12, 
                            k: int = 7, random_state: Optional[int] = None) -> Tuple[List, List, List]:
    """
    Трёхстороннее разделение: train, validation, test.
    
    После выделения test выборки, оставшиеся данные делятся 
    в пропорции (k-1):1 на train и validation.
    
    Args:
        data: Исходные данные
        test_size: Доля данных для тестовой выборки
        k: Делитель для validation (validation = 1/k от train+validation)
        random_state: Seed для воспроизводимости
        
    Returns:
        Кортеж (train_data, validation_data, test_data)
    """
    train_val_data, test_data = holdout_split(data, test_size=test_size, 
                                               random_state=random_state)
    
    validation_ratio = 1 / k
    train_data, validation_data = holdout_split(train_val_data, 
                                                 test_size=validation_ratio, 
                                                 random_state=random_state)
    
    return train_data, validation_data, test_data


def k_fold_cross_validation(data: List, k: int = 5, 
                            random_state: Optional[int] = None) -> List[List]:
    """
    K-Fold кросс-валидация: разделение данных на k равных частей (фолдов).
    
    Args:
        data: Исходные данные
        k: Количество фолдов
        random_state: Seed для воспроизводимости
        
    Returns:
        Список из k фолдов
    """
    shuffled_data = shuffle_data(data, random_state)
    fold_size = len(shuffled_data) // k
    
    # Создание фолдов (последний фолд получает остаток)
    folds = [shuffled_data[i * fold_size:(i + 1) * fold_size] 
             for i in range(k - 1)]
    folds.append(shuffled_data[(k - 1) * fold_size:])
    
    return folds


def get_train_test_from_folds(folds: List[List], test_fold_index: int) -> Tuple[List, List]:
    """
    Извлечение train и test из фолдов для одной итерации кросс-валидации.
    
    Args:
        folds: Список фолдов
        test_fold_index: Индекс фолда для тестовой выборки
        
    Returns:
        Кортеж (train_data, test_data)
    """
    test_data = folds[test_fold_index]
    
    # Объединяем все фолды, кроме тестового
    train_data = [item for i, fold in enumerate(folds) 
                  if i != test_fold_index for item in fold]
    
    return train_data, test_data


# =============================================================================
# ОСНОВНАЯ ФУНКЦИЯ
# =============================================================================

def main():
    """Основная функция с демонстрацией всех методов разделения данных."""
    # Путь к датасету
    dataset_path = Path(__file__).parent / 'datasets' / 'titanic.csv'
    
    print("=" * 80)
    print("РАБОТА С ДАТАСЕТОМ TITANIC")
    print("=" * 80)
    
    header, data = read_csv_file(dataset_path)
    total_records = len(data)
    
    print(f"\nОбщее количество записей: {total_records}")
    print(f"Количество столбцов: {len(header)}")
    print("\n" + "=" * 80)
    
    # 1. Holdout 70:30
    print("\n1. ОТЛОЖЕННАЯ ВЫБОРКА (Holdout) - разделение 70:30")
    train_70, test_30 = holdout_split(data, test_size=0.3, random_state=RANDOM_SEED)
    print(f"   Тренировочная выборка: {len(train_70)} записей ({len(train_70)/total_records*100:.1f}%)")
    print(f"   Тестовая выборка: {len(test_30)} записей ({len(test_30)/total_records*100:.1f}%)")
    
    # 2. Holdout 80:20
    print("\n2. ОТЛОЖЕННАЯ ВЫБОРКА (Holdout) - разделение 80:20")
    train_80, test_20 = holdout_split(data, test_size=0.2, random_state=RANDOM_SEED)
    print(f"   Тренировочная выборка: {len(train_80)} записей ({len(train_80)/total_records*100:.1f}%)")
    print(f"   Тестовая выборка: {len(test_20)} записей ({len(test_20)/total_records*100:.1f}%)")
    
    # 3. Three-way split
    print("\n3. ТРЕХСТОРОННЕЕ РАЗДЕЛЕНИЕ (Train/Validation/Test)")
    k_split = 7
    print(f"   (Тест: 12%, k={k_split} для разделения оставшихся 88%)")
    train_final, validation, test_12 = holdout_split_three_way(
        data, test_size=0.12, k=k_split, random_state=RANDOM_SEED
    )
    print(f"   Тренировочная выборка: {len(train_final)} записей ({len(train_final)/total_records*100:.1f}%)")
    print(f"   Валидационная выборка: {len(validation)} записей ({len(validation)/total_records*100:.1f}%)")
    print(f"   Тестовая выборка: {len(test_12)} записей ({len(test_12)/total_records*100:.1f}%)")
    print(f"   Проверка: {len(train_final) + len(validation) + len(test_12)} = {total_records}")
    
    # 4. K-Fold Cross-Validation
    print("\n4. КРОСС-ВАЛИДАЦИЯ (K-Fold Cross-Validation)")
    k_folds = 5
    print(f"   Количество фолдов: {k_folds}")
    folds = k_fold_cross_validation(data, k=k_folds, random_state=RANDOM_SEED)
    
    for i, fold in enumerate(folds):
        print(f"   Фолд {i+1}: {len(fold)} записей ({len(fold)/total_records*100:.1f}%)")
    
    # Пример итераций кросс-валидации
    print("\n   Пример использования фолдов:")
    for test_idx in range(min(3, k_folds)):
        train_fold, test_fold = get_train_test_from_folds(folds, test_fold_index=test_idx)
        print(f"   Итерация {test_idx + 1}: Train={len(train_fold)}, Test={len(test_fold)}")
    
    print("\n" + "=" * 80)
    print("Все разбиения выполнены успешно!")
    print("=" * 80)


if __name__ == "__main__":
    main()
