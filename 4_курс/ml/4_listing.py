"""
Расчёт статистических показателей для числовых столбцов.

Скрипт вычисляет для каждого столбца:
- Среднее арифметическое (mean)
- Медиану (median)
- Моду (mode)

Входные данные: datasets/titanic.csv
"""

import csv
from pathlib import Path
from typing import List, Optional
from collections import Counter


# =============================================================================
# ФУНКЦИИ ЧТЕНИЯ ДАННЫХ
# =============================================================================

def read_csv_column(filepath: str, column_name: str) -> List[str]:
    """
    Чтение определённого столбца из CSV файла.
    
    Args:
        filepath: Путь к CSV файлу
        column_name: Название столбца для извлечения
        
    Returns:
        Список значений столбца (строки)
    """
    with open(filepath, 'r', encoding='utf-8') as f:
        reader = csv.reader(f)
        header = next(reader)
        
        # Поиск индекса столбца
        try:
            column_index = header.index(column_name)
        except ValueError:
            return []  # Столбец не найден
        
        # Извлечение значений столбца
        return [row[column_index] if column_index < len(row) else '' 
                for row in reader]


def clean_numeric_data(data: List[str]) -> List[float]:
    """
    Очистка данных от пропущенных значений и преобразование в числа.
    
    Args:
        data: Список строковых значений
        
    Returns:
        Список числовых значений (пропуски исключены)
    """
    cleaned = []
    for value in data:
        if value and value.strip():
            try:
                cleaned.append(float(value))
            except ValueError:
                continue  # Пропускаем нечисловые значения
    return cleaned


# =============================================================================
# СТАТИСТИЧЕСКИЕ ФУНКЦИИ
# =============================================================================

def calculate_mean(data: List[float]) -> Optional[float]:
    """
    Вычисление среднего арифметического.
    
    Формула: mean = Σx / n
    
    Args:
        data: Список числовых значений
        
    Returns:
        Среднее значение или None для пустого списка
    """
    if not data:
        return None
    return sum(data) / len(data)


def calculate_median(data: List[float]) -> Optional[float]:
    """
    Вычисление медианы (серединного значения).
    
    Для чётного n: median = (x[n/2-1] + x[n/2]) / 2
    Для нечётного n: median = x[n/2]
    
    Args:
        data: Список числовых значений
        
    Returns:
        Медиана или None для пустого списка
    """
    if not data:
        return None
    
    sorted_data = sorted(data)
    n = len(sorted_data)
    
    if n % 2 == 0:
        return (sorted_data[n // 2 - 1] + sorted_data[n // 2]) / 2
    return sorted_data[n // 2]


def calculate_mode(data: List[float]) -> Optional[float]:
    """
    Вычисление моды (наиболее часто встречающегося значения).
    
    Использует Counter для эффективного подсчёта частот.
    
    Args:
        data: Список числовых значений
        
    Returns:
        Мода или None если все значения уникальны/список пуст
    """
    if not data:
        return None
    
    # Используем Counter для эффективного подсчёта
    frequency = Counter(data)
    
    if not frequency:
        return None
    
    # Находим максимальную частоту
    max_freq = max(frequency.values())
    
    # Если все значения уникальны, мода не определена
    if max_freq == 1:
        return None
    
    # Возвращаем первое значение с максимальной частотой
    return max(frequency, key=frequency.get)


# =============================================================================
# ОСНОВНОЙ КОД
# =============================================================================

# Путь к датасету
DATASET_PATH = Path(__file__).parent / 'datasets' / 'titanic.csv'

# Столбцы для анализа
COLUMNS_TO_ANALYZE = ['Age', 'SibSp', 'Parch', 'Fare']


def analyze_column(filepath: str, column_name: str) -> None:
    """
    Анализ одного столбца: вычисление mean, median, mode.
    
    Args:
        filepath: Путь к CSV файлу
        column_name: Название столбца для анализа
    """
    print(f"Столбец: {column_name}")
    print("-" * 50)
    
    # Чтение и очистка данных
    raw_data = read_csv_column(filepath, column_name)
    data_clean = clean_numeric_data(raw_data)
    
    if not data_clean:
        print("Невозможно выполнить операции: все значения пропущены.\n")
        return
    
    # Среднее значение
    mean_value = calculate_mean(data_clean)
    if mean_value is not None:
        print(f"Среднее значение: {mean_value:.4f}")
    else:
        print("Невозможно вычислить среднее")
    
    # Медиана
    median_value = calculate_median(data_clean)
    if median_value is not None:
        print(f"Медиана: {median_value:.4f}")
    else:
        print("Невозможно вычислить медиану")
    
    # Мода
    mode_value = calculate_mode(data_clean)
    if mode_value is not None:
        print(f"Мода: {mode_value}")
    else:
        print("Невозможно определить моду: все значения уникальны")
    
    print()


if __name__ == "__main__":
    print("=" * 50)
    print("Расчёт статистик для числовых столбцов")
    print("=" * 50)
    print()
    
    for column in COLUMNS_TO_ANALYZE:
        analyze_column(DATASET_PATH, column)
