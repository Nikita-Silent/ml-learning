"""
Очистка данных: обработка пропусков, выбросов и аномалий.

Скрипт выполняет:
1. Анализ пропущенных значений
2. Заполнение пропусков (медиана для числовых, мода для категориальных)
3. Обнаружение выбросов методами IQR и Z-score
4. Проверка на аномалии (нереалистичные значения)
5. Удаление проблемных записей

Входные данные: datasets/titanic.csv
Выходные данные: datasets/titanic_cleaned.csv
"""

import csv
from pathlib import Path
from typing import List, Dict, Set, Optional, Any, Callable
from collections import Counter


# =============================================================================
# ФУНКЦИИ ЧТЕНИЯ/ЗАПИСИ ДАННЫХ
# =============================================================================

def read_csv_file(filepath: str) -> tuple:
    """
    Чтение CSV файла и преобразование в список словарей.
    
    Args:
        filepath: Путь к CSV файлу
        
    Returns:
        Кортеж (заголовок, данные)
    """
    with open(filepath, 'r', encoding='utf-8') as f:
        reader = csv.reader(f)
        header = next(reader)
        data = [{header[i]: row[i] if i < len(row) else '' 
                 for i in range(len(header))} for row in reader]
    return header, data


def write_csv_file(filepath: str, header: List[str], data: List[Dict]) -> None:
    """Запись данных в CSV файл."""
    with open(filepath, 'w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows([[row.get(col, '') for col in header] for row in data])


# =============================================================================
# ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ
# =============================================================================

def is_numeric(value: str) -> bool:
    """Проверка, является ли значение числовым."""
    if not value or not value.strip():
        return False
    try:
        float(value)
        return True
    except ValueError:
        return False


def get_numeric_values(data: List[Dict], column_name: str) -> List[float]:
    """Извлечение числовых значений из указанного столбца."""
    return [float(row.get(column_name, '')) 
            for row in data if is_numeric(row.get(column_name, ''))]


# =============================================================================
# СТАТИСТИЧЕСКИЕ ФУНКЦИИ
# =============================================================================

def calculate_median(data: List[float]) -> Optional[float]:
    """
    Вычисление медианы.
    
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


def calculate_mode(data: List[str]) -> Optional[str]:
    """
    Вычисление моды (наиболее частого значения).
    
    Использует Counter для эффективного подсчёта.
    
    Args:
        data: Список значений
        
    Returns:
        Мода или None
    """
    if not data:
        return None
    frequency = Counter(val for val in data if val)
    return max(frequency, key=frequency.get) if frequency else None


# =============================================================================
# ФУНКЦИИ ЗАПОЛНЕНИЯ ПРОПУСКОВ
# =============================================================================

def fill_forward_backward(data: List[Dict], column_name: str) -> None:
    """
    Заполнение пропусков методом forward/backward fill.
    
    Сначала заполняет предыдущими значениями (вперёд),
    затем следующими значениями (назад).
    
    Args:
        data: Список данных (изменяется in-place)
        column_name: Название столбца
    """
    # Forward fill
    prev_val = None
    for row in data:
        val = row.get(column_name, '')
        if val and val.strip():
            prev_val = val
        elif prev_val:
            row[column_name] = prev_val
    
    # Backward fill
    next_val = None
    for idx in range(len(data) - 1, -1, -1):
        val = data[idx].get(column_name, '')
        if val and val.strip():
            next_val = val
        elif next_val:
            data[idx][column_name] = next_val


def fill_missing_numeric(data: List[Dict], column_name: str) -> None:
    """
    Заполнение пропусков в числовых столбцах медианой.
    
    Args:
        data: Список данных (изменяется in-place)
        column_name: Название столбца
    """
    numeric_values = get_numeric_values(data, column_name)
    if not numeric_values:
        return
    
    fill_value = str(calculate_median(numeric_values))
    for row in data:
        val = row.get(column_name, '')
        if not val or not val.strip() or not is_numeric(val):
            row[column_name] = fill_value


def fill_missing_categorical(data: List[Dict], column_name: str, 
                             default: str = 'Unknown') -> None:
    """
    Заполнение пропусков в категориальных столбцах.
    
    Стратегия:
    1. Forward/Backward fill
    2. Заполнение модой
    3. Значение по умолчанию
    
    Args:
        data: Список данных (изменяется in-place)
        column_name: Название столбца
        default: Значение по умолчанию
    """
    fill_forward_backward(data, column_name)
    
    values = [row.get(column_name, '') for row in data 
              if row.get(column_name, '').strip()]
    fill_value = calculate_mode(values) or default
    
    for row in data:
        if not row.get(column_name, '').strip():
            row[column_name] = fill_value


# =============================================================================
# ФУНКЦИИ ОБНАРУЖЕНИЯ ВЫБРОСОВ
# =============================================================================

def detect_outliers(data: List[Dict], column_name: str) -> Set[int]:
    """
    Обнаружение выбросов методами IQR и Z-score.
    
    IQR: значения за пределами [Q1 - 1.5*IQR, Q3 + 1.5*IQR]
    Z-score: |z| > 3
    
    Args:
        data: Список данных
        column_name: Название столбца
        
    Returns:
        Множество индексов строк с выбросами
    """
    numeric_values = get_numeric_values(data, column_name)
    if len(numeric_values) < 4:
        return set()
    
    outliers = set()
    
    # IQR метод
    sorted_values = sorted(numeric_values)
    n = len(sorted_values)
    q1, q3 = sorted_values[n // 4], sorted_values[3 * n // 4]
    iqr = q3 - q1
    lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    
    # Z-score метод
    mean_val = sum(numeric_values) / len(numeric_values)
    std_val = (sum((x - mean_val) ** 2 for x in numeric_values) / len(numeric_values)) ** 0.5
    
    for idx, row in enumerate(data):
        val = row.get(column_name, '')
        if is_numeric(val):
            num_val = float(val)
            # IQR или Z-score выброс
            is_iqr_outlier = num_val < lower or num_val > upper
            is_zscore_outlier = std_val > 0 and abs((num_val - mean_val) / std_val) > 3
            if is_iqr_outlier or is_zscore_outlier:
                outliers.add(idx)
    
    return outliers


def check_anomalies(data: List[Dict], column_name: str) -> Set[int]:
    """
    Проверка на аномалии (нереалистичные значения).
    
    Правила для Titanic датасета:
    - Age: 0-120 лет
    - Fare: 0-10000
    - SibSp, Parch: >= 0
    
    Args:
        data: Список данных
        column_name: Название столбца
        
    Returns:
        Множество индексов строк с аномалиями
    """
    anomalies = set()
    
    # Правила валидации для разных столбцов
    rules: Dict[str, Callable[[float], bool]] = {
        'Age': lambda v: v < 0 or v > 120,
        'Fare': lambda v: v < 0 or v > 10000,
        'SibSp': lambda v: v < 0,
        'Parch': lambda v: v < 0
    }
    
    if column_name in rules:
        for idx, row in enumerate(data):
            val = row.get(column_name, '')
            if is_numeric(val) and rules[column_name](float(val)):
                anomalies.add(idx)
    
    return anomalies


def remove_outliers(data: List[Dict], indices: Set[int]) -> List[Dict]:
    """Удаление строк по указанным индексам."""
    return [row for idx, row in enumerate(data) if idx not in indices]


# =============================================================================
# ОСНОВНОЙ КОД
# =============================================================================

# Пути к файлам
INPUT_FILE = Path(__file__).parent / 'datasets' / 'titanic.csv'
OUTPUT_FILE = Path(__file__).parent / 'datasets' / 'titanic_cleaned.csv'

# Настройки столбцов
NUMERIC_COLS = ['Age', 'Fare', 'SibSp', 'Parch']
CATEGORICAL_COLS = ['Cabin', 'Embarked']

print("=" * 80)
print("ОЧИСТКА ДАННЫХ TITANIC")
print("=" * 80)

header, data = read_csv_file(INPUT_FILE)

print(f"\nЗагружено: {len(data)} записей, {len(header)} столбцов")

# Шаг 2: Анализ пропущенных значений
print("\n2. АНАЛИЗ ПРОПУЩЕННЫХ ЗНАЧЕНИЙ")
print("-" * 80)
for col in header:
    missing = sum(1 for row in data if not row.get(col, '').strip())
    if missing > 0:
        print(f"{col:<20} Пропущено: {missing:>4} ({(missing/len(data)*100):>5.1f}%)")

# Шаг 3: Заполнение пропусков
print("\n3. ОБРАБОТКА ПРОПУЩЕННЫХ ЗНАЧЕНИЙ")
print("-" * 80)

# Числовые столбцы - заполнение медианой
for col in NUMERIC_COLS:
    if col in header:
        before = sum(1 for row in data 
                    if not row.get(col, '').strip() or not is_numeric(row.get(col, '')))
        fill_missing_numeric(data, col)
        after = sum(1 for row in data 
                   if not row.get(col, '').strip() or not is_numeric(row.get(col, '')))
        print(f"{col}: заполнено {before - after} пропусков")

# Категориальные столбцы - заполнение модой
for col in CATEGORICAL_COLS:
    if col in header:
        before = sum(1 for row in data if not row.get(col, '').strip())
        fill_missing_categorical(data, col)
        after = sum(1 for row in data if not row.get(col, '').strip())
        print(f"{col}: заполнено {before - after} пропусков")

# Шаг 4: Обнаружение выбросов и аномалий
print("\n4. ОБНАРУЖЕНИЕ ВЫБРОСОВ И АНОМАЛИЙ")
print("-" * 80)
all_problems = set()
for col in NUMERIC_COLS:
    if col in header:
        outliers = detect_outliers(data, col)
        anomalies = check_anomalies(data, col)
        problems = outliers | anomalies
        all_problems.update(problems)
        if problems:
            print(f"{col}: {len(outliers)} выбросов, {len(anomalies)} аномалий")

print(f"Всего проблемных строк: {len(all_problems)}")

# Шаг 5: Итеративное удаление выбросов
print("\n5. УДАЛЕНИЕ ВЫБРОСОВ И АНОМАЛИЙ")
print("-" * 80)
cleaned_data = data.copy()
MAX_ITERATIONS = 10

for iteration in range(1, MAX_ITERATIONS + 1):
    problems = set()
    
    for col in NUMERIC_COLS:
        if col in header:
            problems.update(detect_outliers(cleaned_data, col) | 
                          check_anomalies(cleaned_data, col))
    
    if not problems:
        print(f"Итерация {iteration}: выбросов и аномалий не обнаружено")
        break
    
    print(f"Итерация {iteration}: удалено {len(problems)} строк, "
          f"осталось {len(cleaned_data) - len(problems)}")
    cleaned_data = remove_outliers(cleaned_data, problems)

# Шаг 6: Финальная проверка
print("\n6. ФИНАЛЬНАЯ ПРОВЕРКА")
print("-" * 80)
final_missing = sum(1 for col in header 
                    for row in cleaned_data if not row.get(col, '').strip())
final_outliers = set()
for col in NUMERIC_COLS:
    if col in header:
        final_outliers.update(detect_outliers(cleaned_data, col) | 
                             check_anomalies(cleaned_data, col))

print(f"Пропусков: {'не обнаружено' if final_missing == 0 else final_missing}")
print(f"Выбросов: {'не обнаружено' if not final_outliers else len(final_outliers)}")
print(f"Аномалий: {'не обнаружено' if not final_outliers else len(final_outliers)}")

# Шаг 7: Сохранение результата
write_csv_file(OUTPUT_FILE, header, cleaned_data)
print(f"\n7. СОХРАНЕНИЕ: {OUTPUT_FILE}")

# Итоговая статистика
removed = len(data) - len(cleaned_data)
removed_pct = removed / len(data) * 100
print(f"\nИТОГО: {len(data)} → {len(cleaned_data)} записей "
      f"(удалено {removed}, {removed_pct:.1f}%)")
print("=" * 80)
print("ОЧИСТКА ЗАВЕРШЕНА!")
print("=" * 80)
