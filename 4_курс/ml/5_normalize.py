"""
Нормализация и масштабирование данных.

Скрипт демонстрирует 4 метода нормализации:
1. Min-Max нормализация: x' = (x - min) / (max - min)
2. Z-score стандартизация: x' = (x - mean) / variance
3. Десятичное масштабирование: x' = x / 10^j
4. Нормализация отношением: x' = x / std

Входные данные: datasets/ds.csv
Выходные данные: datasets/ds_processed.csv
"""

import csv
from pathlib import Path
from typing import List, Dict, Tuple, Optional, Any

# Попытка импорта sklearn для проверки результатов
try:
    from sklearn.preprocessing import MinMaxScaler, StandardScaler
    import numpy as np
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False


# =============================================================================
# ФУНКЦИИ ЧТЕНИЯ/ЗАПИСИ ДАННЫХ
# =============================================================================

def read_csv_file(filepath: str) -> Tuple[List[str], List[Dict[str, Any]]]:
    """
    Чтение CSV файла с автоматическим преобразованием числовых значений.
    
    Args:
        filepath: Путь к CSV файлу
        
    Returns:
        Кортеж (заголовок, данные в виде списка словарей)
    """
    with open(filepath, 'r', encoding='utf-8') as f:
        reader = csv.reader(f)
        header = next(reader)
        data = []
        
        for row in reader:
            row_dict = {}
            for idx, col_name in enumerate(header):
                if idx < len(row):
                    try:
                        row_dict[col_name] = float(row[idx])
                    except ValueError:
                        row_dict[col_name] = row[idx]
                else:
                    row_dict[col_name] = None
            data.append(row_dict)
    
    return header, data


def get_column_values(data: List[Dict], column_name: str) -> List[float]:
    """Извлечение числовых значений столбца."""
    return [row[column_name] for row in data 
            if column_name in row and row[column_name] is not None]


def write_csv_with_new_columns(filepath: str, header: List[str], 
                                data: List[Dict], new_columns: Dict[str, List]) -> None:
    """Запись CSV с добавлением новых столбцов."""
    with open(filepath, 'w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(header + list(new_columns.keys()))
        
        for idx, row in enumerate(data):
            row_values = [row.get(col, '') for col in header]
            row_values.extend([col_data[idx] if idx < len(col_data) else '' 
                              for col_data in new_columns.values()])
            writer.writerow(row_values)


# =============================================================================
# СТАТИСТИЧЕСКИЕ ФУНКЦИИ
# =============================================================================

def calculate_stats(data: List[float]) -> Tuple[Optional[float], ...]:
    """
    Вычисление базовой статистики: min, max, mean, std.
    
    Args:
        data: Список числовых значений
        
    Returns:
        Кортеж (min, max, mean, std)
    """
    if not data:
        return None, None, None, None
    
    n = len(data)
    min_val, max_val = min(data), max(data)
    mean_val = sum(data) / n
    std_val = (sum((x - mean_val) ** 2 for x in data) / n) ** 0.5
    
    return min_val, max_val, mean_val, std_val


# =============================================================================
# ФУНКЦИИ НОРМАЛИЗАЦИИ
# =============================================================================

def normalize_minmax(data: List[float]) -> List[float]:
    """
    Min-Max нормализация: приводит значения к диапазону [0, 1].
    
    Формула: x' = (x - min) / (max - min)
    
    Args:
        data: Список числовых значений
        
    Returns:
        Нормализованные значения
    """
    if not data:
        return []
    
    min_val, max_val = min(data), max(data)
    range_val = max_val - min_val
    
    if range_val == 0:
        return [0.0] * len(data)
    
    return [(x - min_val) / range_val for x in data]


def standardize_zscore(data: List[float]) -> List[float]:
    """
    Z-score стандартизация с использованием дисперсии.
    
    Формула: x' = (x - mean) / variance
    
    Args:
        data: Список числовых значений
        
    Returns:
        Стандартизованные значения
    """
    if not data:
        return []
    
    mean_val = sum(data) / len(data)
    variance = sum((x - mean_val) ** 2 for x in data) / len(data)
    
    if variance == 0:
        return [0.0] * len(data)
    
    return [(x - mean_val) / variance for x in data]


def normalize_decimal_scaling(data: List[float]) -> List[float]:
    """
    Десятичное масштабирование.
    
    Формула: x' = x / 10^j, где j — минимальная степень 10 > max(|x|)
    
    Args:
        data: Список числовых значений
        
    Returns:
        Масштабированные значения
    """
    if not data:
        return []
    
    max_abs = abs(max(data, key=abs))
    if max_abs == 0:
        return [0.0] * len(data)
    
    # Находим минимальную степень 10, большую max_abs
    power = 1
    while power < max_abs:
        power *= 10
    
    return [x / power for x in data]


def normalize_ratio(data: List[float]) -> List[float]:
    """
    Нормализация отношением к стандартному отклонению.
    
    Формула: x' = x / std
    
    Args:
        data: Список числовых значений
        
    Returns:
        Нормализованные значения
    """
    if not data:
        return []
    
    mean_val = sum(data) / len(data)
    std_val = (sum((x - mean_val) ** 2 for x in data) / len(data)) ** 0.5
    
    if std_val == 0:
        return [0.0] * len(data)
    
    return [x / std_val for x in data]


# =============================================================================
# ФУНКЦИИ ВЫВОДА
# =============================================================================

def print_normalization_result(title: str, formula: str, data_array: List[float], 
                               normalized_data: List[float], 
                               stats_info: Optional[Dict[str, Any]] = None) -> None:
    """Вывод результатов нормализации."""
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)
    print(f"Формула: {formula}")
    
    if stats_info:
        for key, value in stats_info.items():
            print(f"{key}: {value}")
    
    print(f"\nПервые 5 значений:")
    for i in range(min(5, len(data_array))):
        print(f"  {data_array[i]:.4f} -> {normalized_data[i]:.6f}")


def print_stats(title: str, stats_data: List[float]) -> None:
    """Вывод статистики по данным."""
    min_val, max_val, mean_val, std_val = calculate_stats(stats_data)
    print(f"\n{title}:")
    print(f"  Минимум: {min_val:.6f}")
    print(f"  Максимум: {max_val:.6f}")
    print(f"  Среднее: {mean_val:.6f}")
    if std_val is not None:
        print(f"  Стандартное отклонение: {std_val:.6f}")


# =============================================================================
# ОСНОВНОЙ КОД
# =============================================================================

# Пути к файлам
INPUT_FILE = Path(__file__).parent / 'datasets' / 'ds.csv'
OUTPUT_FILE = Path(__file__).parent / 'datasets' / 'ds_processed.csv'

header, data = read_csv_file(INPUT_FILE)

print("=" * 80)
print("НОРМАЛИЗАЦИЯ И МАСШТАБИРОВАНИЕ ДАННЫХ")
print("=" * 80)

print("\nАнализ числовых столбцов:")
print("-" * 80)
for col in ['Feature1', 'Feature2', 'Feature3', 'Feature4']:
    col_data = get_column_values(data, col)
    min_val, max_val, mean_val, std_val = calculate_stats(col_data)
    print(f"{col}:")
    print(f"  Минимум: {min_val:.4f}, Максимум: {max_val:.4f}, Среднее: {mean_val:.4f}, "
          f"Стд. откл.: {std_val:.4f}, Разброс: {max_val - min_val:.4f}\n")

selected_column = 'Feature4'
print(f"Выбранный столбец: {selected_column}")
print("Обоснование: Feature4 имеет наибольший разброс значений.\n")

data_array = get_column_values(data, selected_column)

normalized_manual = normalize_minmax(data_array)
min_val, max_val = min(data_array), max(data_array)
print_normalization_result("1. НОРМАЛИЗАЦИЯ (Min-Max Scaling)", 
                          "x_norm = (x - min) / (max - min)",
                          data_array, normalized_manual,
                          {"Минимум": min_val, "Максимум": max_val, "Размах": max_val - min_val})

if SKLEARN_AVAILABLE:
    data_np = np.array(data_array).reshape(-1, 1)
    normalized_sklearn = MinMaxScaler().fit_transform(data_np).flatten()
    max_diff = max(abs(normalized_manual[i] - normalized_sklearn[i]) for i in range(len(normalized_manual)))
    print(f"\nПроверка sklearn: максимальное расхождение = {max_diff:.10f}")

scaled_manual = standardize_zscore(data_array)
mean_val = sum(data_array) / len(data_array)
variance = sum((x - mean_val) ** 2 for x in data_array) / len(data_array)
print_normalization_result("2. МАСШТАБИРОВАНИЕ (Z-score с дисперсией)", 
                          "x_scaled = (x - mean) / variance",
                          data_array, scaled_manual,
                          {"Среднее": f"{mean_val:.4f}", "Дисперсия": f"{variance:.4f}"})

if SKLEARN_AVAILABLE:
    scaled_sklearn = StandardScaler().fit_transform(data_np).flatten()
    max_diff = max(abs(scaled_manual[i] - scaled_sklearn[i]) for i in range(len(scaled_manual)))
    print(f"\nПроверка sklearn: максимальное расхождение = {max_diff:.10f}")

max_abs = abs(max(data_array, key=abs))
power = 1
while power < max_abs:
    power *= 10
decimal_scaled = normalize_decimal_scaling(data_array)
print_normalization_result("3. ДЕСЯТИЧНОЕ МАСШТАБИРОВАНИЕ", 
                          f"x_scaled = x / (10^j), где j - минимальная степень 10 > max(|x|)",
                          data_array, decimal_scaled,
                          {"Максимум": f"{max(data_array):.4f}", "Степень 10": power})

mean_val = sum(data_array) / len(data_array)
std_val = (sum((x - mean_val) ** 2 for x in data_array) / len(data_array)) ** 0.5
ratio_normalized = normalize_ratio(data_array)
print_normalization_result("4. НОРМАЛИЗАЦИЯ ОТНОШЕНИЕМ (со стандартным отклонением)", 
                          "x_norm = x / std",
                          data_array, ratio_normalized,
                          {"Стд. откл.": f"{std_val:.4f}"})

print("\n" + "="*80)
print("5. СОЗДАНИЕ НОВЫХ СТОЛБЦОВ")
print("="*80)

col_names = {
    'minmax': f'{selected_column}_minmax',
    'zscore': f'{selected_column}_zscore',
    'decimal': f'{selected_column}_decimal',
    'ratio': f'{selected_column}_ratio'
}
normalized_data = {
    'minmax': normalized_manual,
    'zscore': scaled_manual,
    'decimal': decimal_scaled,
    'ratio': ratio_normalized
}

for idx, row in enumerate(data):
    for key, col_name in col_names.items():
        row[col_name] = normalized_data[key][idx] if idx < len(normalized_data[key]) else None

print("Созданы столбцы:", ", ".join([f"{name} ({desc})" for name, desc in 
      [(col_names['minmax'], 'минимаксная'), (col_names['zscore'], 'Z-нормализация'),
       (col_names['decimal'], 'десятичное'), (col_names['ratio'], 'отношением')]]))

# Вывод первых 5 строк
print(f"\nПервые 5 строк:")
print(f"{'Index':<6} {selected_column:<15} " + " ".join([f"{name:<20}" for name in col_names.values()]))
print("-" * 100)
for i in range(min(5, len(data))):
    row = data[i]
    values = [row.get(selected_column, '')] + [row.get(name, '') for name in col_names.values()]
    print(f"{i:<6} " + " ".join([f"{v:<20.6f}" if isinstance(v, (int, float)) else f"{v:<20}" for v in values]))

for key, desc in [('minmax', 'минимаксной'), ('zscore', 'Z-нормализации'), 
                  ('decimal', 'десятичного масштабирования'), ('ratio', 'нормализации отношением')]:
    stats = get_column_values(data, col_names[key])
    print_stats(f"Статистика {desc}", stats)

new_columns = {col_names[key]: normalized_data[key] for key in col_names.keys()}
write_csv_with_new_columns(OUTPUT_FILE, header, data, new_columns)
print(f"\nДанные сохранены в файл: {OUTPUT_FILE}")

print("\n" + "="*80)
print("Обработка завершена успешно!")
print("="*80)
