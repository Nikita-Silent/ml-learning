"""
Обработка данных: заполнение пропущенных значений.

Скрипт демонстрирует методы заполнения пропусков:
- Forward fill (заполнение вперёд)
- Backward fill (заполнение назад)
- Заполнение на основе маппинга (город -> страна)

Входные данные: data.txt (CSV с разделителем ;)
"""

from pathlib import Path
from typing import List, Optional, Dict, Any


# =============================================================================
# ФУНКЦИИ ЗАПОЛНЕНИЯ ПРОПУСКОВ
# =============================================================================

def backward_fill(data: List[List[str]], col_idx: int) -> None:
    """
    Заполнение пропусков следующим значением (обратный проход).
    
    Проходит по данным снизу вверх, заполняя пустые ячейки
    первым найденным значением ниже.
    
    Args:
        data: Список строк данных (изменяется in-place)
        col_idx: Индекс столбца для обработки
    """
    next_val = None
    for idx in range(len(data) - 1, -1, -1):
        if data[idx][col_idx]:
            next_val = data[idx][col_idx]
        elif next_val:
            data[idx][col_idx] = next_val


def forward_fill(data: List[List[str]], col_idx: int) -> None:
    """
    Заполнение пропусков предыдущим значением (прямой проход).
    
    Проходит по данным сверху вниз, заполняя пустые ячейки
    последним встреченным значением.
    
    Args:
        data: Список строк данных (изменяется in-place)
        col_idx: Индекс столбца для обработки
    """
    prev_val = None
    for row in data:
        if row[col_idx]:
            prev_val = row[col_idx]
        elif prev_val:
            row[col_idx] = prev_val


def fill_categorical(data: List[List[str]], col_idx: int, 
                     mapping: Optional[Dict[str, Any]] = None, 
                     default_value: str = 'Неизвестно') -> None:
    """
    Универсальная функция для заполнения категориальных данных.
    
    Применяет стратегии заполнения в порядке:
    1. Маппинг (если указан) - заполнение на основе связанного столбца
    2. Backward fill - заполнение следующим значением
    3. Forward fill - заполнение предыдущим значением
    4. Default value - значение по умолчанию для оставшихся пропусков
    
    Args:
        data: Список строк данных (изменяется in-place)
        col_idx: Индекс столбца для обработки
        mapping: Словарь с ключами 'key_idx' и 'map' для заполнения по связи
        default_value: Значение по умолчанию для незаполненных ячеек
    """
    # Шаг 1: Заполнение по маппингу (если указан)
    if mapping:
        for row in data:
            key_val = row[mapping['key_idx']]
            if not row[col_idx] and key_val and key_val in mapping['map']:
                row[col_idx] = mapping['map'][key_val]
    
    # Шаг 2: Forward/Backward fill
    backward_fill(data, col_idx)
    forward_fill(data, col_idx)
    
    # Шаг 3: Заполнение оставшихся значением по умолчанию
    for row in data:
        if not row[col_idx]:
            row[col_idx] = default_value


# =============================================================================
# ОСНОВНОЙ КОД
# =============================================================================

# Путь к файлу данных
DATA_FILE = Path(__file__).parent / 'datasets' / 'data.txt'

print("=" * 80)
print("ОРИГИНАЛЬНЫЕ ДАННЫЕ (до обработки)")
print("=" * 80)

# Чтение данных из CSV файла
data = []
with open(DATA_FILE, 'r', encoding='utf-8') as f:
    header = f.readline().strip().split(';')
    for line in f:
        data.append(line.strip().split(';'))

# Индексы столбцов (константы)
CITY_IDX, POP_IDX, COUNTRY_IDX = 0, 1, 2

# Отображение оригинальных данных
print(f"{'№':<4} {header[0]:<20} {header[1]:<20} {header[2]:<20}")
print("-" * 80)
for idx, row in enumerate(data, 1):
    display_row = [str(idx)] + [val if val else '[ПУСТО]' for val in row]
    print(f"{display_row[0]:<4} {display_row[1]:<20} {display_row[2]:<20} {display_row[3]:<20}")
print("\n")

# Заполнение пропусков в столбце населения (числовой)
fill_categorical(data, POP_IDX, default_value='0.0')
for row in data:
    row[POP_IDX] = str(round(float(row[POP_IDX]), 1))

# Заполнение пропусков в столбце города
fill_categorical(data, CITY_IDX)

# Создание маппинга: город -> страна (для заполнения страны по городу)
city_country_map = {row[CITY_IDX]: row[COUNTRY_IDX] 
                    for row in data if row[CITY_IDX] and row[COUNTRY_IDX]}
fill_categorical(data, COUNTRY_IDX, {'key_idx': CITY_IDX, 'map': city_country_map})
print("=" * 80)
print("МОДИФИЦИРОВАННЫЕ ДАННЫЕ (после обработки)")
print("=" * 80)
print(f"{'№':<4} {header[0]:<20} {header[1]:<20} {header[2]:<20}")
print("-" * 80)
for idx, row in enumerate(data, 1):
    print(f"{str(idx):<4} {row[0]:<20} {row[1]:<20} {row[2]:<20}")
print("\n")

# Сохранение обработанных данных
with open(DATA_FILE, 'w', encoding='utf-8') as f:
    f.write(';'.join(header) + '\n')
    for row in data:
        f.write(';'.join(row) + '\n')

print("=" * 80)
print(f"Данные успешно сохранены в файл {DATA_FILE}")
print("=" * 80)
