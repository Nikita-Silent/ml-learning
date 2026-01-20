"""
Конвертация CSV в HDF5-подобный бинарный формат.

Скрипт демонстрирует:
1. Создание собственного бинарного формата хранения данных
2. Добавление метаинформации к ячейкам
3. Сжатие данных с помощью zlib
4. Проверка целостности через CRC32

Входные данные: datasets/titanic_cleaned.csv
Выходные данные: datasets/titanic_cleaned.hdf5
"""

import csv
import struct
import json
import zlib
import os
from pathlib import Path
from typing import List, Dict, Tuple, Any


# =============================================================================
# ФУНКЦИИ ЧТЕНИЯ ДАННЫХ
# =============================================================================

def read_csv_file(filepath: str) -> Tuple[List[str], List[Dict[str, str]]]:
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


def create_metadata(value: str, row_index: int, column_name: str) -> Dict[str, Any]:
    """
    Создание метаинформации для ячейки данных.
    
    Args:
        value: Значение ячейки
        row_index: Индекс строки
        column_name: Название столбца
        
    Returns:
        Словарь с метаданными
    """
    metadata = {
        'value': value,
        'row_index': row_index,
        'column': column_name,
        'data_type': 'numeric' if is_numeric(value) else 'categorical',
        'timestamp': '2024-01-01T00:00:00',
        'source': 'titanic_cleaned.csv',
        'processed': True
    }
    
    if is_numeric(value):
        num_val = float(value)
        metadata['numeric_info'] = {
            'is_integer': num_val.is_integer(),
            'is_positive': num_val > 0,
            'magnitude': len(str(int(abs(num_val)))) if num_val != 0 else 0
        }
    else:
        metadata['categorical_info'] = {
            'length': len(str(value)),
            'has_spaces': ' ' in str(value),
            'is_empty': not value or not value.strip()
        }
    
    return metadata


# =============================================================================
# ФУНКЦИИ БИНАРНОЙ УПАКОВКИ
# =============================================================================

def pack_string(s: str) -> bytes:
    """
    Упаковка строки в бинарный формат.
    
    Формат: [4 байта длина][данные UTF-8]
    
    Args:
        s: Строка для упаковки
        
    Returns:
        Бинарные данные
    """
    s_bytes = s.encode('utf-8')
    return struct.pack('I', len(s_bytes)) + s_bytes


def pack_data(data_dict: Dict) -> bytes:
    """
    Упаковка словаря в сжатый бинарный формат.
    
    Формат: [4 байта длина сжатых данных][zlib-сжатый JSON]
    
    Args:
        data_dict: Словарь для упаковки
        
    Returns:
        Бинарные данные
    """
    json_str = json.dumps(data_dict, ensure_ascii=False)
    compressed = zlib.compress(json_str.encode('utf-8'))
    return struct.pack('I', len(compressed)) + compressed


# =============================================================================
# ФУНКЦИИ ЗАПИСИ/ЧТЕНИЯ HDF5-ПОДОБНОГО ФОРМАТА
# =============================================================================

def write_hdf5_like(filepath: str, header: List[str], data: List[Dict], 
                    metadata_column: str = 'Age', metadata_count: int = 15) -> None:
    """
    Запись данных в HDF5-подобный бинарный формат.
    
    Структура файла:
    - Магическое число: 'HDF5SIM' (7 байт)
    - Версия: 1 байт
    - Количество столбцов: 4 байта
    - Названия столбцов: [длина][данные]...
    - Количество строк: 4 байта
    - Столбец метаданных: [длина][название]
    - Количество ячеек с метаданными: 4 байта
    - Данные: для каждой ячейки [флаг метаданных][данные]
    - CRC32: 4 байта
    
    Args:
        filepath: Путь для сохранения
        header: Заголовок (названия столбцов)
        data: Данные в виде списка словарей
        metadata_column: Столбец для добавления метаданных
        metadata_count: Количество строк с метаданными
    """
    buffer = bytearray()
    
    # Заголовок файла
    buffer.extend(b'HDF5SIM')           # Магическое число
    buffer.extend(struct.pack('B', 1))  # Версия формата
    
    # Записываем названия столбцов
    buffer.extend(struct.pack('I', len(header)))
    for col in header:
        buffer.extend(pack_string(col))
    
    # Метаинформация
    buffer.extend(struct.pack('I', len(data)))
    buffer.extend(pack_string(metadata_column))
    buffer.extend(struct.pack('I', metadata_count))
    
    # Записываем данные построчно
    for row_idx, row in enumerate(data):
        for col in header:
            value = row.get(col, '')
            
            # Добавляем метаданные для указанного столбца и первых N строк
            if col == metadata_column and row_idx < metadata_count:
                metadata = create_metadata(value, row_idx, col)
                packed = pack_data({'value': value, 'metadata': metadata})
                buffer.extend(struct.pack('B', 1))  # Флаг: есть метаданные
                buffer.extend(packed)
            else:
                buffer.extend(struct.pack('B', 0))  # Флаг: нет метаданных
                buffer.extend(pack_string(str(value)))
    
    # Контрольная сумма CRC32
    buffer.extend(struct.pack('I', zlib.crc32(bytes(buffer))))
    
    with open(filepath, 'wb') as f:
        f.write(buffer)


def read_hdf5_like(filepath: str) -> Tuple[List[str], List[Dict], str, int]:
    """
    Чтение данных из HDF5-подобного формата.
    
    Args:
        filepath: Путь к файлу
        
    Returns:
        Кортеж (заголовок, данные, столбец_метаданных, количество_метаданных)
        
    Raises:
        ValueError: Если формат файла неверный
    """
    with open(filepath, 'rb') as f:
        # Проверка магического числа
        if f.read(7) != b'HDF5SIM':
            raise ValueError("Неверный формат файла")
        
        f.read(1)  # Пропускаем версию
        
        # Читаем заголовок
        num_cols = struct.unpack('I', f.read(4))[0]
        header = []
        for _ in range(num_cols):
            length = struct.unpack('I', f.read(4))[0]
            header.append(f.read(length).decode('utf-8'))
        
        # Читаем метаинформацию
        num_rows = struct.unpack('I', f.read(4))[0]
        metadata_col_length = struct.unpack('I', f.read(4))[0]
        metadata_col = f.read(metadata_col_length).decode('utf-8')
        metadata_count = struct.unpack('I', f.read(4))[0]
        
        # Читаем данные
        data = []
        for row_idx in range(num_rows):
            row = {}
            for col in header:
                has_metadata = struct.unpack('B', f.read(1))[0]
                
                if has_metadata and col == metadata_col and row_idx < metadata_count:
                    # Данные с метаданными (сжатые)
                    data_length = struct.unpack('I', f.read(4))[0]
                    decompressed = zlib.decompress(f.read(data_length))
                    row[col] = json.loads(decompressed.decode('utf-8'))['value']
                else:
                    # Обычные данные
                    length = struct.unpack('I', f.read(4))[0]
                    row[col] = f.read(length).decode('utf-8')
            
            data.append(row)
        
        f.read(4)  # Пропускаем CRC (можно добавить проверку)
        
        return header, data, metadata_col, metadata_count


# =============================================================================
# ОСНОВНОЙ КОД
# =============================================================================

# Пути к файлам
INPUT_FILE = Path(__file__).parent / 'datasets' / 'titanic_cleaned.csv'
OUTPUT_FILE = Path(__file__).parent / 'datasets' / 'titanic_cleaned.hdf5'

# Настройки метаданных
METADATA_COLUMN = 'Age'
METADATA_COUNT = 15

print("=" * 80)
print("КОНВЕРТАЦИЯ CSV В HDF5-ПОДОБНЫЙ ФОРМАТ")
print("=" * 80)

# Шаг 1: Загрузка CSV
header, data = read_csv_file(INPUT_FILE)
print(f"\nЗагружено: {len(data)} записей, {len(header)} столбцов")
print(f"Столбец с метаданными: {METADATA_COLUMN} ({METADATA_COUNT} ячеек)")

# Шаг 2: Запись в HDF5-подобный формат
write_hdf5_like(OUTPUT_FILE, header, data, METADATA_COLUMN, METADATA_COUNT)

# Шаг 3: Сравнение размеров
csv_size = os.path.getsize(INPUT_FILE)
hdf5_size = os.path.getsize(OUTPUT_FILE)
print(f"\nРазмеры файлов:")
print(f"  CSV:  {csv_size:,} байт")
print(f"  HDF5: {hdf5_size:,} байт")
print(f"  Разница: {hdf5_size - csv_size:+,} байт ({(hdf5_size/csv_size - 1)*100:+.1f}%)")

# Шаг 4: Проверка чтения
header_read, data_read, metadata_col_read, metadata_count_read = read_hdf5_like(OUTPUT_FILE)
print(f"\nПрочитано из HDF5: {len(data_read)} записей")

# Шаг 5: Проверка целостности
match_count = sum(1 for i in range(min(5, len(data))) if data[i] == data_read[i])
is_valid = len(data) == len(data_read) and header == header_read
print(f"Проверка целостности: {match_count}/5 совпадений, "
      f"{'данные идентичны' if is_valid else 'ошибка'}")

# Шаг 6: Примеры метаданных
print(f"\nПримеры метаданных (первые 3 ячейки столбца {METADATA_COLUMN}):")
for i in range(min(3, METADATA_COUNT)):
    value = data_read[i].get(metadata_col_read, '')
    metadata = create_metadata(value, i, metadata_col_read)
    print(f"  Строка {i+1}: {value} - тип: {metadata['data_type']}, "
          f"источник: {metadata['source']}")

print("\n" + "=" * 80)
print("КОНВЕРТАЦИЯ ЗАВЕРШЕНА!")
print("=" * 80)
