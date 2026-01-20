"""
Сравнение различных методов чтения файлов.

Скрипт сравнивает производительность 5 методов чтения:
1. mmap (memory-mapped файл)
2. Бинарное чтение с декодированием
3. NumPy loadtxt
4. Regex обработка
5. CSV reader

Результат: рейтинг методов по скорости выполнения.
"""

import time
import mmap
import re
import csv
import numpy as np
from pathlib import Path


# =============================================================================
# МЕТОДЫ ЧТЕНИЯ ФАЙЛОВ
# =============================================================================

def method_mmap(filepath: str) -> str:
    """
    Метод чтения через memory-mapped файл.
    
    Эффективен для больших файлов, так как не загружает весь файл в память.
    
    Args:
        filepath: Путь к файлу
        
    Returns:
        Содержимое файла в виде строки
    """
    with open(filepath, 'r', encoding='utf-8') as f:
        with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
            content = mm.read().decode('utf-8')
    return content


def method_read_binary_decode(filepath: str) -> str:
    """
    Чтение файла в бинарном режиме с последующей декодировкой.
    
    Быстрый метод, минимизирующий накладные расходы на преобразование.
    
    Args:
        filepath: Путь к файлу
        
    Returns:
        Содержимое файла в виде строки
    """
    with open(filepath, 'rb') as f:
        content = f.read().decode('utf-8')
    return content


def method_numpy_loadtxt(filepath: str) -> str:
    """
    Чтение файла с помощью numpy.loadtxt().
    
    Удобен для числовых данных, но менее эффективен для текста.
    При ошибке использует genfromtxt как fallback.
    
    Args:
        filepath: Путь к файлу
        
    Returns:
        Содержимое файла в виде строки
    """
    try:
        data = np.loadtxt(filepath, dtype=str, delimiter='\n', encoding='utf-8')
    except Exception:
        # Fallback на genfromtxt при ошибках парсинга
        data = np.genfromtxt(filepath, dtype=str, delimiter='\n', 
                            encoding='utf-8', filling_values='')
    
    # Преобразование numpy array в строку
    if isinstance(data, np.ndarray):
        content = str(data) if data.ndim == 0 else '\n'.join(data)
    else:
        content = str(data)
    
    return content


def method_regex(filepath: str) -> str:
    """
    Чтение файла с нормализацией переносов строк через regex.
    
    Полезен при работе с файлами разных платформ (CRLF -> LF).
    
    Args:
        filepath: Путь к файлу
        
    Returns:
        Содержимое файла с унифицированными переносами строк
    """
    with open(filepath, 'r', encoding='utf-8') as f:
        content = f.read()
    # Нормализация переносов строк Windows -> Unix
    return re.sub(r'\r\n', '\n', content)


def method_csv_reader(filepath: str) -> str:
    """
    Чтение файла с помощью csv.reader().
    
    Подходит для CSV-подобных файлов с разделителями.
    
    Args:
        filepath: Путь к файлу
        
    Returns:
        Содержимое файла в виде строки
    """
    content = []
    with open(filepath, 'r', encoding='utf-8', newline='') as f:
        csv_reader = csv.reader(f)
        for row in csv_reader:
            content.append(','.join(row))
    return '\n'.join(content)


def measure_time(func: callable, filepath: str, iterations: int = 100) -> tuple:
    """
    Измеряет среднее время выполнения функции чтения файла.
    
    Args:
        func: Функция для тестирования
        filepath: Путь к файлу
        iterations: Количество итераций для усреднения
        
    Returns:
        Кортеж (среднее_время, мин_время, макс_время, результат)
    """
    times = []
    result = None
    
    for _ in range(iterations):
        start = time.perf_counter()
        result = func(filepath)
        end = time.perf_counter()
        times.append(end - start)
    
    avg_time = sum(times) / len(times)
    min_time = min(times)
    max_time = max(times)
    
    return avg_time, min_time, max_time, result


# =============================================================================
# ОСНОВНАЯ ФУНКЦИЯ
# =============================================================================

def main():
    """Запуск бенчмарка всех методов чтения файлов."""
    # Путь к тестовому файлу (в папке datasets)
    filepath = Path(__file__).parent / 'datasets' / 'lorem_ipsum.txt'
    
    if not filepath.exists():
        print(f"Ошибка: файл {filepath} не найден!")
        return
    
    # Список методов для тестирования: (название, функция)
    methods = [
        ("1. mmap - memory-mapped файл", method_mmap),
        ("2. Чтение в бинарном режиме + decode", method_read_binary_decode),
        ("3. numpy.loadtxt() - чтение через numpy", method_numpy_loadtxt),
        ("4. Регулярные выражения (regex)", method_regex),
        ("5. csv.reader() - чтение через CSV reader", method_csv_reader),
    ]
    
    print("=" * 70)
    print("Сравнение методов чтения файла")
    print("=" * 70)
    print(f"Файл: {filepath}")
    print(f"Размер файла: {filepath.stat().st_size} байт")
    print(f"Количество итераций для каждого метода: 100")
    print("=" * 70)
    print()
    
    results = []
    
    for name, method in methods:
        try:
            avg_time, min_time, max_time, result = measure_time(method, filepath, iterations=100)
            results.append((name, avg_time, min_time, max_time, method))
            
            print(f"{name}")
            print(f"  Среднее время: {avg_time*1000:.4f} мс")
            print(f"  Минимальное время: {min_time*1000:.4f} мс")
            print(f"  Максимальное время: {max_time*1000:.4f} мс")
            print(f"  Прочитано символов: {len(str(result))}")
            print()
        except Exception as e:
            print(f"{name}")
            print(f"  ОШИБКА: {e}")
            print()
    
    if results:
        results.sort(key=lambda x: x[1])
        fastest = results[0]
        fastest_method = fastest[4]
        
        print("=" * 70)
        print("РЕЗУЛЬТАТЫ:")
        print("=" * 70)
        print(f"Самый быстрый метод: {fastest[0]}")
        print(f"Среднее время: {fastest[1]*1000:.4f} мс")
        print()
        print("Рейтинг методов (от быстрого к медленному):")
        for i, (name, avg_time, _, _, _) in enumerate(results, 1):
            speedup = fastest[1] / avg_time if avg_time > 0 else 0
            print(f"  {i}. {name}: {avg_time*1000:.4f} мс (x{speedup:.2f})")
        
        print()
        print("=" * 70)
        print("ДЕМОНСТРАЦИЯ САМОГО БЫСТРОГО МЕТОДА:")
        print("=" * 70)
        try:
            result = fastest_method(filepath)
            print(f"Метод '{fastest[0]}' успешно прочитал файл")
            print(f"Прочитано символов: {len(result)}")
            print(f"Первые 100 символов:")
            print(f"  {str(result)[:100]}...")
        except Exception as e:
            print(f"Ошибка при вызове метода: {e}")


if __name__ == "__main__":
    main()

