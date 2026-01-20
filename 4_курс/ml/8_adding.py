"""
Расширение датасета: добавление нового признака Weight.

Скрипт добавляет столбец Weight (вес пассажира), генерируемый
на основе пола и возраста с использованием случайных значений.

Обоснование выбора признака:
- Вес коррелирует с полом и возрастом
- Может влиять на выживаемость
- Добавляет дополнительную информацию для ML модели

Входные данные: datasets/titanic.csv
Выходные данные: datasets/titanic_extended.csv
"""

import csv
import random
from pathlib import Path
from typing import List, Dict, Optional


# =============================================================================
# КОНСТАНТЫ
# =============================================================================

RANDOM_SEED = 42  # Для воспроизводимости результатов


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
        data = [{header[idx]: row[idx] if idx < len(row) else '' 
                 for idx in range(len(header))} for row in reader]
    return header, data


def write_csv_file(filepath: str, header: List[str], data: List[Dict]) -> None:
    """Запись данных в CSV файл."""
    with open(filepath, 'w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for row in data:
            writer.writerow([row.get(col, '') for col in header])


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


def generate_weight(row: Dict[str, str], random_state: Optional[int] = None) -> float:
    """
    Генерация веса пассажира на основе пола и возраста.
    
    Алгоритм:
    1. Определяем базовый вес по полу
    2. Корректируем с учётом возраста
    3. Добавляем случайную вариацию
    4. Ограничиваем диапазоном [20, 120] кг
    
    Args:
        row: Словарь с данными строки
        random_state: Seed для генератора (для воспроизводимости)
        
    Returns:
        Вес в килограммах (округлённый до 1 знака)
    """
    if random_state is not None:
        random.seed(random_state)
    
    # Извлекаем данные
    sex = row.get('Sex', '').lower()
    age_str = row.get('Age', '')
    age = float(age_str) if age_str and is_numeric(age_str) else None
    
    # Базовый вес по полу
    if sex == 'male':
        base_weight = random.uniform(70, 90)
    elif sex == 'female':
        base_weight = random.uniform(55, 75)
    else:
        base_weight = random.uniform(60, 80)
    
    # Корректировка по возрасту
    if age is not None:
        if age < 12:
            # Дети: рост веса от 20 до 50 кг
            weight = 20 + (age / 12) * 30 + random.uniform(-5, 5)
        elif age < 18:
            # Подростки: 70% от взрослого веса
            weight = base_weight * 0.7 + random.uniform(-10, 10)
        elif age < 65:
            # Взрослые: базовый вес ± вариация
            weight = base_weight + random.uniform(-8, 8)
        else:
            # Пожилые: 95% от взрослого веса
            weight = base_weight * 0.95 + random.uniform(-8, 8)
    else:
        # Возраст неизвестен: используем базовый вес
        weight = base_weight + random.uniform(-10, 10)
    
    # Ограничение диапазона
    weight = max(20, min(120, weight))
    
    return round(weight, 1)


# =============================================================================
# ОСНОВНОЙ КОД
# =============================================================================

# Пути к файлам
INPUT_FILE = Path(__file__).parent / 'datasets' / 'titanic.csv'
OUTPUT_FILE = Path(__file__).parent / 'datasets' / 'titanic_extended.csv'

# Название нового столбца
NEW_COLUMN = 'Weight'

print("=" * 80)
print("РАСШИРЕНИЕ НАБОРА ДАННЫХ TITANIC")
print("=" * 80)

# Шаг 1: Чтение данных
print(f"\n1. ЧТЕНИЕ CSV ФАЙЛА: {INPUT_FILE}")
print("-" * 80)
header, data = read_csv_file(INPUT_FILE)
print(f"Загружено записей: {len(data)}")
print(f"Количество столбцов: {len(header)}")
print(f"Столбцы: {', '.join(header)}")

# Шаг 2: Генерация нового столбца
print(f"\n2. ДОБАВЛЕНИЕ НОВОГО СТОЛБЦА: {NEW_COLUMN}")
print("-" * 80)
print(f"Описание: Вес пассажира в килограммах")
print(f"Генерация: Случайные значения на основе пола и возраста")

# Генерация веса для каждой строки с уникальным seed
for idx, row in enumerate(data):
    weight = generate_weight(row, random_state=RANDOM_SEED + idx)
    row[NEW_COLUMN] = str(weight)

header.append(NEW_COLUMN)
print(f"Сгенерировано значений веса: {len(data)}")

# Вывод статистики
weights = [float(row.get(NEW_COLUMN, 0)) for row in data 
           if is_numeric(row.get(NEW_COLUMN, ''))]
if weights:
    print(f"\nСтатистика по столбцу {NEW_COLUMN}:")
    print(f"  Минимальный вес: {min(weights):.1f} кг")
    print(f"  Максимальный вес: {max(weights):.1f} кг")
    print(f"  Средний вес: {sum(weights) / len(weights):.1f} кг")

# Шаг 3: Примеры данных
print(f"\n3. ПРИМЕРЫ ДАННЫХ С НОВЫМ СТОЛБЦОМ")
print("-" * 80)
print(f"{'PassengerId':<12} {'Sex':<10} {'Age':<8} {'Weight':<10}")
print("-" * 50)
for i in range(min(10, len(data))):
    row = data[i]
    print(f"{row.get('PassengerId', ''):<12} "
          f"{row.get('Sex', ''):<10} "
          f"{row.get('Age', ''):<8} "
          f"{row.get(NEW_COLUMN, ''):<10}")

# Шаг 4: Сохранение
print(f"\n4. СОХРАНЕНИЕ РАСШИРЕННОГО НАБОРА ДАННЫХ")
print("-" * 80)
write_csv_file(OUTPUT_FILE, header, data)
print(f"Расширенные данные сохранены в: {OUTPUT_FILE}")
print(f"Новый столбец: {NEW_COLUMN}")
print(f"Количество записей: {len(data)}")
print(f"Количество столбцов: {len(header)}")

# Шаг 5: Обоснование выбора
print(f"\n5. ОБОСНОВАНИЕ ВЫБОРА СТОЛБЦА")
print("-" * 80)
print(f"Столбец '{NEW_COLUMN}' (вес пассажира) может улучшить ML модель:")
print(f"  1. Вес коррелирует с полом и возрастом — усиливает существующие признаки")
print(f"  2. Вес может влиять на физическую выносливость в экстремальных условиях")
print(f"  3. Добавляет вариативность, которой нет в исходных данных")
print(f"  4. Позволяет моделировать нелинейные зависимости")

print("\n" + "=" * 80)
print("РАСШИРЕНИЕ НАБОРА ДАННЫХ ЗАВЕРШЕНО УСПЕШНО!")
print("=" * 80)

