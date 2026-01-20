"""
Модуль classes - реализация предметных областей и геометрических фигур
"""

from .car import Car, Engine, Wheel, Transmission
from .computer import Computer, Processor, RAM, Storage, GraphicsCard, Motherboard
from .geometry import Circle, Square, Rectangle, Shape, Point

__all__ = [
    # Автомобиль
    "Car", "Engine", "Wheel", "Transmission",
    # Компьютер
    "Computer", "Processor", "RAM", "Storage", "GraphicsCard", "Motherboard",
    # Геометрия
    "Circle", "Square", "Rectangle", "Shape", "Point"
]

