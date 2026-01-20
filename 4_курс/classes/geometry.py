"""
Система классов для описания плоских геометрических фигур
Круг, квадрат, прямоугольник с методами перемещения, изменения размеров и поворота
"""

import math


class Point:
    """Класс точки на плоскости"""
    
    def __init__(self, x=0, y=0):
        """
        Инициализация точки
        :param x: координата X
        :param y: координата Y
        """
        self.x = x
        self.y = y
    
    def __str__(self):
        return f"({self.x}, {self.y})"
    
    def distance_to(self, other):
        """Расстояние до другой точки"""
        return math.sqrt((self.x - other.x)**2 + (self.y - other.y)**2)


class Shape:
    """Базовый класс для геометрических фигур"""
    
    def __init__(self, center_x=0, center_y=0):
        """
        Инициализация фигуры
        :param center_x: координата X центра
        :param center_y: координата Y центра
        """
        self.center = Point(center_x, center_y)
        self.angle = 0  # угол поворота в градусах
    
    def move(self, dx, dy):
        """
        Переместить фигуру на плоскости
        :param dx: смещение по оси X
        :param dy: смещение по оси Y
        """
        self.center.x += dx
        self.center.y += dy
        return f"Фигура перемещена. Новый центр: {self.center}"
    
    def move_to(self, x, y):
        """
        Переместить фигуру в заданную точку
        :param x: новая координата X центра
        :param y: новая координата Y центра
        """
        self.center.x = x
        self.center.y = y
        return f"Фигура перемещена. Новый центр: {self.center}"
    
    def rotate(self, angle):
        """
        Повернуть фигуру на заданный угол
        :param angle: угол поворота в градусах
        """
        self.angle = (self.angle + angle) % 360
        return f"Фигура повернута на {angle}°. Текущий угол: {self.angle}°"
    
    def get_area(self):
        """Получить площадь фигуры (переопределяется в подклассах)"""
        raise NotImplementedError
    
    def get_perimeter(self):
        """Получить периметр фигуры (переопределяется в подклассах)"""
        raise NotImplementedError
    
    def __str__(self):
        return f"Фигура: центр {self.center}, угол поворота: {self.angle}°"


class Circle(Shape):
    """Класс круга"""
    
    def __init__(self, radius, center_x=0, center_y=0):
        """
        Создание круга
        :param radius: радиус
        :param center_x: координата X центра
        :param center_y: координата Y центра
        """
        super().__init__(center_x, center_y)
        if radius <= 0:
            raise ValueError("Радиус должен быть положительным числом")
        self.radius = radius
    
    def resize(self, new_radius):
        """
        Изменить размер круга (изменить радиус)
        :param new_radius: новый радиус
        """
        if new_radius <= 0:
            raise ValueError("Радиус должен быть положительным числом")
        old_radius = self.radius
        self.radius = new_radius
        return f"Радиус изменен с {old_radius} на {new_radius}"
    
    def scale(self, factor):
        """
        Масштабировать круг
        :param factor: коэффициент масштабирования
        """
        if factor <= 0:
            raise ValueError("Коэффициент масштабирования должен быть положительным")
        self.radius *= factor
        return f"Круг масштабирован в {factor} раз. Новый радиус: {self.radius}"
    
    def get_area(self):
        """Получить площадь круга"""
        return math.pi * self.radius ** 2
    
    def get_perimeter(self):
        """Получить периметр круга (длину окружности)"""
        return 2 * math.pi * self.radius
    
    def get_diameter(self):
        """Получить диаметр"""
        return 2 * self.radius
    
    def contains_point(self, x, y):
        """Проверить, содержит ли круг точку"""
        distance = math.sqrt((x - self.center.x)**2 + (y - self.center.y)**2)
        return distance <= self.radius
    
    def __str__(self):
        return (f"Круг: центр {self.center}, радиус: {self.radius}, "
                f"площадь: {self.get_area():.2f}, периметр: {self.get_perimeter():.2f}")


class Rectangle(Shape):
    """Класс прямоугольника"""
    
    def __init__(self, width, height, center_x=0, center_y=0):
        """
        Создание прямоугольника
        :param width: ширина
        :param height: высота
        :param center_x: координата X центра
        :param center_y: координата Y центра
        """
        super().__init__(center_x, center_y)
        if width <= 0 or height <= 0:
            raise ValueError("Ширина и высота должны быть положительными числами")
        self.width = width
        self.height = height
    
    def resize(self, new_width=None, new_height=None):
        """
        Изменить размер прямоугольника
        :param new_width: новая ширина (если None, не изменяется)
        :param new_height: новая высота (если None, не изменяется)
        """
        if new_width is not None:
            if new_width <= 0:
                raise ValueError("Ширина должна быть положительным числом")
            self.width = new_width
        if new_height is not None:
            if new_height <= 0:
                raise ValueError("Высота должна быть положительным числом")
            self.height = new_height
        
        changes = []
        if new_width is not None:
            changes.append(f"ширина: {self.width}")
        if new_height is not None:
            changes.append(f"высота: {self.height}")
        return f"Размеры изменены: {', '.join(changes)}"
    
    def scale(self, factor):
        """
        Масштабировать прямоугольник
        :param factor: коэффициент масштабирования
        """
        if factor <= 0:
            raise ValueError("Коэффициент масштабирования должен быть положительным")
        self.width *= factor
        self.height *= factor
        return f"Прямоугольник масштабирован в {factor} раз. Новые размеры: {self.width} x {self.height}"
    
    def get_area(self):
        """Получить площадь прямоугольника"""
        return self.width * self.height
    
    def get_perimeter(self):
        """Получить периметр прямоугольника"""
        return 2 * (self.width + self.height)
    
    def get_vertices(self):
        """
        Получить координаты вершин прямоугольника с учетом поворота
        :return: список точек вершин
        """
        # Вершины относительно центра (без поворота)
        half_width = self.width / 2
        half_height = self.height / 2
        
        vertices = [
            Point(-half_width, -half_height),  # левый нижний
            Point(half_width, -half_height),   # правый нижний
            Point(half_width, half_height),     # правый верхний
            Point(-half_width, half_height)     # левый верхний
        ]
        
        # Применяем поворот
        if self.angle != 0:
            angle_rad = math.radians(self.angle)
            cos_a = math.cos(angle_rad)
            sin_a = math.sin(angle_rad)
            
            rotated_vertices = []
            for vertex in vertices:
                # Поворот относительно центра
                x_rot = vertex.x * cos_a - vertex.y * sin_a
                y_rot = vertex.x * sin_a + vertex.y * cos_a
                rotated_vertices.append(Point(x_rot, y_rot))
            vertices = rotated_vertices
        
        # Смещаем относительно центра фигуры
        for vertex in vertices:
            vertex.x += self.center.x
            vertex.y += self.center.y
        
        return vertices
    
    def contains_point(self, x, y):
        """Проверить, содержит ли прямоугольник точку (с учетом поворота)"""
        # Переводим точку в систему координат относительно центра
        dx = x - self.center.x
        dy = y - self.center.y
        
        # Применяем обратный поворот
        if self.angle != 0:
            angle_rad = math.radians(-self.angle)
            cos_a = math.cos(angle_rad)
            sin_a = math.sin(angle_rad)
            dx_rot = dx * cos_a - dy * sin_a
            dy_rot = dx * sin_a + dy * cos_a
            dx, dy = dx_rot, dy_rot
        
        # Проверяем, находится ли точка внутри прямоугольника
        half_width = self.width / 2
        half_height = self.height / 2
        return -half_width <= dx <= half_width and -half_height <= dy <= half_height
    
    def __str__(self):
        return (f"Прямоугольник: центр {self.center}, размеры: {self.width} x {self.height}, "
                f"угол поворота: {self.angle}°, площадь: {self.get_area():.2f}, "
                f"периметр: {self.get_perimeter():.2f}")


class Square(Rectangle):
    """Класс квадрата (наследуется от прямоугольника)"""
    
    def __init__(self, side, center_x=0, center_y=0):
        """
        Создание квадрата
        :param side: длина стороны
        :param center_x: координата X центра
        :param center_y: координата Y центра
        """
        super().__init__(side, side, center_x, center_y)
        self.side = side  # для удобства
    
    def resize(self, new_side):
        """
        Изменить размер квадрата (изменить длину стороны)
        :param new_side: новая длина стороны
        """
        if new_side <= 0:
            raise ValueError("Сторона должна быть положительным числом")
        old_side = self.side
        self.side = new_side
        self.width = new_side
        self.height = new_side
        return f"Сторона изменена с {old_side} на {new_side}"
    
    def scale(self, factor):
        """
        Масштабировать квадрат
        :param factor: коэффициент масштабирования
        """
        if factor <= 0:
            raise ValueError("Коэффициент масштабирования должен быть положительным")
        self.side *= factor
        self.width = self.side
        self.height = self.side
        return f"Квадрат масштабирован в {factor} раз. Новая сторона: {self.side}"
    
    def get_diagonal(self):
        """Получить длину диагонали"""
        return self.side * math.sqrt(2)
    
    def __str__(self):
        return (f"Квадрат: центр {self.center}, сторона: {self.side}, "
                f"угол поворота: {self.angle}°, площадь: {self.get_area():.2f}, "
                f"периметр: {self.get_perimeter():.2f}, диагональ: {self.get_diagonal():.2f}")


# Пример использования
if __name__ == "__main__":
    print("=" * 60)
    print("Пример работы с геометрическими фигурами")
    print("=" * 60)
    
    # Создание круга
    print("\n1. КРУГ:")
    circle = Circle(radius=5, center_x=0, center_y=0)
    print(circle)
    print(circle.move(10, 5))
    print(circle.resize(7))
    print(circle.scale(1.5))
    print(f"Содержит точку (12, 7): {circle.contains_point(12, 7)}")
    print(circle)
    
    # Создание прямоугольника
    print("\n2. ПРЯМОУГОЛЬНИК:")
    rectangle = Rectangle(width=6, height=4, center_x=0, center_y=0)
    print(rectangle)
    print(rectangle.move(5, 3))
    print(rectangle.rotate(45))
    print(rectangle.resize(new_width=8, new_height=5))
    print(rectangle.scale(1.2))
    vertices = rectangle.get_vertices()
    print(f"Вершины: {[str(v) for v in vertices]}")
    print(f"Содержит точку (6, 4): {rectangle.contains_point(6, 4)}")
    print(rectangle)
    
    # Создание квадрата
    print("\n3. КВАДРАТ:")
    square = Square(side=5, center_x=0, center_y=0)
    print(square)
    print(square.move_to(10, 10))
    print(square.rotate(30))
    print(square.resize(7))
    print(square.scale(0.8))
    vertices = square.get_vertices()
    print(f"Вершины: {[str(v) for v in vertices]}")
    print(f"Диагональ: {square.get_diagonal():.2f}")
    print(square)

