import matplotlib.pyplot as plt
import numpy as np
from math import factorial, sqrt
from scipy.special import factorial as scipy_factorial

# Параметры
n = 5

# Создаем массив значений x
x = np.linspace(0.1, 5, 1000)

# Функция 1: y = (x * x^n) / n!
def function1(x, n):
    return (x * (x ** n)) / factorial(n)

# Функция 2: y = sin(x) * x * (x! / sqrt(n))
def function2(x, n):
    return np.sin(x) * x * (scipy_factorial(x) / sqrt(n))

# Вычисляем значения
y1 = function1(x, n)
y2 = function2(x, n)

# Создаем графики
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 12))

# График 1
ax1.plot(x, y1, 'b-', linewidth=2, label=f'y = (x * x^{n}) / {n}!')
ax1.set_xlabel('x')
ax1.set_ylabel('y')
ax1.set_title(f'График 1: y = (x * x^{n}) / {n}!')
ax1.grid(True, alpha=0.3)
ax1.legend()

# График 2
ax2.plot(x, y2, 'r-', linewidth=2, label=f'y = sin(x) * x * (x! / √{n})')
ax2.set_xlabel('x')
ax2.set_ylabel('y')
ax2.set_title(f'График 2: y = sin(x) * x * (x! / √{n})')
ax2.grid(True, alpha=0.3)
ax2.legend()

fig.suptitle('Графики функций', fontsize=16, fontweight='bold')
plt.tight_layout()

# Сохранение и отображение
plt.savefig('grafiki_1-2.png', dpi=300, bbox_inches='tight')
plt.show()
