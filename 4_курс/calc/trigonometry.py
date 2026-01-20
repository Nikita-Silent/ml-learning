import math

def factorial(n):
    if n < 0:
        raise ValueError("Факториал определен только для неотрицательных чисел")
    if n == 0 or n == 1:
        return 1
    result = 1
    for i in range(2, n + 1):
        result *= i
    return result

def sin_taylor(x, n_terms=10):
    x = x % (2 * math.pi)
    result = 0
    for i in range(n_terms):
        term = ((-1) ** i) * (x ** (2 * i + 1)) / factorial(2 * i + 1)
        result += term
    return result

def cos_taylor(x, n_terms=10):
    x = x % (2 * math.pi)
    result = 0
    for i in range(n_terms):
        term = ((-1) ** i) * (x ** (2 * i)) / factorial(2 * i)
        result += term
    return result

def tan_taylor(x, n_terms=10):
    cos_val = cos_taylor(x, n_terms)
    if abs(cos_val) < 1e-10:
        raise ValueError("Тангенс не определен для данного угла")
    return sin_taylor(x, n_terms) / cos_val

