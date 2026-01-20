def modulo(a, b):
    if b == 0:
        raise ValueError("Деление на ноль невозможно")
    return a % b

def integer_division(a, b):
    if b == 0:
        raise ValueError("Деление на ноль невозможно")
    return a // b

def divmod_result(a, b):
    if b == 0:
        raise ValueError("Деление на ноль невозможно")
    return divmod(a, b)

