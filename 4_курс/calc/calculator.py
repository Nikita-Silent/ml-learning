from . import arithmetic
from . import modulo
from . import trigonometry

class Calculator:
    
    def __init__(self):
        pass
    
    def calculate(self, operation, *args):
        operation = operation.lower()
        
        if operation in ["+", "add", "сложение"]:
            if len(args) != 2:
                raise ValueError("Сложение требует 2 аргумента")
            return arithmetic.add(args[0], args[1])
        
        elif operation in ["-", "subtract", "вычитание"]:
            if len(args) != 2:
                raise ValueError("Вычитание требует 2 аргумента")
            return arithmetic.subtract(args[0], args[1])
        
        elif operation in ["*", "multiply", "умножение"]:
            if len(args) != 2:
                raise ValueError("Умножение требует 2 аргумента")
            return arithmetic.multiply(args[0], args[1])
        
        elif operation in ["/", "divide", "деление"]:
            if len(args) != 2:
                raise ValueError("Деление требует 2 аргумента")
            return arithmetic.divide(args[0], args[1])
        
        elif operation in ["%", "mod", "modulo", "остаток"]:
            if len(args) != 2:
                raise ValueError("Деление с остатком требует 2 аргумента")
            return modulo.modulo(args[0], args[1])
        
        elif operation in ["//", "div", "целочисленное"]:
            if len(args) != 2:
                raise ValueError("Целочисленное деление требует 2 аргумента")
            return modulo.integer_division(args[0], args[1])
        
        elif operation in ["sin", "синус"]:
            if len(args) != 1:
                raise ValueError("Синус требует 1 аргумент (угол в радианах)")
            return trigonometry.sin_taylor(args[0])
        
        elif operation in ["cos", "косинус"]:
            if len(args) != 1:
                raise ValueError("Косинус требует 1 аргумент (угол в радианах)")
            return trigonometry.cos_taylor(args[0])
        
        elif operation in ["tan", "tg", "тангенс"]:
            if len(args) != 1:
                raise ValueError("Тангенс требует 1 аргумент (угол в радианах)")
            return trigonometry.tan_taylor(args[0])
        
        else:
            raise ValueError("Неизвестная операция: {}".format(operation))

def main():
    calc = Calculator()
    
    print("Калькулятор")
    print("Доступные операции:")
    print("  +, add, сложение - сложение")
    print("  -, subtract, вычитание - вычитание")
    print("  *, multiply, умножение - умножение")
    print("  /, divide, деление - деление")
    print("  %, mod, modulo, остаток - деление с остатком")
    print("  //, div, целочисленное - целочисленное деление")
    print("  sin, синус - синус (аргумент в радианах)")
    print("  cos, косинус - косинус (аргумент в радианах)")
    print("  tan, tg, тангенс - тангенс (аргумент в радианах)")
    print("  exit - выход")
    print()
    
    while True:
        try:
            operation = input("Введите операцию: ").strip()
            if operation.lower() in ["exit", "выход", "quit"]:
                print("До свидания!")
                break
            
            if operation.lower() in ["sin", "cos", "tan", "tg", "синус", "косинус", "тангенс"]:
                arg = float(input("Введите аргумент (в радианах): "))
                result = calc.calculate(operation, arg)
                print("Результат: {}".format(result))
            else:
                a = float(input("Введите первое число: "))
                b = float(input("Введите второе число: "))
                result = calc.calculate(operation, a, b)
                print("Результат: {}".format(result))
            print()
        
        except ValueError as e:
            print("Ошибка: {}".format(e))
            print()
        except KeyboardInterrupt:
            print("\nДо свидания!")
            break
        except Exception as e:
            print("Неожиданная ошибка: {}".format(e))
            print()

if __name__ == "__main__":
    main()

