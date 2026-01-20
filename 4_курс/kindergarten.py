task_number = float(input("Номер выпоняемой задачи 1.1 - 1.5 or 2.1 - 2.5 or 3.1 or 4.1: "))
if task_number == 1.1:
    word = input("Введите слово: ")
    letter = input("Введите букву: ")
    print(word.find(letter)+1)
elif task_number == 1.2:
    try:
        number = int(input("Введите n: "))
        a, b = 0, 1
        for fib in range(number):
            a, b = b, a + b
        print(a)
    except ValueError as e:
        print("Ошибка ", e)
elif task_number == 1.3:
    try:
        number = int(input("Введите n: "))
        if number == 0:
            print(1)
        elif number < 0:
            print("Error")
        else:
            for counter in range(1, number + 1):
                factorial *= counter
            print(factorial)
    except ValueError as e:
        print("Ошибка ", e)
elif task_number == 1.4:
    try:
        number = int(input("Enter n:"))
        number_list = []
        while number//2 != 0:
            number_list.append(str(number % 2))
            number //=2
        print("".join(number_list)+"1")
    except ValueError as e:
        print("Error ", e)
elif task_number == 1.5:
    try:
        num1 = float(input("Введите первое число: "))
        op = input("Введите оператор (+, -, *, /): ")
        num2 = float(input("Введите второе число: "))
        if op == "+":
            print("Результат:", num1 + num2)
        elif op == "-":
            print("Результат:", num1 - num2)
        elif op == "*":
            print("Результат:", num1 * num2)
        elif op == "/":
            if num2 != 0:
                print("Результат:", num1 / num2)
            else:
                print("Ошибка: Деление на ноль!")
        else:
            print("Неверный оператор")
    except ValueError as e:
        print("Error", e)
elif task_number == 2.1:
    input_list = list(input("Введите список из цифр одной строкой: "))
    list_sum = 0
    list_pro = 1
    for number in input_list:
        list_sum += int(number)
        list_pro *= int(number)
    print("Сумма: {}\nПроизведение: {}".format(list_sum,list_pro))
elif task_number == 2.2:
    input_list = list(input("Введите список из цифр одной строкой: "))
    list_int = [] 
    for number in input_list:
        list_int.append(int(number))
    print("Макс: {}".format(max(list_int)))
elif task_number == 2.3:
    input_list = list(input("Введите список одной строкой: "))
    duplicate = []
    for list_item in input_list:
        if input_list.count(list_item) > 1 and list_item not in duplicate:
            duplicate.append(list_item) 
    print("Повторяются: {}".format(" ".join(duplicate)))
elif task_number == 2.4:
    input_list = list(input("Введите список из цифр одной строкой: "))
    list_int = []
    for number in input_list:
        list_int.append(int(number))
    if len(list_int) > 0:
        max_index = list_int.index(max(list_int))
        min_index = list_int.index(min(list_int))
        list_int[max_index], list_int[min_index] = list_int[min_index], list_int[max_index]
        print("Результат: {}".format(" ".join(map(str, list_int))))
    else:
        print("Список пуст")
elif task_number == 2.5:
    try:
        n = int(input("Введите количество игроков N: "))
        pp_list = []
        for i in range(n):
            pp = int(input("Введите ПП игрока {}: ".format(i + 1)))
            pp_list.append(pp)
        pp_list.sort(reverse=True)
        team = []
        for pp in pp_list:
            test_team = team + [pp]
            test_team_sorted = sorted(test_team)
            is_cohesive = True
            if len(test_team_sorted) >= 3:
                for i in range(len(test_team_sorted)):
                    current_pp = test_team_sorted[i]
                    other_pp = test_team_sorted[:i] + test_team_sorted[i+1:]
                    if len(other_pp) >= 2:
                        min_two_sum = other_pp[0] + other_pp[1]
                        if current_pp > min_two_sum:
                            is_cohesive = False
                            break
            if is_cohesive:
                team = test_team
        print("Максимальная сумма ПП: {}".format(sum(team)))
    except ValueError as e:
        print("Ошибка ", e)
elif task_number == 3.1:
    import math
    def calculate_expression(x, y, variant):
        if variant == 1:
            numerator = x**2 + 6**y
            denominator = 8 - math.e**2
            if denominator == 0:
                return None, None
            result = numerator / denominator
        else:
            if x <= 0:
                return None, None
            cos_60 = math.cos(math.radians(60))
            tg_45 = math.tan(math.radians(45))
            result = y * math.log(x) * (cos_60 / tg_45) + y
        return result, round(result)
    try:
        variant = int(input("Выберите вариант (1 или 2): "))
        x = float(input("Введите X: "))
        y = float(input("Введите Y: "))
        result, rounded_result = calculate_expression(x, y, variant)
        if result is None:
            print("Ошибка: невозможно вычислить выражение (деление на ноль или недопустимые значения)")
        else:
            print("Результат: {}".format(result))
            print("Результат, округленный до целых: {}".format(rounded_result))
    except ValueError as e:
        print("Ошибка ", e)
elif task_number == 4.1:
    from calc import Calculator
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