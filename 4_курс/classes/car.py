"""
Предметная область "Автомобиль"
Классы для описания автомобиля и его компонентов
"""


class Engine:
    """Класс двигателя автомобиля"""
    
    def __init__(self, power, volume, fuel_type="бензин"):
        """
        Инициализация двигателя
        :param power: мощность в л.с.
        :param volume: объем двигателя в литрах
        :param fuel_type: тип топлива
        """
        self.power = power
        self.volume = volume
        self.fuel_type = fuel_type
        self.is_running = False
    
    def start(self):
        """Запуск двигателя"""
        if not self.is_running:
            self.is_running = True
            return "Двигатель запущен"
        return "Двигатель уже работает"
    
    def stop(self):
        """Остановка двигателя"""
        if self.is_running:
            self.is_running = False
            return "Двигатель остановлен"
        return "Двигатель уже остановлен"
    
    def __str__(self):
        return "Двигатель: {} л.с., {}л, {}".format(self.power, self.volume, self.fuel_type)


class Wheel:
    """Класс колеса"""
    
    def __init__(self, diameter, pressure=2.2):
        """
        Инициализация колеса
        :param diameter: диаметр в дюймах
        :param pressure: давление в атмосферах
        """
        self.diameter = diameter
        self.pressure = pressure
        self.is_punctured = False
    
    def inflate(self, pressure):
        """Накачать колесо"""
        self.pressure = pressure
        return "Колесо накачано до {} атм".format(pressure)
    
    def puncture(self):
        """Проколоть колесо"""
        self.is_punctured = True
        self.pressure = 0
        return "Колесо проколото"
    
    def repair(self):
        """Отремонтировать колесо"""
        if self.is_punctured:
            self.is_punctured = False
            self.pressure = 2.2
            return "Колесо отремонтировано"
        return "Колесо в порядке"
    
    def __str__(self):
        status = "проколото" if self.is_punctured else "исправно"
        return "Колесо: {}\", давление {} атм, {}".format(self.diameter, self.pressure, status)


class Transmission:
    """Класс трансмиссии"""
    
    def __init__(self, transmission_type="механическая", gears=5):
        """
        Инициализация трансмиссии
        :param transmission_type: тип (механическая/автоматическая)
        :param gears: количество передач
        """
        self.transmission_type = transmission_type
        self.gears = gears
        self.current_gear = 0  # 0 - нейтраль
    
    def shift_gear(self, gear):
        """Переключить передачу"""
        if 0 <= gear <= self.gears:
            self.current_gear = gear
            if gear == 0:
                return "Переключено на нейтраль"
            return "Переключено на {} передачу".format(gear)
        return "Неверная передача"
    
    def __str__(self):
        gear_status = "нейтраль" if self.current_gear == 0 else "{} передача".format(self.current_gear)
        return "Трансмиссия: {}, {}".format(self.transmission_type, gear_status)


class Car:
    """Класс автомобиля"""
    
    def __init__(self, brand, model, year, engine, transmission):
        """
        Инициализация автомобиля
        :param brand: марка
        :param model: модель
        :param year: год выпуска
        :param engine: объект Engine
        :param transmission: объект Transmission
        """
        self.brand = brand
        self.model = model
        self.year = year
        self.engine = engine
        self.transmission = transmission
        self.wheels = [Wheel(16) for _ in range(4)]  # 4 колеса по умолчанию
        self.speed = 0
        self.fuel_level = 100  # процент топлива
    
    def start(self):
        """Запустить автомобиль"""
        if self.fuel_level <= 0:
            return "Нет топлива, невозможно завести"
        result = self.engine.start()
        if self.engine.is_running:
            return "{}. Автомобиль готов к движению".format(result)
        return result
    
    def stop(self):
        """Остановить автомобиль"""
        self.speed = 0
        self.transmission.shift_gear(0)
        return self.engine.stop()
    
    def accelerate(self, target_speed):
        """Ускориться до заданной скорости"""
        if not self.engine.is_running:
            return "Сначала заведите двигатель"
        if self.fuel_level <= 0:
            return "Нет топлива"
        
        if target_speed > self.speed:
            # Автоматическое переключение передач
            if target_speed > 80 and self.transmission.current_gear < 5:
                self.transmission.shift_gear(5)
            elif target_speed > 60 and self.transmission.current_gear < 4:
                self.transmission.shift_gear(4)
            elif target_speed > 40 and self.transmission.current_gear < 3:
                self.transmission.shift_gear(3)
            elif target_speed > 20 and self.transmission.current_gear < 2:
                self.transmission.shift_gear(2)
            elif self.transmission.current_gear < 1:
                self.transmission.shift_gear(1)
        
        self.speed = target_speed
        self.fuel_level -= 0.1  # расход топлива
        return "Скорость: {} км/ч".format(self.speed)
    
    def brake(self):
        """Торможение"""
        if self.speed > 0:
            self.speed = max(0, self.speed - 20)
            if self.speed == 0:
                self.transmission.shift_gear(0)
            return "Торможение. Текущая скорость: {} км/ч".format(self.speed)
        return "Автомобиль уже стоит"
    
    def refuel(self, amount):
        """Заправить автомобиль"""
        self.fuel_level = min(100, self.fuel_level + amount)
        return "Заправлено. Уровень топлива: {}%".format(self.fuel_level)
    
    def check_wheels(self):
        """Проверить состояние колес"""
        punctured = [i for i, wheel in enumerate(self.wheels) if wheel.is_punctured]
        if punctured:
            return "Проколоты колеса: {}".format([i+1 for i in punctured])
        return "Все колеса в порядке"
    
    def repair_wheel(self, wheel_number):
        """Отремонтировать колесо (1-4)"""
        if 1 <= wheel_number <= 4:
            return self.wheels[wheel_number - 1].repair()
        return "Неверный номер колеса"
    
    def __str__(self):
        status = "заведен" if self.engine.is_running else "заглушен"
        return ("Автомобиль: {} {} ({})\n"
                "Состояние: {}, скорость: {} км/ч, топливо: {}%\n"
                "{}\n{}").format(self.brand, self.model, self.year, status, self.speed, self.fuel_level, self.engine, self.transmission)


# Пример использования
if __name__ == "__main__":
    # Создание компонентов
    engine = Engine(power=150, volume=2.0, fuel_type="бензин")
    transmission = Transmission(transmission_type="механическая", gears=5)
    
    # Создание автомобиля
    car = Car("Toyota", "Camry", 2020, engine, transmission)
    
    print(car)
    print("\n" + "="*50)
    print(car.start())
    print(car.accelerate(60))
    print(car.brake())
    print(car.check_wheels())
    print(car.stop())

