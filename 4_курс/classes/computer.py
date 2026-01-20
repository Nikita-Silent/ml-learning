"""
Предметная область "Персональный компьютер"
Классы для описания ПК и его компонентов
"""


class Processor:
    """Класс процессора"""
    
    def __init__(self, model, cores, frequency, architecture="x86_64"):
        """
        Инициализация процессора
        :param model: модель процессора
        :param cores: количество ядер
        :param frequency: частота в ГГц
        :param architecture: архитектура
        """
        self.model = model
        self.cores = cores
        self.frequency = frequency
        self.architecture = architecture
        self.temperature = 35  # температура в градусах
        self.load = 0  # загрузка в процентах
    
    def calculate(self, load_percent):
        """Выполнить вычисления"""
        self.load = min(100, max(0, load_percent))
        # Температура зависит от нагрузки
        self.temperature = 35 + (self.load * 0.5)
        return "Процессор загружен на {}%, температура: {:.1f}°C".format(self.load, self.temperature)
    
    def idle(self):
        """Простой режим"""
        self.load = 0
        self.temperature = 35
        return "Процессор в режиме простоя"
    
    def __str__(self):
        return "Процессор: {}, {} ядер, {} ГГц, {}".format(self.model, self.cores, self.frequency, self.architecture)


class RAM:
    """Класс оперативной памяти"""
    
    def __init__(self, capacity, memory_type="DDR4", frequency=3200):
        """
        Инициализация RAM
        :param capacity: объем в ГБ
        :param memory_type: тип памяти
        :param frequency: частота в МГц
        """
        self.capacity = capacity
        self.memory_type = memory_type
        self.frequency = frequency
        self.used = 0  # использовано в ГБ
    
    def allocate(self, amount):
        """Выделить память"""
        if self.used + amount <= self.capacity:
            self.used += amount
            return "Выделено {} ГБ. Использовано: {}/{} ГБ".format(amount, self.used, self.capacity)
        return "Недостаточно памяти. Доступно: {} ГБ".format(self.capacity - self.used)
    
    def free(self, amount):
        """Освободить память"""
        self.used = max(0, self.used - amount)
        return "Освобождено {} ГБ. Использовано: {}/{} ГБ".format(amount, self.used, self.capacity)
    
    def get_usage_percent(self):
        """Получить процент использования"""
        return (self.used / self.capacity) * 100 if self.capacity > 0 else 0
    
    def __str__(self):
        return "RAM: {} ГБ {} ({} МГц), используется: {} ГБ ({:.1f}%)".format(self.capacity, self.memory_type, self.frequency, self.used, self.get_usage_percent())


class Storage:
    """Класс накопителя данных"""
    
    def __init__(self, capacity, storage_type="SSD", interface="SATA"):
        """
        Инициализация накопителя
        :param capacity: объем в ГБ
        :param storage_type: тип (SSD/HDD)
        :param interface: интерфейс (SATA/NVMe)
        """
        self.capacity = capacity
        self.storage_type = storage_type
        self.interface = interface
        self.used = 0  # использовано в ГБ
    
    def write(self, size):
        """Записать данные"""
        if self.used + size <= self.capacity:
            self.used += size
            return "Записано {} ГБ. Использовано: {}/{} ГБ".format(size, self.used, self.capacity)
        return "Недостаточно места. Доступно: {} ГБ".format(self.capacity - self.used)
    
    def delete(self, size):
        """Удалить данные"""
        self.used = max(0, self.used - size)
        return "Удалено {} ГБ. Использовано: {}/{} ГБ".format(size, self.used, self.capacity)
    
    def get_free_space(self):
        """Получить свободное место"""
        return self.capacity - self.used
    
    def __str__(self):
        return "Накопитель: {} ГБ {} ({}), свободно: {} ГБ".format(self.capacity, self.storage_type, self.interface, self.get_free_space())


class GraphicsCard:
    """Класс видеокарты"""
    
    def __init__(self, model, vram, frequency):
        """
        Инициализация видеокарты
        :param model: модель
        :param vram: объем видеопамяти в ГБ
        :param frequency: частота в МГц
        """
        self.model = model
        self.vram = vram
        self.frequency = frequency
        self.temperature = 40
        self.load = 0
        self.vram_used = 0
    
    def render(self, load_percent, vram_usage):
        """Рендеринг графики"""
        self.load = min(100, max(0, load_percent))
        self.vram_used = min(self.vram, max(0, vram_usage))
        self.temperature = 40 + (self.load * 0.6)
        return "Видеокарта загружена на {}%, VRAM: {}/{} ГБ, температура: {:.1f}°C".format(self.load, self.vram_used, self.vram, self.temperature)
    
    def idle(self):
        """Простой режим"""
        self.load = 0
        self.vram_used = 0
        self.temperature = 40
        return "Видеокарта в режиме простоя"
    
    def __str__(self):
        return "Видеокарта: {}, {} ГБ VRAM, {} МГц".format(self.model, self.vram, self.frequency)


class Motherboard:
    """Класс материнской платы"""
    
    def __init__(self, model, chipset, socket):
        """
        Инициализация материнской платы
        :param model: модель
        :param chipset: чипсет
        :param socket: сокет процессора
        """
        self.model = model
        self.chipset = chipset
        self.socket = socket
        self.processor = None
        self.ram_slots = []
        self.storage_devices = []
        self.graphics_card = None
    
    def install_processor(self, processor):
        """Установить процессор"""
        if processor.architecture in ["x86_64", "ARM"]:
            self.processor = processor
            return "Процессор {} установлен".format(processor.model)
        return "Несовместимая архитектура процессора"
    
    def install_ram(self, ram_module):
        """Установить модуль RAM"""
        if len(self.ram_slots) < 4:  # максимум 4 слота
            self.ram_slots.append(ram_module)
            return "Модуль RAM {} ГБ установлен".format(ram_module.capacity)
        return "Все слоты RAM заняты"
    
    def install_storage(self, storage):
        """Установить накопитель"""
        self.storage_devices.append(storage)
        return "Накопитель {} ГБ установлен".format(storage.capacity)
    
    def install_graphics_card(self, graphics_card):
        """Установить видеокарту"""
        self.graphics_card = graphics_card
        return "Видеокарта {} установлена".format(graphics_card.model)
    
    def __str__(self):
        components = []
        if self.processor:
            components.append("Процессор: {}".format(self.processor.model))
        if self.ram_slots:
            total_ram = sum(ram.capacity for ram in self.ram_slots)
            components.append("RAM: {} ГБ ({} модуля)".format(total_ram, len(self.ram_slots)))
        if self.storage_devices:
            total_storage = sum(storage.capacity for storage in self.storage_devices)
            components.append("Накопители: {} ГБ ({} устройств)".format(total_storage, len(self.storage_devices)))
        if self.graphics_card:
            components.append("Видеокарта: {}".format(self.graphics_card.model))
        
        return "Материнская плата: {} ({}, {})\n".format(self.model, self.chipset, self.socket) + "\n".join(components)


class Computer:
    """Класс персонального компьютера"""
    
    def __init__(self, motherboard):
        """
        Инициализация ПК
        :param motherboard: объект Motherboard
        """
        self.motherboard = motherboard
        self.is_powered_on = False
        self.os = None
    
    def power_on(self):
        """Включить компьютер"""
        if not self.motherboard.processor:
            return "Ошибка: процессор не установлен"
        if not self.motherboard.ram_slots:
            return "Ошибка: RAM не установлена"
        if not self.motherboard.storage_devices:
            return "Ошибка: накопители не установлены"
        
        self.is_powered_on = True
        return "Компьютер включен"
    
    def power_off(self):
        """Выключить компьютер"""
        if self.is_powered_on:
            if self.motherboard.processor:
                self.motherboard.processor.idle()
            if self.motherboard.graphics_card:
                self.motherboard.graphics_card.idle()
            self.is_powered_on = False
            return "Компьютер выключен"
        return "Компьютер уже выключен"
    
    def install_os(self, os_name):
        """Установить операционную систему"""
        if not self.is_powered_on:
            return "Сначала включите компьютер"
        self.os = os_name
        return "Установлена ОС: {}".format(os_name)
    
    def run_program(self, program_name, cpu_load, ram_usage, vram_usage=0):
        """Запустить программу"""
        if not self.is_powered_on:
            return "Компьютер выключен"
        if not self.os:
            return "ОС не установлена"
        
        # Использование ресурсов
        if self.motherboard.processor:
            self.motherboard.processor.calculate(cpu_load)
        
        if self.motherboard.ram_slots:
            total_ram = sum(ram.capacity for ram in self.motherboard.ram_slots)
            ram_needed = (ram_usage / 100) * total_ram
            for ram in self.motherboard.ram_slots:
                ram.allocate(ram_needed / len(self.motherboard.ram_slots))
        
        if self.motherboard.graphics_card and vram_usage > 0:
            self.motherboard.graphics_card.render(cpu_load * 1.2, vram_usage)
        
        return "Программа '{}' запущена".format(program_name)
    
    def get_system_info(self):
        """Получить информацию о системе"""
        info = []
        info.append("Состояние: {}".format('Включен' if self.is_powered_on else 'Выключен'))
        if self.os:
            info.append("ОС: {}".format(self.os))
        info.append(str(self.motherboard))
        return "\n".join(info)
    
    def __str__(self):
        return self.get_system_info()


# Пример использования
if __name__ == "__main__":
    # Создание компонентов
    processor = Processor("Intel Core i7-12700K", 12, 3.6)
    ram1 = RAM(16, "DDR4", 3200)
    ram2 = RAM(16, "DDR4", 3200)
    storage = Storage(1000, "SSD", "NVMe")
    graphics_card = GraphicsCard("NVIDIA RTX 3070", 8, 1500)
    
    # Создание материнской платы
    motherboard = Motherboard("ASUS ROG Strix Z690", "Z690", "LGA1700")
    motherboard.install_processor(processor)
    motherboard.install_ram(ram1)
    motherboard.install_ram(ram2)
    motherboard.install_storage(storage)
    motherboard.install_graphics_card(graphics_card)
    
    # Создание компьютера
    pc = Computer(motherboard)
    
    print(pc.get_system_info())
    print("\n" + "="*50)
    print(pc.power_on())
    print(pc.install_os("Windows 11"))
    print(pc.run_program("Игра", cpu_load=80, ram_usage=60, vram_usage=6))
    print(f"\n{processor}")
    print(f"{ram1}")
    print(f"{graphics_card}")
    print(pc.power_off())

