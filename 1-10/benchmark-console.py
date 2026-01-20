"""
Программа для сравнения производительности и точности между numpy и PyTorch реализациями
лабораторных работ. Поддерживает динамическую работу с любой из 10 лабораторных работ.

Основные функции:
1. Запуск обеих реализаций с одинаковыми входными данными
2. Сравнение времени выполнения
3. Сравнение точности результатов
4. Валидация корректности выходных данных
"""

import sys
import os
import time
import importlib.util
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from typing import Dict, Any, Tuple, Optional, List
import traceback
import warnings
from pathlib import Path
import json

# Настройка для воспроизводимости
np.random.seed(42)

# Настройка matplotlib для поддержки русского языка
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.unicode_minus'] = False

# Подавление предупреждений
warnings.filterwarnings('ignore')


class BenchmarkRunner:
    """
    Класс для запуска и сравнения реализаций лабораторных работ
    """
    
    def __init__(self, lab_number: int, base_dir: str = None, 
                 numpy_dir: str = None, pytorch_dir: str = None):
        """
        Инициализация бенчмарка
        
        Параметры:
        - lab_number: номер лабораторной работы (1-10)
        - base_dir: базовая директория проекта (по умолчанию текущая)
        - numpy_dir: путь к папке с numpy реализациями (по умолчанию base_dir/one-by-one)
        - pytorch_dir: путь к папке с pytorch реализациями (по умолчанию base_dir/pytorch-realisation)
        """
        self.lab_number = lab_number
        if base_dir is None:
            self.base_dir = Path(__file__).parent
        else:
            self.base_dir = Path(base_dir)
        
        # Определение путей к папкам с реализациями
        if numpy_dir is None:
            self.numpy_dir = self.base_dir / 'one-by-one'
        else:
            self.numpy_dir = Path(numpy_dir)
        
        if pytorch_dir is None:
            self.pytorch_dir = self.base_dir / 'pytorch-realisation'
        else:
            self.pytorch_dir = Path(pytorch_dir)
        
        self.numpy_path = self.numpy_dir / f'{lab_number}_lab.py'
        self.pytorch_path = self.pytorch_dir / f'{lab_number}_lab_pytorch.py'
        
        self.results = {
            'numpy': {},
            'pytorch': {},
            'comparison': {}
        }
        
    def validate_files_exist(self) -> bool:
        """Проверка существования файлов"""
        numpy_exists = self.numpy_path.exists()
        pytorch_exists = self.pytorch_path.exists()
        
        if not numpy_exists:
            print(f"❌ Файл не найден: {self.numpy_path}")
        if not pytorch_exists:
            print(f"❌ Файл не найден: {self.pytorch_path}")
        
        return numpy_exists and pytorch_exists
    
    def run_module(self, module_path: Path, implementation_type: str) -> Dict[str, Any]:
        """
        Запуск модуля и захват результатов
        
        Параметры:
        - module_path: путь к файлу модуля
        - implementation_type: 'numpy' или 'pytorch'
        
        Возвращает:
        - словарь с результатами выполнения
        """
        print(f"\n{'='*80}")
        print(f"Запуск {implementation_type.upper()} реализации (lab {self.lab_number})")
        print(f"{'='*80}")
        
        result = {
            'success': False,
            'execution_time': None,
            'outputs': {},
            'errors': None,
            'warnings': []
        }
        
        # Сохранение текущего состояния sys.path и sys.modules
        original_path = sys.path.copy()
        original_cwd = os.getcwd()
        
        try:
            # Установка рабочей директории
            module_dir = module_path.parent
            os.chdir(module_dir)
            
            # Добавление директории в sys.path для импортов
            if str(module_dir) not in sys.path:
                sys.path.insert(0, str(module_dir))
            
            # Захват stdout для подавления print
            import io
            from contextlib import redirect_stdout, redirect_stderr
            
            stdout_capture = io.StringIO()
            stderr_capture = io.StringIO()
            
            start_time = time.perf_counter()
            
            # Запуск модуля
            with redirect_stdout(stdout_capture), redirect_stderr(stderr_capture):
                spec = importlib.util.spec_from_file_location(
                    f"lab_{self.lab_number}_{implementation_type}",
                    module_path
                )
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
            
            end_time = time.perf_counter()
            execution_time = (end_time - start_time) * 1000  # в миллисекундах
            
            # Извлечение переменных из модуля
            outputs = self._extract_outputs(module, implementation_type)
            
            # Проверка на предупреждения
            stderr_output = stderr_capture.getvalue()
            if stderr_output:
                result['warnings'].append(stderr_output)
            
            result['success'] = True
            result['execution_time'] = execution_time
            result['outputs'] = outputs
            result['stdout'] = stdout_capture.getvalue()
            
            print(f"✅ {implementation_type.upper()} реализация выполнена успешно")
            print(f"   Время выполнения: {execution_time:.4f} мс")
            
        except Exception as e:
            result['success'] = False
            result['errors'] = str(e)
            result['traceback'] = traceback.format_exc()
            print(f"❌ Ошибка в {implementation_type.upper()} реализации: {e}")
            
        finally:
            # Восстановление состояния
            sys.path = original_path
            os.chdir(original_cwd)
        
        return result
    
    def _extract_outputs(self, module: Any, implementation_type: str) -> Dict[str, Any]:
        """
        Извлечение выходных данных из модуля
        
        Параметры:
        - module: загруженный модуль
        - implementation_type: 'numpy' или 'pytorch'
        
        Возвращает:
        - словарь с извлеченными переменными
        """
        outputs = {}
        
        # Список переменных для извлечения (зависит от лабораторной работы)
        lab_specific_vars = {
            1: ['o_original', 'o_transposed', 'time_X_mean', 'time_XT_mean', 
                'theta_X', 'theta_XT', 'X', 'X_T', 'result_X', 'result_XT'],
            2: ['probs_final', 'pred_tokenized', 'pred_non_tokenized', 
                'TP_tokenized', 'TP_non_tokenized', 'time_tokenized_mean', 
                'time_non_tokenized_mean', 'H_embeddings'],
            3: ['decoder', 'probabilities', 'time_function_2_mean', 'time_function_3_mean'],
            4: ['encoder', 'hidden_states', 'softmax_w_output'],
            5: ['masked_loss', 'log_probs_per_position'],
            6: ['prob_1', 'prob_2', 'causal_mean', 'masked_mean', 'perm_mean'],
            7: ['log_likelihoods', 'total_log_likelihood'],
            8: ['pr_values', 'masked_values'],
            9: ['total_log_likelihood', 'final_attention_weights', 'final_output'],
            10: ['right_side_value', 'joint_prob', 'joint_prob_product']
        }
        
        # Получение списка переменных для текущей лабораторной работы
        vars_to_extract = lab_specific_vars.get(self.lab_number, [])
        
        # Попытка извлечь переменные
        for var_name in vars_to_extract:
            if hasattr(module, var_name):
                try:
                    value = getattr(module, var_name)
                    # Преобразование PyTorch тензоров в numpy
                    if hasattr(value, 'cpu') and hasattr(value, 'detach'):
                        value = value.detach().cpu().numpy()
                    elif hasattr(value, 'cpu'):
                        value = value.cpu().numpy()
                    elif hasattr(value, 'numpy'):
                        value = value.numpy()
                    outputs[var_name] = value
                except Exception as e:
                    pass
        
        # Извлечение всех numpy массивов и тензоров (кроме служебных)
        excluded_names = {'__builtins__', '__file__', '__name__', '__package__', 
                          '__doc__', '__loader__', '__spec__', '__cached__', '__path__'}
        
        for attr_name in dir(module):
            if attr_name.startswith('_') or attr_name in excluded_names:
                continue
            try:
                attr = getattr(module, attr_name)
                # Проверка на numpy array
                if isinstance(attr, np.ndarray):
                    if attr.size > 0 and attr.size < 1e6:  # Ограничение размера
                        outputs[attr_name] = attr
                # Проверка на PyTorch tensor
                elif hasattr(attr, 'cpu') and hasattr(attr, 'detach'):
                    try:
                        tensor_np = attr.detach().cpu().numpy()
                        if tensor_np.size > 0 and tensor_np.size < 1e6:
                            outputs[attr_name] = tensor_np
                    except:
                        pass
            except:
                pass
        
        # Чтение CSV файлов с результатами
        csv_outputs = self._read_csv_results(implementation_type)
        outputs.update(csv_outputs)
        
        return outputs
    
    def _read_csv_results(self, implementation_type: str) -> Dict[str, Any]:
        """
        Чтение CSV файлов с результатами
        
        Параметры:
        - implementation_type: 'numpy' или 'pytorch'
        
        Возвращает:
        - словарь с данными из CSV файлов
        """
        csv_outputs = {}
        
        # Определение паттернов имен CSV файлов для каждой лабораторной работы
        csv_patterns = {
            1: ['results_table.csv', 'results_table_pytorch.csv'],
            2: ['tp_differences_results.csv', 'tp_differences_results_pytorch.csv'],
            3: ['decoder_results.csv', 'decoder_results_pytorch.csv'],
            4: ['encoder_results.csv', 'encoder_results_pytorch.csv'],
            5: ['masked_lm_results.csv', 'masked_lm_results_pytorch.csv'],
            6: ['permutation_detailed_results.csv', 'permutation_detailed_results_pytorch.csv'],
            7: ['ngram_results.csv', 'ngram_results_pytorch.csv'],
            8: ['pretraining_results.csv', 'pretraining_results_pytorch.csv'],
            9: ['self_attention_results.csv', 'self_attention_results_pytorch.csv'],
            10: ['joint_probability_results.csv', 'joint_probability_results_pytorch.csv']
        }
        
        # Определение директории для поиска CSV
        if implementation_type == 'numpy':
            search_dir = self.numpy_path.parent
            csv_name = csv_patterns.get(self.lab_number, [None])[0]
        else:
            search_dir = self.pytorch_path.parent
            csv_name = csv_patterns.get(self.lab_number, [None, None])[1]
        
        if csv_name and search_dir.exists():
            csv_path = search_dir / csv_name
            if csv_path.exists():
                try:
                    df = pd.read_csv(csv_path, encoding='utf-8-sig')
                    # Преобразование DataFrame в словарь для удобства сравнения
                    if 'Метрика' in df.columns and 'Значение' in df.columns:
                        csv_outputs[f'csv_{csv_name}'] = df.set_index('Метрика')['Значение'].to_dict()
                    else:
                        csv_outputs[f'csv_{csv_name}'] = df
                except Exception as e:
                    pass
        
        return csv_outputs
    
    def validate_outputs(self, outputs: Dict[str, Any], implementation_type: str) -> Dict[str, Any]:
        """
        Валидация выходных данных
        
        Параметры:
        - outputs: словарь с выходными данными
        - implementation_type: 'numpy' или 'pytorch'
        
        Возвращает:
        - словарь с результатами валидации
        """
        validation = {
            'is_valid': True,
            'errors': [],
            'warnings': [],
            'statistics': {}
        }
        
        for var_name, value in outputs.items():
            # Пропуск CSV данных (они валидируются отдельно)
            if var_name.startswith('csv_'):
                continue
            
            if isinstance(value, np.ndarray):
                # Проверка на пустой массив
                if value.size == 0:
                    validation['warnings'].append(
                        f"{var_name}: пустой массив"
                    )
                    continue
                
                # Проверка, что массив содержит числовые типы
                try:
                    # Попытка преобразовать в числовой тип для проверок
                    value_num = value.astype(np.float64, copy=False)
                except (TypeError, ValueError):
                    # Если не удалось преобразовать, пропускаем числовые проверки
                    validation['statistics'][var_name] = {
                        'shape': value.shape,
                        'dtype': str(value.dtype),
                        'size': int(value.size),
                        'note': 'Нечисловой тип данных - числовые проверки пропущены'
                    }
                    continue
                
                # Проверка на NaN
                try:
                    nan_count = np.sum(np.isnan(value_num))
                    if nan_count > 0:
                        nan_percent = (nan_count / value_num.size) * 100
                        if nan_percent > 10:  # Более 10% NaN - ошибка
                            validation['is_valid'] = False
                            validation['errors'].append(
                                f"{var_name}: содержит {nan_percent:.2f}% NaN значений"
                            )
                        else:
                            validation['warnings'].append(
                                f"{var_name}: содержит {nan_percent:.2f}% NaN значений"
                            )
                    has_nan = bool(np.any(np.isnan(value_num)))
                except (TypeError, ValueError):
                    has_nan = False
                
                # Проверка на Inf
                try:
                    inf_count = np.sum(np.isinf(value_num))
                    if inf_count > 0:
                        inf_percent = (inf_count / value_num.size) * 100
                        validation['warnings'].append(
                            f"{var_name}: содержит {inf_percent:.2f}% Inf значений"
                        )
                    has_inf = bool(np.any(np.isinf(value_num)))
                except (TypeError, ValueError):
                    has_inf = False
                
                # Проверка на разумные значения (не слишком большие)
                try:
                    finite_values = value_num[np.isfinite(value_num)]
                    if len(finite_values) > 0:
                        max_abs = np.max(np.abs(finite_values))
                        if max_abs > 1e10:
                            validation['warnings'].append(
                                f"{var_name}: содержит очень большие значения (max={max_abs:.2e})"
                            )
                except (TypeError, ValueError):
                    pass
                
                # Статистика
                try:
                    validation['statistics'][var_name] = {
                        'shape': value_num.shape,
                        'dtype': str(value_num.dtype),
                        'size': int(value_num.size),
                        'mean': float(np.nanmean(value_num)) if value_num.size > 0 else None,
                        'std': float(np.nanstd(value_num)) if value_num.size > 0 else None,
                        'min': float(np.nanmin(value_num)) if value_num.size > 0 else None,
                        'max': float(np.nanmax(value_num)) if value_num.size > 0 else None,
                        'has_nan': has_nan,
                        'has_inf': has_inf
                    }
                except (TypeError, ValueError):
                    validation['statistics'][var_name] = {
                        'shape': value_num.shape,
                        'dtype': str(value_num.dtype),
                        'size': int(value_num.size),
                        'note': 'Не удалось вычислить статистику'
                    }
            elif isinstance(value, (int, float, np.number)):
                # Проверка на NaN и Inf для скаляров
                if np.isnan(value) or np.isinf(value):
                    validation['is_valid'] = False
                    validation['errors'].append(
                        f"{var_name}: значение равно NaN или Inf"
                    )
                elif abs(value) > 1e10:
                    validation['warnings'].append(
                        f"{var_name}: очень большое значение ({value:.2e})"
                    )
                validation['statistics'][var_name] = {
                    'value': float(value),
                    'type': type(value).__name__
                }
            elif isinstance(value, dict):
                # Валидация словарей (например, из CSV)
                validation['statistics'][var_name] = {
                    'type': 'dict',
                    'keys_count': len(value)
                }
            elif isinstance(value, pd.DataFrame):
                # Валидация DataFrame
                validation['statistics'][var_name] = {
                    'type': 'DataFrame',
                    'shape': value.shape,
                    'columns': list(value.columns)
                }
        
        return validation
    
    def compare_results(self) -> Dict[str, Any]:
        """
        Сравнение результатов numpy и PyTorch реализаций
        
        Возвращает:
        - словарь с результатами сравнения
        """
        comparison = {
            'performance': {},
            'accuracy': {},
            'validation': {}
        }
        
        numpy_result = self.results['numpy']
        pytorch_result = self.results['pytorch']
        
        # Сравнение производительности
        if numpy_result.get('execution_time') and pytorch_result.get('execution_time'):
            numpy_time = numpy_result['execution_time']
            pytorch_time = pytorch_result['execution_time']
            
            comparison['performance'] = {
                'numpy_time_ms': numpy_time,
                'pytorch_time_ms': pytorch_time,
                'speedup': numpy_time / pytorch_time if pytorch_time > 0 else None,
                'time_diff_ms': abs(numpy_time - pytorch_time),
                'time_diff_percent': abs(numpy_time - pytorch_time) / numpy_time * 100 if numpy_time > 0 else 0
            }
        
        # Сравнение точности (для общих переменных)
        numpy_outputs = numpy_result.get('outputs', {})
        pytorch_outputs = pytorch_result.get('outputs', {})
        
        common_vars = set(numpy_outputs.keys()) & set(pytorch_outputs.keys())
        
        accuracy_comparison = {}
        for var_name in common_vars:
            # Пропуск CSV данных (они сравниваются отдельно)
            if var_name.startswith('csv_'):
                continue
                
            numpy_val = numpy_outputs[var_name]
            pytorch_val = pytorch_outputs[var_name]
            
            if isinstance(numpy_val, np.ndarray) and isinstance(pytorch_val, np.ndarray):
                # Проверка, что массивы содержат числовые типы
                try:
                    # Попытка преобразовать в числовой тип
                    numpy_val_num = numpy_val.astype(np.float64, copy=False)
                    pytorch_val_num = pytorch_val.astype(np.float64, copy=False)
                except (TypeError, ValueError):
                    # Если не удалось преобразовать, пропускаем сравнение
                    accuracy_comparison[var_name] = {
                        'error': 'Массивы содержат нечисловые типы данных',
                        'numpy_dtype': str(numpy_val.dtype),
                        'pytorch_dtype': str(pytorch_val.dtype)
                    }
                    continue
                
                # Проверка совместимости форм
                if numpy_val_num.shape == pytorch_val_num.shape:
                    # Фильтрация NaN и Inf для корректного сравнения
                    try:
                        mask = np.isfinite(numpy_val_num) & np.isfinite(pytorch_val_num)
                    except (TypeError, ValueError):
                        accuracy_comparison[var_name] = {
                            'shapes_match': True,
                            'error': 'Не удалось проверить конечность значений'
                        }
                        continue
                    
                    if np.sum(mask) > 0:
                        numpy_clean = numpy_val_num[mask]
                        pytorch_clean = pytorch_val_num[mask]
                        
                        # Вычисление метрик различия
                        diff = np.abs(numpy_clean - pytorch_clean)
                        mse = np.mean(diff ** 2)
                        mae = np.mean(diff)
                        max_diff = np.max(diff)
                        numpy_mean_abs = np.abs(numpy_clean).mean()
                        relative_error = mae / (numpy_mean_abs + 1e-10)
                        
                        # Проверка на близость результатов (с учетом численной точности)
                        is_close = np.allclose(numpy_clean, pytorch_clean, rtol=1e-4, atol=1e-6)
                        
                        accuracy_comparison[var_name] = {
                            'mse': float(mse),
                            'mae': float(mae),
                            'max_diff': float(max_diff),
                            'relative_error': float(relative_error),
                            'shapes_match': True,
                            'is_close': bool(is_close),
                            'finite_elements': int(np.sum(mask)),
                            'total_elements': int(numpy_val_num.size)
                        }
                    else:
                        accuracy_comparison[var_name] = {
                            'shapes_match': True,
                            'error': 'Нет конечных значений для сравнения'
                        }
                else:
                    accuracy_comparison[var_name] = {
                        'shapes_match': False,
                        'numpy_shape': numpy_val_num.shape,
                        'pytorch_shape': pytorch_val_num.shape
                    }
            elif isinstance(numpy_val, (int, float, np.number)) and isinstance(pytorch_val, (int, float, np.number)):
                if np.isfinite(numpy_val) and np.isfinite(pytorch_val):
                    diff = abs(float(numpy_val) - float(pytorch_val))
                    numpy_abs = abs(float(numpy_val))
                    relative_error = diff / (numpy_abs + 1e-10)
                    is_close = np.isclose(numpy_val, pytorch_val, rtol=1e-4, atol=1e-6)
                    
                    accuracy_comparison[var_name] = {
                        'absolute_diff': diff,
                        'relative_error': relative_error,
                        'is_close': bool(is_close),
                        'numpy_value': float(numpy_val),
                        'pytorch_value': float(pytorch_val)
                    }
                else:
                    accuracy_comparison[var_name] = {
                        'error': 'Значения не конечны'
                    }
            elif isinstance(numpy_val, dict) and isinstance(pytorch_val, dict):
                # Сравнение словарей (например, из CSV)
                common_keys = set(numpy_val.keys()) & set(pytorch_val.keys())
                dict_comparison = {}
                for key in common_keys:
                    try:
                        numpy_v = numpy_val[key]
                        pytorch_v = pytorch_val[key]
                        # Попытка преобразовать в числа
                        try:
                            numpy_num = float(numpy_v)
                            pytorch_num = float(pytorch_v)
                            if np.isfinite(numpy_num) and np.isfinite(pytorch_num):
                                diff = abs(numpy_num - pytorch_num)
                                relative_error = diff / (abs(numpy_num) + 1e-10)
                                dict_comparison[key] = {
                                    'absolute_diff': diff,
                                    'relative_error': relative_error,
                                    'numpy_value': numpy_num,
                                    'pytorch_value': pytorch_num
                                }
                        except (ValueError, TypeError):
                            # Если не числа, просто сравниваем строки
                            dict_comparison[key] = {
                                'match': numpy_v == pytorch_v,
                                'numpy_value': str(numpy_v),
                                'pytorch_value': str(pytorch_v)
                            }
                    except:
                        pass
                
                if dict_comparison:
                    accuracy_comparison[var_name] = {
                        'type': 'dict',
                        'comparison': dict_comparison,
                        'common_keys': len(common_keys)
                    }
        
        comparison['accuracy'] = accuracy_comparison
        
        # Валидация
        numpy_validation = self.validate_outputs(numpy_outputs, 'numpy')
        pytorch_validation = self.validate_outputs(pytorch_outputs, 'pytorch')
        
        comparison['validation'] = {
            'numpy': numpy_validation,
            'pytorch': pytorch_validation,
            'both_valid': numpy_validation['is_valid'] and pytorch_validation['is_valid']
        }
        
        return comparison
    
    def run_benchmark(self) -> Dict[str, Any]:
        """
        Запуск полного бенчмарка
        
        Возвращает:
        - словарь с полными результатами
        """
        print(f"\n{'='*80}")
        print(f"БЕНЧМАРК ЛАБОРАТОРНОЙ РАБОТЫ {self.lab_number}")
        print(f"{'='*80}")
        
        # Проверка существования файлов
        if not self.validate_files_exist():
            return {'error': 'Файлы не найдены'}
        
        # Запуск numpy реализации
        numpy_result = self.run_module(self.numpy_path, 'numpy')
        self.results['numpy'] = numpy_result
        
        # Запуск PyTorch реализации
        pytorch_result = self.run_module(self.pytorch_path, 'pytorch')
        self.results['pytorch'] = pytorch_result
        
        # Сравнение результатов
        if numpy_result['success'] and pytorch_result['success']:
            comparison = self.compare_results()
            self.results['comparison'] = comparison
        else:
            print("\n⚠️  Невозможно сравнить результаты из-за ошибок в одной из реализаций")
            if not numpy_result['success']:
                print(f"   NumPy ошибка: {numpy_result.get('errors', 'Unknown')}")
            if not pytorch_result['success']:
                print(f"   PyTorch ошибка: {pytorch_result.get('errors', 'Unknown')}")
        
        return self.results
    
    def generate_report(self, output_dir: Optional[str] = None) -> str:
        """
        Генерация отчета о сравнении
        
        Параметры:
        - output_dir: директория для сохранения отчета (по умолчанию текущая)
        
        Возвращает:
        - путь к сохраненному отчету
        """
        if output_dir is None:
            output_dir = self.base_dir
        else:
            output_dir = Path(output_dir)
        
        output_dir.mkdir(parents=True, exist_ok=True)
        
        report_path = output_dir / f'benchmark_report_lab_{self.lab_number}.md'
        
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(f"# Отчет о сравнении реализаций лабораторной работы {self.lab_number}\n\n")
            f.write(f"Дата: {time.strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            f.write("---\n\n")
            
            # Статус выполнения
            f.write("## Статус выполнения\n\n")
            numpy_success = self.results['numpy'].get('success', False)
            pytorch_success = self.results['pytorch'].get('success', False)
            
            f.write(f"- **NumPy реализация:** {'✅ Успешно' if numpy_success else '❌ Ошибка'}\n")
            f.write(f"- **PyTorch реализация:** {'✅ Успешно' if pytorch_success else '❌ Ошибка'}\n\n")
            
            if not numpy_success:
                f.write(f"**Ошибка NumPy:**\n```\n{self.results['numpy'].get('errors', 'Unknown')}\n```\n\n")
            if not pytorch_success:
                f.write(f"**Ошибка PyTorch:**\n```\n{self.results['pytorch'].get('errors', 'Unknown')}\n```\n\n")
            
            # Производительность
            if 'comparison' in self.results and 'performance' in self.results['comparison']:
                perf = self.results['comparison']['performance']
                f.write("## Производительность\n\n")
                f.write(f"- **Время NumPy:** {perf.get('numpy_time_ms', 'N/A'):.4f} мс\n")
                f.write(f"- **Время PyTorch:** {perf.get('pytorch_time_ms', 'N/A'):.4f} мс\n")
                if perf.get('speedup'):
                    speedup = perf['speedup']
                    if speedup > 1:
                        f.write(f"- **Ускорение PyTorch:** {speedup:.4f}x (PyTorch быстрее)\n")
                    else:
                        f.write(f"- **Ускорение NumPy:** {1/speedup:.4f}x (NumPy быстрее)\n")
                f.write(f"- **Разница во времени:** {perf.get('time_diff_ms', 'N/A'):.4f} мс ({perf.get('time_diff_percent', 0):.2f}%)\n\n")
            
            # Точность
            if 'comparison' in self.results and 'accuracy' in self.results['comparison']:
                f.write("## Сравнение точности\n\n")
                accuracy = self.results['comparison']['accuracy']
                if accuracy:
                    f.write("| Переменная | MSE | MAE | Макс. разница | Относительная ошибка |\n")
                    f.write("|------------|-----|-----|---------------|----------------------|\n")
                    for var_name, metrics in accuracy.items():
                        if isinstance(metrics, dict) and 'mse' in metrics:
                            f.write(f"| {var_name} | {metrics['mse']:.6e} | {metrics['mae']:.6e} | "
                                   f"{metrics['max_diff']:.6e} | {metrics['relative_error']:.6e} |\n")
                f.write("\n")
            
            # Валидация
            if 'comparison' in self.results and 'validation' in self.results['comparison']:
                f.write("## Валидация результатов\n\n")
                validation = self.results['comparison']['validation']
                f.write(f"- **Обе реализации валидны:** {'✅ Да' if validation.get('both_valid', False) else '❌ Нет'}\n\n")
                
                numpy_val = validation.get('numpy', {})
                pytorch_val = validation.get('pytorch', {})
                
                if numpy_val.get('errors'):
                    f.write("### Ошибки NumPy:\n")
                    for error in numpy_val['errors']:
                        f.write(f"- {error}\n")
                    f.write("\n")
                
                if pytorch_val.get('errors'):
                    f.write("### Ошибки PyTorch:\n")
                    for error in pytorch_val['errors']:
                        f.write(f"- {error}\n")
                    f.write("\n")
        
        print(f"\n📄 Отчет сохранен: {report_path}")
        return str(report_path)
    
    def save_comparison_table(self, output_dir: Optional[str] = None) -> str:
        """
        Сохранение таблицы сравнения в CSV
        
        Параметры:
        - output_dir: директория для сохранения (по умолчанию текущая)
        
        Возвращает:
        - путь к сохраненному файлу
        """
        if output_dir is None:
            output_dir = self.base_dir
        else:
            output_dir = Path(output_dir)
        
        output_dir.mkdir(parents=True, exist_ok=True)
        
        csv_path = output_dir / f'benchmark_comparison_lab_{self.lab_number}.csv'
        
        data = []
        
        # Производительность
        if 'comparison' in self.results and 'performance' in self.results['comparison']:
            perf = self.results['comparison']['performance']
            data.append({
                'Метрика': 'Время выполнения (мс)',
                'NumPy': f"{perf.get('numpy_time_ms', 0):.8f}",
                'PyTorch': f"{perf.get('pytorch_time_ms', 0):.8f}",
                'Разница (%)': f"{perf.get('time_diff_percent', 0):.4f}"
            })
        
        # Точность
        if 'comparison' in self.results and 'accuracy' in self.results['comparison']:
            accuracy = self.results['comparison']['accuracy']
            for var_name, metrics in accuracy.items():
                if isinstance(metrics, dict) and 'mse' in metrics:
                    data.append({
                        'Метрика': f'Точность: {var_name} (MSE)',
                        'NumPy': 'N/A',
                        'PyTorch': 'N/A',
                        'Разница (%)': f"{metrics['mse']:.8e}"
                    })
        
        if data:
            df = pd.DataFrame(data)
            df.to_csv(csv_path, index=False, encoding='utf-8-sig')
            print(f"📊 Таблица сравнения сохранена: {csv_path}")
            return str(csv_path)
        
        return None


def run_all_benchmarks(base_dir: str = None, output_dir: str = None,
                       numpy_dir: str = None, pytorch_dir: str = None) -> Dict[int, Dict[str, Any]]:
    """
    Запуск бенчмарков для всех лабораторных работ
    
    Параметры:
    - base_dir: базовая директория проекта
    - output_dir: директория для сохранения отчетов
    - numpy_dir: путь к папке с numpy реализациями
    - pytorch_dir: путь к папке с pytorch реализациями
    
    Возвращает:
    - словарь с результатами для каждой лабораторной работы
    """
    all_results = {}
    
    print(f"\n{'='*80}")
    print("ЗАПУСК БЕНЧМАРКОВ ДЛЯ ВСЕХ ЛАБОРАТОРНЫХ РАБОТ")
    print(f"{'='*80}\n")
    
    for lab_num in range(1, 11):
        print(f"\n{'='*80}")
        print(f"Лабораторная работа {lab_num}/10")
        print(f"{'='*80}")
        
        try:
            benchmark = BenchmarkRunner(lab_num, base_dir, numpy_dir, pytorch_dir)
            if benchmark.validate_files_exist():
                results = benchmark.run_benchmark()
                all_results[lab_num] = results
                
                if results['numpy'].get('success') and results['pytorch'].get('success'):
                    benchmark.generate_report(output_dir)
                    benchmark.save_comparison_table(output_dir)
            else:
                print(f"⚠️  Пропуск лабораторной работы {lab_num} (файлы не найдены)")
                all_results[lab_num] = {'error': 'Файлы не найдены'}
        except Exception as e:
            print(f"❌ Ошибка при выполнении лабораторной работы {lab_num}: {e}")
            all_results[lab_num] = {'error': str(e)}
    
    # Генерация сводного отчета
    generate_summary_report(all_results, output_dir)
    
    return all_results


def generate_summary_report(all_results: Dict[int, Dict[str, Any]], output_dir: Optional[str] = None):
    """
    Генерация сводного отчета по всем лабораторным работам
    
    Параметры:
    - all_results: словарь с результатами всех лабораторных работ
    - output_dir: директория для сохранения отчета
    """
    if output_dir is None:
        output_dir = Path(__file__).parent
    else:
        output_dir = Path(output_dir)
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    report_path = output_dir / 'benchmark_summary_report.md'
    
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("# Сводный отчет о сравнении реализаций всех лабораторных работ\n\n")
        f.write(f"Дата: {time.strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        f.write("---\n\n")
        
        # Таблица результатов
        f.write("## Сводная таблица результатов\n\n")
        f.write("| Лаб. | NumPy | PyTorch | Ускорение | Валидация |\n")
        f.write("|------|-------|---------|-----------|-----------|\n")
        
        for lab_num in sorted(all_results.keys()):
            results = all_results[lab_num]
            
            numpy_success = results.get('numpy', {}).get('success', False)
            pytorch_success = results.get('pytorch', {}).get('success', False)
            
            if numpy_success and pytorch_success:
                comparison = results.get('comparison', {})
                perf = comparison.get('performance', {})
                validation = comparison.get('validation', {})
                
                numpy_time = perf.get('numpy_time_ms', 0)
                pytorch_time = perf.get('pytorch_time_ms', 0)
                speedup = perf.get('speedup', 1)
                
                if speedup > 1:
                    speedup_str = f"PyTorch {speedup:.2f}x"
                elif speedup < 1:
                    speedup_str = f"NumPy {1/speedup:.2f}x"
                else:
                    speedup_str = "Одинаково"
                
                valid_str = "✅" if validation.get('both_valid', False) else "❌"
                
                f.write(f"| {lab_num} | ✅ | ✅ | {speedup_str} | {valid_str} |\n")
            else:
                numpy_status = "✅" if numpy_success else "❌"
                pytorch_status = "✅" if pytorch_success else "❌"
                f.write(f"| {lab_num} | {numpy_status} | {pytorch_status} | N/A | N/A |\n")
        
        f.write("\n")
        
        # Детальная статистика
        f.write("## Детальная статистика\n\n")
        for lab_num in sorted(all_results.keys()):
            results = all_results[lab_num]
            f.write(f"### Лабораторная работа {lab_num}\n\n")
            
            if results.get('error'):
                f.write(f"**Ошибка:** {results['error']}\n\n")
                continue
            
            numpy_result = results.get('numpy', {})
            pytorch_result = results.get('pytorch', {})
            
            if numpy_result.get('success') and pytorch_result.get('success'):
                comparison = results.get('comparison', {})
                
                # Производительность
                perf = comparison.get('performance', {})
                if perf:
                    f.write("**Производительность:**\n")
                    f.write(f"- NumPy: {perf.get('numpy_time_ms', 0):.4f} мс\n")
                    f.write(f"- PyTorch: {perf.get('pytorch_time_ms', 0):.4f} мс\n")
                    if perf.get('speedup'):
                        speedup = perf['speedup']
                        if speedup > 1:
                            f.write(f"- PyTorch быстрее в {speedup:.4f} раз\n")
                        else:
                            f.write(f"- NumPy быстрее в {1/speedup:.4f} раз\n")
                    f.write("\n")
                
                # Валидация
                validation = comparison.get('validation', {})
                if validation:
                    f.write(f"**Валидация:** {'✅ Валидно' if validation.get('both_valid', False) else '❌ Ошибки'}\n\n")
            
            f.write("\n")
    
    print(f"\n📊 Сводный отчет сохранен: {report_path}")


def print_menu():
    """Вывод главного меню"""
    print("\n" + "="*80)
    print("БЕНЧМАРК СРАВНЕНИЯ РЕАЛИЗАЦИЙ ЛАБОРАТОРНЫХ РАБОТ")
    print("="*80)
    print("\nВыберите действие:")
    print("  1. Сравнить одну лабораторную работу (1-10)")
    print("  2. Сравнить все лабораторные работы")
    print("  3. Настройки (базовая директория, директория вывода)")
    print("  4. Показать текущие настройки")
    print("  5. Выход")
    print("\n" + "-"*80)


def get_user_choice(prompt: str, valid_choices: list = None) -> str:
    """
    Получение выбора пользователя с валидацией
    
    Параметры:
    - prompt: текст запроса
    - valid_choices: список допустимых значений (None = любой ввод)
    
    Возвращает:
    - строку с выбором пользователя
    """
    while True:
        try:
            choice = input(prompt).strip()
            if valid_choices is None:
                return choice
            if choice in valid_choices:
                return choice
            print(f"❌ Неверный выбор. Допустимые значения: {', '.join(valid_choices)}")
        except KeyboardInterrupt:
            print("\n\n⚠️  Прервано пользователем")
            return None
        except EOFError:
            return None


def get_lab_number() -> Optional[int]:
    """Получение номера лабораторной работы от пользователя"""
    print("\n" + "-"*80)
    print("Выберите лабораторную работу:")
    for i in range(1, 11):
        print(f"  {i}. Лабораторная работа {i}")
    print("  0. Назад в меню")
    print("-"*80)
    
    choice = get_user_choice("\nВведите номер (1-10, 0 для возврата): ", 
                            [str(i) for i in range(11)])
    
    if choice is None:
        return None
    
    lab_num = int(choice)
    if lab_num == 0:
        return None
    return lab_num


def run_single_benchmark_interactive(base_dir: str = None, output_dir: str = None,
                                     numpy_dir: str = None, pytorch_dir: str = None):
    """Интерактивный запуск бенчмарка для одной лабораторной работы"""
    lab_num = get_lab_number()
    
    if lab_num is None:
        return
    
    print(f"\n{'='*80}")
    print(f"Запуск сравнения для лабораторной работы {lab_num}")
    print(f"{'='*80}")
    
    benchmark = BenchmarkRunner(lab_num, base_dir, numpy_dir, pytorch_dir)
    
    # Проверка существования файлов
    if not benchmark.validate_files_exist():
        print("\n❌ Файлы не найдены. Проверьте настройки:")
        print(f"   - Базовая директория: {base_dir or 'по умолчанию'}")
        print(f"   - Папка NumPy: {numpy_dir or 'по умолчанию'}")
        print(f"   - Папка PyTorch: {pytorch_dir or 'по умолчанию'}")
        print("\n   Используйте опцию 3 в главном меню для изменения настроек.")
        input("\nНажмите Enter для продолжения...")
        return
    
    # Запуск бенчмарка
    results = benchmark.run_benchmark()
    
    # Генерация отчетов
    if benchmark.results['numpy'].get('success') and benchmark.results['pytorch'].get('success'):
        benchmark.generate_report(output_dir)
        benchmark.save_comparison_table(output_dir)
        
        # Вывод краткого резюме
        print(f"\n{'='*80}")
        print("КРАТКОЕ РЕЗЮМЕ")
        print(f"{'='*80}")
        
        if 'comparison' in results and 'performance' in results['comparison']:
            perf = results['comparison']['performance']
            print(f"\n⏱️  Время выполнения:")
            print(f"   NumPy:   {perf.get('numpy_time_ms', 0):.4f} мс")
            print(f"   PyTorch: {perf.get('pytorch_time_ms', 0):.4f} мс")
            if perf.get('speedup'):
                speedup = perf['speedup']
                if speedup > 1:
                    print(f"   🚀 PyTorch быстрее в {speedup:.4f} раз")
                else:
                    print(f"   🚀 NumPy быстрее в {1/speedup:.4f} раз")
        
        if 'comparison' in results and 'validation' in results['comparison']:
            validation = results['comparison']['validation']
            print(f"\n✔️  Валидация:")
            valid_status = "✅ Да" if validation.get('both_valid', False) else "❌ Нет"
            print(f"   Обе реализации валидны: {valid_status}")
            
            # Вывод информации о точности
            accuracy = results['comparison'].get('accuracy', {})
            if accuracy:
                print(f"\n📊 Точность (совпадающие переменные):")
                close_count = sum(1 for v in accuracy.values() 
                                if isinstance(v, dict) and v.get('is_close', False))
                total_count = len([v for v in accuracy.values() if isinstance(v, dict) and 'is_close' in v])
                if total_count > 0:
                    print(f"   Совпадают: {close_count}/{total_count}")
                    if close_count == total_count:
                        print("   ✅ Все переменные совпадают!")
                    else:
                        print(f"   ⚠️  {total_count - close_count} переменных различаются")
        
        print(f"\n📄 Отчеты сохранены в директории: {output_dir or benchmark.base_dir}")
    else:
        print("\n❌ Не удалось выполнить сравнение из-за ошибок в реализациях")
    
    input("\nНажмите Enter для продолжения...")


def run_all_benchmarks_interactive(base_dir: str = None, output_dir: str = None,
                                   numpy_dir: str = None, pytorch_dir: str = None):
    """Интерактивный запуск бенчмарков для всех лабораторных работ"""
    print("\n" + "="*80)
    print("Запуск сравнения для ВСЕХ лабораторных работ")
    print("="*80)
    print("\n⚠️  Это может занять значительное время...")
    
    confirm = get_user_choice("\nПродолжить? (y/n): ", ['y', 'Y', 'n', 'N', 'yes', 'no'])
    
    if confirm is None or confirm.lower() in ['n', 'no']:
        return
    
    all_results = run_all_benchmarks(base_dir, output_dir, numpy_dir, pytorch_dir)
    
    # Вывод краткого резюме
    print(f"\n{'='*80}")
    print("КРАТКОЕ РЕЗЮМЕ ПО ВСЕМ ЛАБОРАТОРНЫМ РАБОТАМ")
    print(f"{'='*80}")
    
    successful = sum(1 for r in all_results.values() 
                   if r.get('numpy', {}).get('success') and r.get('pytorch', {}).get('success'))
    print(f"\n✅ Успешно выполнено: {successful}/10")
    
    if successful > 0:
        print("\n📊 Сводная таблица:")
        print("| Лаб | NumPy | PyTorch | Ускорение | Валидация |")
        print("|-----|-------|---------|-----------|-----------|")
        
        for lab_num in sorted(all_results.keys()):
            results = all_results[lab_num]
            numpy_success = results.get('numpy', {}).get('success', False)
            pytorch_success = results.get('pytorch', {}).get('success', False)
            
            if numpy_success and pytorch_success:
                comparison = results.get('comparison', {})
                perf = comparison.get('performance', {})
                validation = comparison.get('validation', {})
                
                speedup = perf.get('speedup', 1)
                if speedup > 1:
                    speedup_str = f"PyTorch {speedup:.2f}x"
                elif speedup < 1:
                    speedup_str = f"NumPy {1/speedup:.2f}x"
                else:
                    speedup_str = "Одинаково"
                
                valid_str = "✅" if validation.get('both_valid', False) else "❌"
                
                print(f"| {lab_num:4d} |   ✅   |    ✅    | {speedup_str:15s} |     {valid_str}     |")
            else:
                numpy_status = "✅" if numpy_success else "❌"
                pytorch_status = "✅" if pytorch_success else "❌"
                print(f"| {lab_num:4d} |   {numpy_status}   |    {pytorch_status}    | N/A            |    N/A    |")
    
    print(f"\n📄 Сводный отчет сохранен: {output_dir or Path(__file__).parent}")
    input("\nНажмите Enter для продолжения...")


def show_settings(base_dir: str = None, output_dir: str = None,
                  numpy_dir: str = None, pytorch_dir: str = None):
    """Отображение текущих настроек"""
    print("\n" + "="*80)
    print("ТЕКУЩИЕ НАСТРОЙКИ")
    print("="*80)
    
    if base_dir is None:
        base_dir = str(Path(__file__).parent)
    if output_dir is None:
        output_dir = str(Path(__file__).parent)
    if numpy_dir is None:
        numpy_dir = str(Path(base_dir) / 'one-by-one')
    if pytorch_dir is None:
        pytorch_dir = str(Path(base_dir) / 'pytorch-realisation')
    
    print(f"\n📁 Базовая директория:")
    print(f"   {base_dir}")
    
    print(f"\n📂 Исходные папки:")
    print(f"   NumPy реализация: {numpy_dir}")
    print(f"   PyTorch реализация: {pytorch_dir}")
    
    print(f"\n📂 Директория для отчетов:")
    print(f"   {output_dir}")
    
    print("\n" + "-"*80)
    input("\nНажмите Enter для продолжения...")


def configure_settings() -> Tuple[Optional[str], Optional[str], Optional[str], Optional[str]]:
    """Настройка параметров программы"""
    print("\n" + "="*80)
    print("НАСТРОЙКИ")
    print("="*80)
    
    print("\n1. Изменить базовую директорию")
    print("2. Изменить директорию для отчетов")
    print("3. Изменить папку с NumPy реализациями")
    print("4. Изменить папку с PyTorch реализациями")
    print("5. Сбросить настройки (использовать значения по умолчанию)")
    print("6. Назад в меню")
    
    choice = get_user_choice("\nВыберите действие (1-6): ", ['1', '2', '3', '4', '5', '6'])
    
    if choice is None or choice == '6':
        return None, None, None, None
    
    base_dir = None
    output_dir = None
    numpy_dir = None
    pytorch_dir = None
    
    if choice == '1':
        print("\nТекущая базовая директория:", Path(__file__).parent)
        new_dir = input("Введите новый путь (или Enter для отмены): ").strip()
        if new_dir and Path(new_dir).exists():
            base_dir = new_dir
            print(f"✅ Базовая директория установлена: {base_dir}")
        elif new_dir:
            print(f"❌ Директория не существует: {new_dir}")
        input("\nНажмите Enter для продолжения...")
    
    elif choice == '2':
        print("\nТекущая директория для отчетов:", Path(__file__).parent)
        new_dir = input("Введите новый путь (или Enter для отмены): ").strip()
        if new_dir:
            output_dir = new_dir
            Path(output_dir).mkdir(parents=True, exist_ok=True)
            print(f"✅ Директория для отчетов установлена: {output_dir}")
        input("\nНажмите Enter для продолжения...")
    
    elif choice == '3':
        # Загружаем текущие настройки для отображения
        current_base, _, current_numpy, _ = load_settings()
        if current_numpy:
            print(f"\nТекущая папка с NumPy реализациями: {current_numpy}")
        else:
            default_numpy = Path(__file__).parent / 'one-by-one'
            print(f"\nТекущая папка с NumPy реализациями (по умолчанию): {default_numpy}")
        new_dir = input("Введите новый путь (или Enter для отмены): ").strip()
        if new_dir and Path(new_dir).exists():
            numpy_dir = new_dir
            print(f"✅ Папка с NumPy реализациями установлена: {numpy_dir}")
        elif new_dir:
            print(f"❌ Директория не существует: {new_dir}")
        input("\nНажмите Enter для продолжения...")
    
    elif choice == '4':
        # Загружаем текущие настройки для отображения
        current_base, _, _, current_pytorch = load_settings()
        if current_pytorch:
            print(f"\nТекущая папка с PyTorch реализациями: {current_pytorch}")
        else:
            default_pytorch = Path(__file__).parent / 'pytorch-realisation'
            print(f"\nТекущая папка с PyTorch реализациями (по умолчанию): {default_pytorch}")
        new_dir = input("Введите новый путь (или Enter для отмены): ").strip()
        if new_dir and Path(new_dir).exists():
            pytorch_dir = new_dir
            print(f"✅ Папка с PyTorch реализациями установлена: {pytorch_dir}")
        elif new_dir:
            print(f"❌ Директория не существует: {new_dir}")
        input("\nНажмите Enter для продолжения...")
    
    elif choice == '5':
        # Удаление файла конфигурации для сброса
        config_path = get_config_path()
        if config_path.exists():
            try:
                config_path.unlink()
                print("✅ Настройки сброшены к значениям по умолчанию")
                print(f"   Файл конфигурации удален: {config_path}")
            except IOError as e:
                print(f"❌ Ошибка при удалении файла конфигурации: {e}")
        else:
            print("✅ Настройки уже сброшены (файл конфигурации не существует)")
        input("\nНажмите Enter для продолжения...")
        return None, None, None, None  # Возвращаем None для всех, чтобы сбросить
    
    return base_dir, output_dir, numpy_dir, pytorch_dir


def get_config_path() -> Path:
    """Получение пути к файлу конфигурации"""
    # Сохраняем рядом с файлом benchmark_comparison.py
    script_dir = Path(__file__).parent
    return script_dir / 'benchmark_config.json'


def load_settings() -> Tuple[Optional[str], Optional[str], Optional[str], Optional[str]]:
    """
    Загрузка настроек из файла конфигурации
    
    Возвращает:
    - (base_dir, output_dir, numpy_dir, pytorch_dir) или (None, None, None, None) если файл не существует
    """
    config_path = get_config_path()
    
    if not config_path.exists():
        return None, None, None, None
    
    try:
        with open(config_path, 'r', encoding='utf-8') as f:
            config = json.load(f)
            base_dir = config.get('base_dir')
            output_dir = config.get('output_dir')
            numpy_dir = config.get('numpy_dir')
            pytorch_dir = config.get('pytorch_dir')
            # Проверка существования директорий
            if base_dir and not Path(base_dir).exists():
                base_dir = None
            if numpy_dir and not Path(numpy_dir).exists():
                numpy_dir = None
            if pytorch_dir and not Path(pytorch_dir).exists():
                pytorch_dir = None
            return base_dir, output_dir, numpy_dir, pytorch_dir
    except (json.JSONDecodeError, IOError) as e:
        print(f"⚠️  Ошибка при загрузке настроек: {e}")
        return None, None, None, None


def save_settings(base_dir: Optional[str] = None, output_dir: Optional[str] = None,
                   numpy_dir: Optional[str] = None, pytorch_dir: Optional[str] = None) -> bool:
    """
    Сохранение настроек в файл конфигурации
    
    Параметры:
    - base_dir: базовая директория (None для сохранения без изменения)
    - output_dir: директория для отчетов (None для сохранения без изменения)
    - numpy_dir: путь к папке с numpy реализациями (None для сохранения без изменения)
    - pytorch_dir: путь к папке с pytorch реализациями (None для сохранения без изменения)
    
    Возвращает:
    - True если успешно сохранено, False в случае ошибки
    """
    config_path = get_config_path()
    
    config = {}
    
    try:
        # Загружаем существующие настройки
        if config_path.exists():
            try:
                with open(config_path, 'r', encoding='utf-8') as f:
                    config = json.load(f)
            except json.JSONDecodeError:
                pass
        
        # Обновляем только переданные параметры
        if base_dir is not None:
            config['base_dir'] = base_dir
        if output_dir is not None:
            config['output_dir'] = output_dir
        if numpy_dir is not None:
            config['numpy_dir'] = numpy_dir
        if pytorch_dir is not None:
            config['pytorch_dir'] = pytorch_dir
        
        # Сохраняем обновленные настройки
        with open(config_path, 'w', encoding='utf-8') as f:
            json.dump(config, f, indent=2, ensure_ascii=False)
        
        return True
    except IOError as e:
        print(f"❌ Ошибка при сохранении настроек: {e}")
        return False


def interactive_mode():
    """Интерактивный режим работы программы"""
    # Загрузка сохраненных настроек
    base_dir, output_dir, numpy_dir, pytorch_dir = load_settings()
    
    print(f"\n💾 Настройки загружены из: {get_config_path()}")
    if base_dir or output_dir or numpy_dir or pytorch_dir:
        print("   (Используйте опцию 4 для просмотра)")
    
    while True:
        print_menu()
        choice = get_user_choice("Ваш выбор: ", ['1', '2', '3', '4', '5'])
        
        if choice is None:
            break
        
        if choice == '1':
            run_single_benchmark_interactive(base_dir, output_dir, numpy_dir, pytorch_dir)
        
        elif choice == '2':
            run_all_benchmarks_interactive(base_dir, output_dir, numpy_dir, pytorch_dir)
        
        elif choice == '3':
            new_base_dir, new_output_dir, new_numpy_dir, new_pytorch_dir = configure_settings()
            if new_base_dir is not None:
                base_dir = new_base_dir
                save_settings(base_dir=base_dir)
            if new_output_dir is not None:
                output_dir = new_output_dir
                save_settings(output_dir=output_dir)
            if new_numpy_dir is not None:
                numpy_dir = new_numpy_dir
                save_settings(numpy_dir=numpy_dir)
            if new_pytorch_dir is not None:
                pytorch_dir = new_pytorch_dir
                save_settings(pytorch_dir=pytorch_dir)
        
        elif choice == '4':
            show_settings(base_dir, output_dir, numpy_dir, pytorch_dir)
            print(f"\n💾 Файл конфигурации: {get_config_path()}")
        
        elif choice == '5':
            print("\n👋 До свидания!")
            break


def main():
    """Главная функция для запуска бенчмарка"""
    import argparse
    
    parser = argparse.ArgumentParser(
        description='Сравнение производительности и точности numpy и PyTorch реализаций'
    )
    parser.add_argument(
        'lab_number',
        type=int,
        nargs='?',
        choices=list(range(1, 11)) + [0],
        default=None,
        help='Номер лабораторной работы (1-10) или 0 для всех'
    )
    parser.add_argument(
        '--base-dir',
        type=str,
        default=None,
        help='Базовая директория проекта (по умолчанию директория скрипта)'
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        default=None,
        help='Директория для сохранения отчетов (по умолчанию базовая директория)'
    )
    parser.add_argument(
        '--interactive',
        '-i',
        action='store_true',
        help='Запустить в интерактивном режиме'
    )
    
    args = parser.parse_args()
    
    # Интерактивный режим
    if args.interactive or args.lab_number is None:
        interactive_mode()
        return
    
    # Запуск всех лабораторных работ или одной
    if args.lab_number == 0:
        all_results = run_all_benchmarks(args.base_dir, args.output_dir)
        
        # Вывод краткого резюме
        print(f"\n{'='*80}")
        print("КРАТКОЕ РЕЗЮМЕ ПО ВСЕМ ЛАБОРАТОРНЫМ РАБОТАМ")
        print(f"{'='*80}")
        
        successful = sum(1 for r in all_results.values() 
                       if r.get('numpy', {}).get('success') and r.get('pytorch', {}).get('success'))
        print(f"Успешно выполнено: {successful}/10")
        
    else:
        # Создание бенчмарка для одной лабораторной работы
        benchmark = BenchmarkRunner(args.lab_number, args.base_dir)
        
        # Запуск бенчмарка
        results = benchmark.run_benchmark()
        
        # Генерация отчетов
        if benchmark.results['numpy'].get('success') and benchmark.results['pytorch'].get('success'):
            benchmark.generate_report(args.output_dir)
            benchmark.save_comparison_table(args.output_dir)
            
            # Вывод краткого резюме
            print(f"\n{'='*80}")
            print("КРАТКОЕ РЕЗЮМЕ")
            print(f"{'='*80}")
            
            if 'comparison' in results and 'performance' in results['comparison']:
                perf = results['comparison']['performance']
                print(f"Время выполнения:")
                print(f"  NumPy:   {perf.get('numpy_time_ms', 0):.4f} мс")
                print(f"  PyTorch: {perf.get('pytorch_time_ms', 0):.4f} мс")
                if perf.get('speedup'):
                    speedup = perf['speedup']
                    if speedup > 1:
                        print(f"  PyTorch быстрее в {speedup:.4f} раз")
                    else:
                        print(f"  NumPy быстрее в {1/speedup:.4f} раз")
            
            if 'comparison' in results and 'validation' in results['comparison']:
                validation = results['comparison']['validation']
                print(f"\nВалидация:")
                print(f"  Обе реализации валидны: {'✅ Да' if validation.get('both_valid', False) else '❌ Нет'}")
                
                # Вывод информации о точности
                accuracy = results['comparison'].get('accuracy', {})
                if accuracy:
                    print(f"\nТочность (совпадающие переменные):")
                    close_count = sum(1 for v in accuracy.values() 
                                    if isinstance(v, dict) and v.get('is_close', False))
                    total_count = len([v for v in accuracy.values() if isinstance(v, dict) and 'is_close' in v])
                    if total_count > 0:
                        print(f"  Совпадают: {close_count}/{total_count}")
    
    print(f"\n{'='*80}")
    print("БЕНЧМАРК ЗАВЕРШЕН")
    print(f"{'='*80}\n")


if __name__ == '__main__':
    main()
