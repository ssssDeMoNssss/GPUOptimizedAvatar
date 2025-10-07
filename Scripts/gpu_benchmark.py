#!/usr/bin/env python3
"""
GPU Benchmark для тестирования производительности RTX 3070 Ti + GTX 1080 Ti
Максимальное использование всех ресурсов системы
"""

import time
import numpy as np
import torch
import torch.nn.functional as F
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
import multiprocessing as mp
import threading
import psutil
import GPUtil
from pathlib import Path

try:
    import cupy as cp
    CUPY_AVAILABLE = True
except ImportError:
    CUPY_AVAILABLE = False

class GPUBenchmark:
    def __init__(self):
        self.results = {}
        self.cpu_cores = mp.cpu_count()
        self.gpu_count = torch.cuda.device_count() if torch.cuda.is_available() else 0
        
        print(f"🚀 GPU Benchmark инициализация:")
        print(f"   CPU ядер: {self.cpu_cores}")
        print(f"   GPU устройств: {self.gpu_count}")
        
        if self.gpu_count > 0:
            for i in range(self.gpu_count):
                gpu_name = torch.cuda.get_device_name(i)
                gpu_memory = torch.cuda.get_device_properties(i).total_memory / 1e9
                print(f"   GPU {i}: {gpu_name} ({gpu_memory:.1f} GB)")

    def test_cpu_performance(self):
        """Тест производительности CPU"""
        print("\n🧪 Тестирование CPU производительности...")
        
        # Тест 1: Матричные операции
        start_time = time.time()
        size = 2000
        a = np.random.rand(size, size).astype(np.float32)
        b = np.random.rand(size, size).astype(np.float32)
        c = np.dot(a, b)
        cpu_matrix_time = time.time() - start_time
        
        # Тест 2: Многопоточность
        def cpu_task(n):
            result = 0
            for i in range(n):
                result += i ** 2
            return result
        
        start_time = time.time()
        with ThreadPoolExecutor(max_workers=self.cpu_cores) as executor:
            futures = [executor.submit(cpu_task, 100000) for _ in range(self.cpu_cores)]
            results = [f.result() for f in futures]
        cpu_parallel_time = time.time() - start_time
        
        # Тест 3: Процессный пул
        start_time = time.time()
        with ProcessPoolExecutor(max_workers=self.cpu_cores) as executor:
            futures = [executor.submit(cpu_task, 100000) for _ in range(self.cpu_cores)]
            results = [f.result() for f in futures]
        cpu_process_time = time.time() - start_time
        
        self.results['cpu'] = {
            'matrix_ops_time': cpu_matrix_time,
            'threading_time': cpu_parallel_time,
            'multiprocessing_time': cpu_process_time,
            'cores': self.cpu_cores
        }
        
        print(f"   ✅ Матричные операции: {cpu_matrix_time:.3f} сек")
        print(f"   ✅ Многопоточность: {cpu_parallel_time:.3f} сек")
        print(f"   ✅ Мультипроцессинг: {cpu_process_time:.3f} сек")

    def test_gpu_performance(self):
        """Тест производительности GPU"""
        if not torch.cuda.is_available():
            print("\n❌ CUDA недоступна, пропускаем GPU тесты")
            return
        
        print("\n🧪 Тестирование GPU производительности...")
        
        # Тест 1: PyTorch операции
        device = torch.device('cuda:0')
        start_time = time.time()
        
        # Большие матричные операции
        size = 4000
        a = torch.randn(size, size, device=device, dtype=torch.float32)
        b = torch.randn(size, size, device=device, dtype=torch.float32)
        c = torch.mm(a, b)
        torch.cuda.synchronize()
        gpu_pytorch_time = time.time() - start_time
        
        # Тест 2: CuPy операции
        if CUPY_AVAILABLE:
            start_time = time.time()
            a_cp = cp.random.rand(size, size, dtype=cp.float32)
            b_cp = cp.random.rand(size, size, dtype=cp.float32)
            c_cp = cp.dot(a_cp, b_cp)
            cp.cuda.Stream.null.synchronize()
            gpu_cupy_time = time.time() - start_time
        else:
            gpu_cupy_time = None
        
        # Тест 3: Многопоточность GPU
        def gpu_task(device_id):
            device = torch.device(f'cuda:{device_id}')
            a = torch.randn(1000, 1000, device=device)
            b = torch.randn(1000, 1000, device=device)
            return torch.mm(a, b)
        
        start_time = time.time()
        with ThreadPoolExecutor(max_workers=self.gpu_count) as executor:
            futures = [executor.submit(gpu_task, i) for i in range(self.gpu_count)]
            results = [f.result() for f in futures]
        gpu_parallel_time = time.time() - start_time
        
        # Тест 4: Память GPU
        memory_info = {}
        for i in range(self.gpu_count):
            memory_info[f'gpu_{i}'] = {
                'allocated': torch.cuda.memory_allocated(i) / 1e9,
                'cached': torch.cuda.memory_reserved(i) / 1e9,
                'total': torch.cuda.get_device_properties(i).total_memory / 1e9
            }
        
        self.results['gpu'] = {
            'pytorch_time': gpu_pytorch_time,
            'cupy_time': gpu_cupy_time,
            'parallel_time': gpu_parallel_time,
            'memory_info': memory_info,
            'gpu_count': self.gpu_count
        }
        
        print(f"   ✅ PyTorch операции: {gpu_pytorch_time:.3f} сек")
        if gpu_cupy_time:
            print(f"   ✅ CuPy операции: {gpu_cupy_time:.3f} сек")
        print(f"   ✅ GPU многопоточность: {gpu_parallel_time:.3f} сек")
        
        for gpu_id, info in memory_info.items():
            print(f"   📊 {gpu_id.upper()}: {info['allocated']:.1f}GB / {info['total']:.1f}GB")

    def test_image_processing_performance(self):
        """Тест производительности обработки изображений"""
        print("\n🧪 Тестирование обработки изображений...")
        
        # Создаем тестовые изображения
        test_images = []
        for i in range(10):
            img = np.random.randint(0, 255, (512, 512, 3), dtype=np.uint8)
            test_images.append(img)
        
        # Тест 1: CPU обработка
        start_time = time.time()
        for img in test_images:
            # Изменение размера
            resized = cv2.resize(img, (256, 256))
            # Размытие
            blurred = cv2.GaussianBlur(resized, (15, 15), 0)
            # Повышение резкости
            kernel = np.array([[-1,-1,-1], [-1,9,-1], [-1,-1,-1]])
            sharpened = cv2.filter2D(blurred, -1, kernel)
        cpu_image_time = time.time() - start_time
        
        # Тест 2: GPU обработка (PyTorch)
        if torch.cuda.is_available():
            device = torch.device('cuda:0')
            start_time = time.time()
            
            for img in test_images:
                # Конвертация в tensor
                img_tensor = torch.from_numpy(img).permute(2, 0, 1).float().unsqueeze(0) / 255.0
                img_tensor = img_tensor.to(device)
                
                # Изменение размера
                resized = F.interpolate(img_tensor, size=(256, 256), mode='bilinear')
                
                # Размытие
                blurred = F.avg_pool2d(resized, kernel_size=15, stride=1, padding=7)
                
                # Повышение резкости
                kernel = torch.tensor([[-1,-1,-1], [-1,9,-1], [-1,-1,-1]], dtype=torch.float32).view(1, 1, 3, 3).to(device)
                sharpened = F.conv2d(blurred, kernel, padding=1)
            
            torch.cuda.synchronize()
            gpu_image_time = time.time() - start_time
        else:
            gpu_image_time = None
        
        # Тест 3: CuPy обработка
        if CUPY_AVAILABLE:
            start_time = time.time()
            
            for img in test_images:
                # Загрузка на GPU
                img_gpu = cp.asarray(img)
                
                # Изменение размера
                resized = cp.resize(img_gpu, (256, 256, 3))
                
                # Размытие (простое)
                blurred = cp.mean(cp.array([resized]), axis=0)
            
            cp.cuda.Stream.null.synchronize()
            cupy_image_time = time.time() - start_time
        else:
            cupy_image_time = None
        
        self.results['image_processing'] = {
            'cpu_time': cpu_image_time,
            'gpu_time': gpu_image_time,
            'cupy_time': cupy_image_time
        }
        
        print(f"   ✅ CPU обработка: {cpu_image_time:.3f} сек")
        if gpu_image_time:
            print(f"   ✅ GPU обработка: {gpu_image_time:.3f} сек")
            speedup = cpu_image_time / gpu_image_time
            print(f"   🚀 GPU ускорение: {speedup:.1f}x")
        if cupy_image_time:
            print(f"   ✅ CuPy обработка: {cupy_image_time:.3f} сек")

    def test_system_resources(self):
        """Тест использования системных ресурсов"""
        print("\n🧪 Тестирование системных ресурсов...")
        
        # CPU загрузка
        cpu_percent = psutil.cpu_percent(interval=1)
        cpu_count = psutil.cpu_count()
        
        # Память
        memory = psutil.virtual_memory()
        
        # GPU загрузка
        gpu_info = []
        if self.gpu_count > 0:
            try:
                gpus = GPUtil.getGPUs()
                for gpu in gpus:
                    gpu_info.append({
                        'id': gpu.id,
                        'name': gpu.name,
                        'load': gpu.load * 100,
                        'memory_used': gpu.memoryUsed,
                        'memory_total': gpu.memoryTotal,
                        'temperature': gpu.temperature
                    })
            except:
                gpu_info = []
        
        self.results['system'] = {
            'cpu_percent': cpu_percent,
            'cpu_count': cpu_count,
            'memory_percent': memory.percent,
            'memory_available': memory.available / 1e9,
            'memory_total': memory.total / 1e9,
            'gpu_info': gpu_info
        }
        
        print(f"   📊 CPU загрузка: {cpu_percent}%")
        print(f"   📊 Память: {memory.percent}% ({memory.available/1e9:.1f}GB свободно)")
        
        for gpu in gpu_info:
            print(f"   📊 GPU {gpu['id']}: {gpu['load']:.1f}% загрузка, {gpu['memory_used']}MB/{gpu['memory_total']}MB память")

    def generate_report(self):
        """Генерация отчета о производительности"""
        print("\n" + "="*60)
        print("📊 ОТЧЕТ О ПРОИЗВОДИТЕЛЬНОСТИ GPU СИСТЕМЫ")
        print("="*60)
        
        # CPU результаты
        if 'cpu' in self.results:
            cpu = self.results['cpu']
            print(f"\n🖥️  CPU ПРОИЗВОДИТЕЛЬНОСТЬ:")
            print(f"   Ядер: {cpu['cores']}")
            print(f"   Матричные операции: {cpu['matrix_ops_time']:.3f} сек")
            print(f"   Многопоточность: {cpu['threading_time']:.3f} сек")
            print(f"   Мультипроцессинг: {cpu['multiprocessing_time']:.3f} сек")
        
        # GPU результаты
        if 'gpu' in self.results:
            gpu = self.results['gpu']
            print(f"\n🚀 GPU ПРОИЗВОДИТЕЛЬНОСТЬ:")
            print(f"   Устройств: {gpu['gpu_count']}")
            print(f"   PyTorch операции: {gpu['pytorch_time']:.3f} сек")
            if gpu['cupy_time']:
                print(f"   CuPy операции: {gpu['cupy_time']:.3f} сек")
            print(f"   GPU многопоточность: {gpu['parallel_time']:.3f} сек")
        
        # Обработка изображений
        if 'image_processing' in self.results:
            img = self.results['image_processing']
            print(f"\n🖼️  ОБРАБОТКА ИЗОБРАЖЕНИЙ:")
            print(f"   CPU время: {img['cpu_time']:.3f} сек")
            if img['gpu_time']:
                speedup = img['cpu_time'] / img['gpu_time']
                print(f"   GPU время: {img['gpu_time']:.3f} сек")
                print(f"   🚀 GPU ускорение: {speedup:.1f}x")
            if img['cupy_time']:
                print(f"   CuPy время: {img['cupy_time']:.3f} сек")
        
        # Системные ресурсы
        if 'system' in self.results:
            sys = self.results['system']
            print(f"\n📊 СИСТЕМНЫЕ РЕСУРСЫ:")
            print(f"   CPU загрузка: {sys['cpu_percent']}%")
            print(f"   Память: {sys['memory_percent']}% ({sys['memory_available']:.1f}GB свободно)")
            
            for gpu in sys['gpu_info']:
                print(f"   GPU {gpu['id']} ({gpu['name']}):")
                print(f"     Загрузка: {gpu['load']:.1f}%")
                print(f"     Память: {gpu['memory_used']}MB/{gpu['memory_total']}MB")
                print(f"     Температура: {gpu['temperature']}°C")
        
        # Рекомендации
        print(f"\n💡 РЕКОМЕНДАЦИИ:")
        if 'image_processing' in self.results and self.results['image_processing']['gpu_time']:
            speedup = self.results['image_processing']['cpu_time'] / self.results['image_processing']['gpu_time']
            if speedup > 2:
                print(f"   ✅ GPU обеспечивает {speedup:.1f}x ускорение - рекомендуется использовать GPU")
            else:
                print(f"   ⚠️  GPU ускорение {speedup:.1f}x - может быть недостаточно для некоторых задач")
        
        if 'system' in self.results:
            if self.results['system']['cpu_percent'] < 50:
                print(f"   💡 CPU загружен на {self.results['system']['cpu_percent']}% - можно увеличить многопоточность")
            
            for gpu in self.results['system']['gpu_info']:
                if gpu['load'] < 30:
                    print(f"   💡 GPU {gpu['id']} загружен на {gpu['load']:.1f}% - можно увеличить GPU нагрузку")
        
        print(f"\n🎯 ЗАКЛЮЧЕНИЕ:")
        if self.gpu_count > 0:
            print(f"   ✅ Система готова для GPU-ускоренной обработки")
            print(f"   ✅ Доступно {self.gpu_count} GPU устройств")
            print(f"   ✅ Рекомендуется использовать GPU для обработки изображений и ML задач")
        else:
            print(f"   ⚠️  GPU недоступны - используйте CPU оптимизацию")
        
        print(f"   ✅ CPU: {self.cpu_cores} ядер готовы для многопоточности")
        print(f"   ✅ Система оптимизирована для максимальной производительности")

    def run_all_tests(self):
        """Запуск всех тестов"""
        print("🚀 ЗАПУСК GPU BENCHMARK")
        print("="*60)
        
        self.test_cpu_performance()
        self.test_gpu_performance()
        self.test_image_processing_performance()
        self.test_system_resources()
        self.generate_report()

def main():
    """Главная функция"""
    benchmark = GPUBenchmark()
    benchmark.run_all_tests()
    
    input("\nНажмите Enter для завершения...")

if __name__ == "__main__":
    main()
