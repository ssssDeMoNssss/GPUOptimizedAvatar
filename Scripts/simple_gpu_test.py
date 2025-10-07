#!/usr/bin/env python3
"""
Упрощенный GPU тест для проверки производительности
"""

import time
import numpy as np
import torch
import torch.nn.functional as F
import threading
import multiprocessing as mp
from concurrent.futures import ThreadPoolExecutor
import psutil

try:
    import cupy as cp
    CUPY_AVAILABLE = True
except ImportError:
    CUPY_AVAILABLE = False

def cpu_task(n):
    """Простая CPU задача"""
    result = 0
    for i in range(n):
        result += i ** 2
    return result

def gpu_task(device_id):
    """Простая GPU задача"""
    device = torch.device(f'cuda:{device_id}')
    a = torch.randn(1000, 1000, device=device)
    b = torch.randn(1000, 1000, device=device)
    return torch.mm(a, b)

def test_cpu_performance():
    """Тест CPU производительности"""
    print("🧪 Тестирование CPU производительности...")
    
    # Тест 1: Матричные операции
    start_time = time.time()
    size = 2000
    a = np.random.rand(size, size).astype(np.float32)
    b = np.random.rand(size, size).astype(np.float32)
    c = np.dot(a, b)
    cpu_matrix_time = time.time() - start_time
    
    # Тест 2: Многопоточность
    cpu_cores = mp.cpu_count()
    start_time = time.time()
    with ThreadPoolExecutor(max_workers=cpu_cores) as executor:
        futures = [executor.submit(cpu_task, 100000) for _ in range(cpu_cores)]
        results = [f.result() for f in futures]
    cpu_parallel_time = time.time() - start_time
    
    print(f"   ✅ Матричные операции: {cpu_matrix_time:.3f} сек")
    print(f"   ✅ Многопоточность ({cpu_cores} потоков): {cpu_parallel_time:.3f} сек")
    
    return {
        'matrix_ops_time': cpu_matrix_time,
        'threading_time': cpu_parallel_time,
        'cores': cpu_cores
    }

def test_gpu_performance():
    """Тест GPU производительности"""
    if not torch.cuda.is_available():
        print("❌ CUDA недоступна, пропускаем GPU тесты")
        return None
    
    print("\n🧪 Тестирование GPU производительности...")
    
    gpu_count = torch.cuda.device_count()
    print(f"   GPU устройств: {gpu_count}")
    
    for i in range(gpu_count):
        gpu_name = torch.cuda.get_device_name(i)
        gpu_memory = torch.cuda.get_device_properties(i).total_memory / 1e9
        print(f"   GPU {i}: {gpu_name} ({gpu_memory:.1f} GB)")
    
    # Тест 1: PyTorch операции
    device = torch.device('cuda:0')
    start_time = time.time()
    
    size = 4000
    a = torch.randn(size, size, device=device, dtype=torch.float32)
    b = torch.randn(size, size, device=device, dtype=torch.float32)
    c = torch.mm(a, b)
    torch.cuda.synchronize()
    gpu_pytorch_time = time.time() - start_time
    
    # Тест 2: CuPy операции
    gpu_cupy_time = None
    if CUPY_AVAILABLE:
        start_time = time.time()
        a_cp = cp.random.rand(size, size, dtype=cp.float32)
        b_cp = cp.random.rand(size, size, dtype=cp.float32)
        c_cp = cp.dot(a_cp, b_cp)
        cp.cuda.Stream.null.synchronize()
        gpu_cupy_time = time.time() - start_time
    
    # Тест 3: Многопоточность GPU
    start_time = time.time()
    with ThreadPoolExecutor(max_workers=gpu_count) as executor:
        futures = [executor.submit(gpu_task, i) for i in range(gpu_count)]
        results = [f.result() for f in futures]
    gpu_parallel_time = time.time() - start_time
    
    print(f"   ✅ PyTorch операции: {gpu_pytorch_time:.3f} сек")
    if gpu_cupy_time:
        print(f"   ✅ CuPy операции: {gpu_cupy_time:.3f} сек")
    print(f"   ✅ GPU многопоточность: {gpu_parallel_time:.3f} сек")
    
    return {
        'pytorch_time': gpu_pytorch_time,
        'cupy_time': gpu_cupy_time,
        'parallel_time': gpu_parallel_time,
        'gpu_count': gpu_count
    }

def test_image_processing():
    """Тест обработки изображений"""
    print("\n🧪 Тестирование обработки изображений...")
    
    import cv2
    
    # Создаем тестовые изображения
    test_images = []
    for i in range(5):
        img = np.random.randint(0, 255, (512, 512, 3), dtype=np.uint8)
        test_images.append(img)
    
    # Тест 1: CPU обработка
    start_time = time.time()
    for img in test_images:
        resized = cv2.resize(img, (256, 256))
        blurred = cv2.GaussianBlur(resized, (15, 15), 0)
        kernel = np.array([[-1,-1,-1], [-1,9,-1], [-1,-1,-1]])
        sharpened = cv2.filter2D(blurred, -1, kernel)
    cpu_image_time = time.time() - start_time
    
    # Тест 2: GPU обработка (PyTorch)
    gpu_image_time = None
    if torch.cuda.is_available():
        device = torch.device('cuda:0')
        start_time = time.time()
        
        for img in test_images:
            img_tensor = torch.from_numpy(img).permute(2, 0, 1).float().unsqueeze(0) / 255.0
            img_tensor = img_tensor.to(device)
            resized = F.interpolate(img_tensor, size=(256, 256), mode='bilinear')
            blurred = F.avg_pool2d(resized, kernel_size=15, stride=1, padding=7)
            kernel = torch.tensor([[-1,-1,-1], [-1,9,-1], [-1,-1,-1]], dtype=torch.float32).view(1, 1, 3, 3).to(device)
            sharpened = F.conv2d(blurred, kernel, padding=1)
        
        torch.cuda.synchronize()
        gpu_image_time = time.time() - start_time
    
    print(f"   ✅ CPU обработка: {cpu_image_time:.3f} сек")
    if gpu_image_time:
        speedup = cpu_image_time / gpu_image_time
        print(f"   ✅ GPU обработка: {gpu_image_time:.3f} сек")
        print(f"   🚀 GPU ускорение: {speedup:.1f}x")
    
    return {
        'cpu_time': cpu_image_time,
        'gpu_time': gpu_image_time
    }

def test_system_resources():
    """Тест системных ресурсов"""
    print("\n🧪 Тестирование системных ресурсов...")
    
    # CPU загрузка
    cpu_percent = psutil.cpu_percent(interval=1)
    cpu_count = psutil.cpu_count()
    
    # Память
    memory = psutil.virtual_memory()
    
    print(f"   📊 CPU загрузка: {cpu_percent}%")
    print(f"   📊 CPU ядер: {cpu_count}")
    print(f"   📊 Память: {memory.percent}% ({memory.available/1e9:.1f}GB свободно)")
    
    # GPU память
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            allocated = torch.cuda.memory_allocated(i) / 1e9
            cached = torch.cuda.memory_reserved(i) / 1e9
            total = torch.cuda.get_device_properties(i).total_memory / 1e9
            print(f"   📊 GPU {i}: {allocated:.1f}GB / {total:.1f}GB (кэш: {cached:.1f}GB)")
    
    return {
        'cpu_percent': cpu_percent,
        'cpu_count': cpu_count,
        'memory_percent': memory.percent,
        'memory_available': memory.available / 1e9
    }

def main():
    """Главная функция"""
    print("🚀 GPU ПРОИЗВОДИТЕЛЬНОСТЬ - БЫСТРЫЙ ТЕСТ")
    print("="*60)
    
    # Запускаем все тесты
    cpu_results = test_cpu_performance()
    gpu_results = test_gpu_performance()
    image_results = test_image_processing()
    system_results = test_system_resources()
    
    # Итоговый отчет
    print("\n" + "="*60)
    print("📊 ИТОГОВЫЙ ОТЧЕТ")
    print("="*60)
    
    if cpu_results:
        print(f"\n🖥️  CPU: {cpu_results['cores']} ядер, загрузка {system_results['cpu_percent']}%")
        print(f"   Матричные операции: {cpu_results['matrix_ops_time']:.3f} сек")
        print(f"   Многопоточность: {cpu_results['threading_time']:.3f} сек")
    
    if gpu_results:
        print(f"\n🚀 GPU: {gpu_results['gpu_count']} устройств")
        print(f"   PyTorch операции: {gpu_results['pytorch_time']:.3f} сек")
        if gpu_results['cupy_time']:
            print(f"   CuPy операции: {gpu_results['cupy_time']:.3f} сек")
    
    if image_results and image_results['gpu_time']:
        speedup = image_results['cpu_time'] / image_results['gpu_time']
        print(f"\n🖼️  ОБРАБОТКА ИЗОБРАЖЕНИЙ:")
        print(f"   CPU: {image_results['cpu_time']:.3f} сек")
        print(f"   GPU: {image_results['gpu_time']:.3f} сек")
        print(f"   🚀 Ускорение: {speedup:.1f}x")
    
    print(f"\n💾 ПАМЯТЬ: {system_results['memory_available']:.1f}GB свободно")
    
    print(f"\n🎯 РЕКОМЕНДАЦИИ:")
    if gpu_results and image_results and image_results['gpu_time']:
        speedup = image_results['cpu_time'] / image_results['gpu_time']
        if speedup > 2:
            print(f"   ✅ GPU обеспечивает {speedup:.1f}x ускорение - используйте GPU!")
        else:
            print(f"   ⚠️  GPU ускорение {speedup:.1f}x - может быть недостаточно")
    
    if system_results['cpu_percent'] < 50:
        print(f"   💡 CPU загружен на {system_results['cpu_percent']}% - можно увеличить многопоточность")
    
    print(f"   ✅ Система готова для максимальной производительности!")

if __name__ == "__main__":
    main()
