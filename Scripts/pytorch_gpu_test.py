#!/usr/bin/env python3
"""
PyTorch GPU тест для проверки производительности RTX 3070 Ti + GTX 1080 Ti
"""

import time
import numpy as np
import torch
import torch.nn.functional as F
import threading
import multiprocessing as mp
from concurrent.futures import ThreadPoolExecutor
import psutil
import cv2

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
    """Тест GPU производительности с PyTorch"""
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
    
    # Тест 1: PyTorch операции на основной GPU
    device = torch.device('cuda:0')
    start_time = time.time()
    
    size = 4000
    a = torch.randn(size, size, device=device, dtype=torch.float32)
    b = torch.randn(size, size, device=device, dtype=torch.float32)
    c = torch.mm(a, b)
    torch.cuda.synchronize()
    gpu_pytorch_time = time.time() - start_time
    
    # Тест 2: Многопоточность GPU
    start_time = time.time()
    with ThreadPoolExecutor(max_workers=gpu_count) as executor:
        futures = [executor.submit(gpu_task, i) for i in range(gpu_count)]
        results = [f.result() for f in futures]
    gpu_parallel_time = time.time() - start_time
    
    # Тест 3: Память GPU
    memory_info = {}
    for i in range(gpu_count):
        memory_info[f'gpu_{i}'] = {
            'allocated': torch.cuda.memory_allocated(i) / 1e9,
            'cached': torch.cuda.memory_reserved(i) / 1e9,
            'total': torch.cuda.get_device_properties(i).total_memory / 1e9
        }
    
    print(f"   ✅ PyTorch операции: {gpu_pytorch_time:.3f} сек")
    print(f"   ✅ GPU многопоточность: {gpu_parallel_time:.3f} сек")
    
    for gpu_id, info in memory_info.items():
        print(f"   📊 {gpu_id.upper()}: {info['allocated']:.1f}GB / {info['total']:.1f}GB")
    
    return {
        'pytorch_time': gpu_pytorch_time,
        'parallel_time': gpu_parallel_time,
        'gpu_count': gpu_count,
        'memory_info': memory_info
    }

def test_image_processing():
    """Тест обработки изображений CPU vs GPU"""
    print("\n🧪 Тестирование обработки изображений...")
    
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
            # Применяем kernel к каждому каналу отдельно
            sharpened = torch.zeros_like(blurred)
            for c in range(blurred.shape[1]):
                sharpened[:, c:c+1] = F.conv2d(blurred[:, c:c+1], kernel, padding=1)
        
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

def test_parallel_processing():
    """Тест параллельной обработки"""
    print("\n🧪 Тестирование параллельной обработки...")
    
    def process_image_batch(images, device_id=None):
        """Обработка батча изображений"""
        if device_id is not None and torch.cuda.is_available():
            device = torch.device(f'cuda:{device_id}')
            results = []
            for img in images:
                img_tensor = torch.from_numpy(img).permute(2, 0, 1).float().unsqueeze(0) / 255.0
                img_tensor = img_tensor.to(device)
                resized = F.interpolate(img_tensor, size=(256, 256), mode='bilinear')
                results.append(resized.cpu().numpy())
            return results
        else:
            results = []
            for img in images:
                resized = cv2.resize(img, (256, 256))
                results.append(resized)
            return results
    
    # Создаем тестовые данные
    batch_size = 4
    test_images = [np.random.randint(0, 255, (512, 512, 3), dtype=np.uint8) for _ in range(batch_size * 4)]
    
    # Тест 1: Последовательная обработка
    start_time = time.time()
    for i in range(0, len(test_images), batch_size):
        batch = test_images[i:i+batch_size]
        process_image_batch(batch)
    sequential_time = time.time() - start_time
    
    # Тест 2: Параллельная обработка CPU
    start_time = time.time()
    with ThreadPoolExecutor(max_workers=4) as executor:
        futures = []
        for i in range(0, len(test_images), batch_size):
            batch = test_images[i:i+batch_size]
            future = executor.submit(process_image_batch, batch)
            futures.append(future)
        results = [f.result() for f in futures]
    parallel_cpu_time = time.time() - start_time
    
    # Тест 3: Параллельная обработка GPU
    parallel_gpu_time = None
    if torch.cuda.is_available() and torch.cuda.device_count() > 1:
        start_time = time.time()
        with ThreadPoolExecutor(max_workers=torch.cuda.device_count()) as executor:
            futures = []
            for i in range(0, len(test_images), batch_size):
                batch = test_images[i:i+batch_size]
                device_id = i // batch_size % torch.cuda.device_count()
                future = executor.submit(process_image_batch, batch, device_id)
                futures.append(future)
            results = [f.result() for f in futures]
        parallel_gpu_time = time.time() - start_time
    
    print(f"   ✅ Последовательная: {sequential_time:.3f} сек")
    print(f"   ✅ Параллельная CPU: {parallel_cpu_time:.3f} сек")
    if parallel_gpu_time:
        print(f"   ✅ Параллельная GPU: {parallel_gpu_time:.3f} сек")
        gpu_speedup = sequential_time / parallel_gpu_time
        print(f"   🚀 GPU ускорение: {gpu_speedup:.1f}x")
    
    return {
        'sequential_time': sequential_time,
        'parallel_cpu_time': parallel_cpu_time,
        'parallel_gpu_time': parallel_gpu_time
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
    print("🚀 PYTORCH GPU ПРОИЗВОДИТЕЛЬНОСТЬ")
    print("="*60)
    
    # Запускаем все тесты
    cpu_results = test_cpu_performance()
    gpu_results = test_gpu_performance()
    image_results = test_image_processing()
    parallel_results = test_parallel_processing()
    system_results = test_system_resources()
    
    # Итоговый отчет
    print("\n" + "="*60)
    print("📊 ИТОГОВЫЙ ОТЧЕТ ПРОИЗВОДИТЕЛЬНОСТИ")
    print("="*60)
    
    if cpu_results:
        print(f"\n🖥️  CPU ПРОИЗВОДИТЕЛЬНОСТЬ:")
        print(f"   Ядер: {cpu_results['cores']}")
        print(f"   Загрузка: {system_results['cpu_percent']}%")
        print(f"   Матричные операции: {cpu_results['matrix_ops_time']:.3f} сек")
        print(f"   Многопоточность: {cpu_results['threading_time']:.3f} сек")
    
    if gpu_results:
        print(f"\n🚀 GPU ПРОИЗВОДИТЕЛЬНОСТЬ:")
        print(f"   Устройств: {gpu_results['gpu_count']}")
        print(f"   PyTorch операции: {gpu_results['pytorch_time']:.3f} сек")
        print(f"   GPU многопоточность: {gpu_results['parallel_time']:.3f} сек")
        
        for gpu_id, info in gpu_results['memory_info'].items():
            print(f"   {gpu_id.upper()}: {info['allocated']:.1f}GB / {info['total']:.1f}GB")
    
    if image_results and image_results['gpu_time']:
        speedup = image_results['cpu_time'] / image_results['gpu_time']
        print(f"\n🖼️  ОБРАБОТКА ИЗОБРАЖЕНИЙ:")
        print(f"   CPU: {image_results['cpu_time']:.3f} сек")
        print(f"   GPU: {image_results['gpu_time']:.3f} сек")
        print(f"   🚀 Ускорение: {speedup:.1f}x")
    
    if parallel_results:
        print(f"\n⚡ ПАРАЛЛЕЛЬНАЯ ОБРАБОТКА:")
        print(f"   Последовательная: {parallel_results['sequential_time']:.3f} сек")
        print(f"   Параллельная CPU: {parallel_results['parallel_cpu_time']:.3f} сек")
        if parallel_results['parallel_gpu_time']:
            gpu_speedup = parallel_results['sequential_time'] / parallel_results['parallel_gpu_time']
            print(f"   Параллельная GPU: {parallel_results['parallel_gpu_time']:.3f} сек")
            print(f"   🚀 GPU ускорение: {gpu_speedup:.1f}x")
    
    print(f"\n💾 СИСТЕМНЫЕ РЕСУРСЫ:")
    print(f"   Память: {system_results['memory_available']:.1f}GB свободно")
    
    print(f"\n🎯 РЕКОМЕНДАЦИИ:")
    if gpu_results and image_results and image_results['gpu_time']:
        speedup = image_results['cpu_time'] / image_results['gpu_time']
        if speedup > 2:
            print(f"   ✅ GPU обеспечивает {speedup:.1f}x ускорение - используйте GPU!")
        else:
            print(f"   ⚠️  GPU ускорение {speedup:.1f}x - может быть недостаточно")
    
    if system_results['cpu_percent'] < 50:
        print(f"   💡 CPU загружен на {system_results['cpu_percent']}% - можно увеличить многопоточность")
    
    if gpu_results and gpu_results['gpu_count'] > 1:
        print(f"   💡 Доступно {gpu_results['gpu_count']} GPU - используйте многопоточность GPU")
    
    print(f"\n✅ СИСТЕМА ГОТОВА ДЛЯ МАКСИМАЛЬНОЙ ПРОИЗВОДИТЕЛЬНОСТИ!")
    print(f"   🖥️  CPU: {cpu_results['cores'] if cpu_results else 0} ядер")
    print(f"   🚀 GPU: {gpu_results['gpu_count'] if gpu_results else 0} устройств")
    print(f"   💾 RAM: {system_results['memory_available']:.1f}GB свободно")

if __name__ == "__main__":
    main()
