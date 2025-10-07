#!/usr/bin/env python3
"""
Быстрый тест GPU и CUDA
"""

def test_cuda():
    try:
        import torch
        print(f"PyTorch версия: {torch.__version__}")
        print(f"CUDA доступна: {torch.cuda.is_available()}")
        
        if torch.cuda.is_available():
            print(f"Количество GPU: {torch.cuda.device_count()}")
            for i in range(torch.cuda.device_count()):
                gpu_name = torch.cuda.get_device_name(i)
                gpu_memory = torch.cuda.get_device_properties(i).total_memory / 1e9
                print(f"GPU {i}: {gpu_name} ({gpu_memory:.1f} GB)")
                
            # Тест простых вычислений на GPU
            x = torch.rand(1000, 1000).cuda()
            y = torch.rand(1000, 1000).cuda()
            z = torch.mm(x, y)
            print("✅ GPU тест матричных операций прошел успешно!")
        else:
            print("❌ CUDA недоступна - используется только CPU")
            
    except Exception as e:
        print(f"❌ Ошибка: {e}")

def test_opencv():
    try:
        import cv2
        print(f"OpenCV версия: {cv2.__version__}")
        
        # Проверяем поддержку CUDA в OpenCV
        if hasattr(cv2, 'cuda') and cv2.cuda.getCudaEnabledDeviceCount() > 0:
            print(f"OpenCV CUDA devices: {cv2.cuda.getCudaEnabledDeviceCount()}")
        else:
            print("OpenCV без поддержки CUDA")
            
    except Exception as e:
        print(f"❌ OpenCV ошибка: {e}")

if __name__ == "__main__":
    print("🧪 ТЕСТ GPU И CUDA")
    print("=" * 40)
    test_cuda()
    print("\n" + "=" * 40)
    test_opencv()
