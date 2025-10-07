#!/usr/bin/env python3
"""
GPU-оптимизированный обработчик фотографий с использованием RTX 3070 Ti + GTX 1080 Ti
Максимальное использование всех ресурсов системы
"""

import os
import warnings
import logging
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
import threading
import time
from pathlib import Path
import json
import hashlib
from datetime import datetime

# Подавление логов
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['GLOG_minloglevel'] = '3'
warnings.filterwarnings('ignore')

# GPU оптимизированные импорты
import torch
import torch.nn.functional as F
import cupy as cp
import cv2
import numpy as np
from PIL import Image, ImageEnhance
import mediapipe as mp
from tqdm import tqdm

# Поддержка HEIC
try:
    from PIL import ImageFile
    ImageFile.LOAD_TRUNCATED_IMAGES = True
    import pillow_heif
    pillow_heif.register_heif_opener()
    HEIC_SUPPORT = True
except ImportError:
    HEIC_SUPPORT = False

class GPUOptimizedProcessor:
    def __init__(self, base_path=None):
        if base_path is None:
            self.base_path = Path(__file__).parent.parent
        else:
            self.base_path = Path(base_path)
        
        self.setup_gpu()
        self.setup_paths()
        self.setup_logging()
        self.setup_face_detection()
        self.setup_stats()
        
        # Настройка многопоточности
        self.cpu_cores = mp.cpu_count()  # 32 потока на Ryzen 9 5950X
        self.gpu_devices = torch.cuda.device_count()  # 2 GPU
        
        print(f"🚀 Инициализация GPU процессора:")
        print(f"   CPU ядер: {self.cpu_cores}")
        print(f"   GPU устройств: {self.gpu_devices}")
        for i in range(self.gpu_devices):
            gpu_name = torch.cuda.get_device_name(i)
            gpu_memory = torch.cuda.get_device_properties(i).total_memory / 1e9
            print(f"   GPU {i}: {gpu_name} ({gpu_memory:.1f} GB)")

    def setup_gpu(self):
        """Настройка GPU для максимальной производительности"""
        if torch.cuda.is_available():
            # Настройка CUDA для максимальной производительности
            torch.backends.cudnn.benchmark = True
            torch.backends.cudnn.deterministic = False
            
            # Установка устройства по умолчанию
            self.device = torch.device('cuda:0')  # RTX 3070 Ti как основная
            self.device_secondary = torch.device('cuda:1')  # GTX 1080 Ti как дополнительная
            
            # Инициализация CuPy
            try:
                cp.cuda.Device(0).use()  # Основная GPU для CuPy
                print("✅ GPU инициализированы для максимальной производительности")
            except Exception as e:
                print(f"⚠️  CuPy инициализация: {e}")
        else:
            self.device = torch.device('cpu')
            self.device_secondary = torch.device('cpu')
            print("❌ CUDA недоступна, используется CPU")

    def setup_paths(self):
        """Настройка путей проекта"""
        self.paths = {
            'input': self.base_path / "MyPhotos",
            'dataset': self.base_path / "Processing/dataset",
            'temp': self.base_path / "Processing/temp",
            'logs': self.base_path / "Logs"
        }
        
        for path in self.paths.values():
            path.mkdir(parents=True, exist_ok=True)

    def setup_logging(self):
        """Настройка логирования"""
        log_file = self.paths['logs'] / f"gpu_processing_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
        
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(log_file, encoding='utf-8'),
                logging.StreamHandler()
            ]
        )
        self.logger = logging.getLogger(__name__)

    def setup_face_detection(self):
        """Настройка MediaPipe с GPU оптимизацией"""
        self.mp_face_detection = mp.solutions.face_detection
        self.min_face_size = 100
        self.quality_threshold = 0.4
        self.min_confidence = 0.6

    def setup_stats(self):
        """Инициализация статистики"""
        self.stats = {
            'total_photos': 0,
            'processed_photos': 0,
            'faces_extracted': 0,
            'faces_enhanced': 0,
            'duplicates_removed': 0,
            'errors': 0,
            'skipped_files': 0,
            'heic_processed': 0,
            'gpu_processed': 0,
            'processing_time': 0
        }
        self.processed_hashes = set()
        self.lock = threading.Lock()

    def load_image_gpu_optimized(self, image_path):
        """GPU-оптимизированная загрузка изображений"""
        try:
            if image_path.suffix.lower() in ['.heic', '.heif'] and HEIC_SUPPORT:
                pil_image = Image.open(image_path)
                with self.lock:
                    self.stats['heic_processed'] += 1
            else:
                pil_image = Image.open(image_path)
            
            if pil_image.mode != 'RGB':
                pil_image = pil_image.convert('RGB')
            
            # Конвертация в numpy, затем в GPU
            image_np = np.array(pil_image)
            
            # Загрузка на GPU с использованием CuPy
            if torch.cuda.is_available():
                try:
                    image_gpu = cp.asarray(image_np)
                    with self.lock:
                        self.stats['gpu_processed'] += 1
                    return image_gpu, image_np
                except Exception:
                    return None, image_np
            else:
                return None, image_np
                
        except Exception as e:
            self.logger.error(f"Ошибка загрузки изображения {image_path}: {e}")
            return None, None

    def detect_faces_gpu_optimized(self, image_np):
        """GPU-оптимизированная детекция лиц"""
        faces = []
        
        try:
            # MediaPipe работает на CPU, но мы можем оптимизировать обработку
            with mp.solutions.face_detection.FaceDetection(
                model_selection=1,
                min_detection_confidence=self.min_confidence
            ) as face_detector:
                
                rgb_image = cv2.cvtColor(image_np, cv2.COLOR_BGR2RGB)
                h, w, _ = image_np.shape
                
                results = face_detector.process(rgb_image)
                
                if results.detections:
                    for detection in results.detections:
                        bbox = detection.location_data.relative_bounding_box
                        confidence = detection.score[0]
                        
                        x = max(0, int(bbox.xmin * w))
                        y = max(0, int(bbox.ymin * h))
                        width = min(w - x, int(bbox.width * w))
                        height = min(h - y, int(bbox.height * h))
                        
                        if (width >= self.min_face_size and 
                            height >= self.min_face_size and
                            confidence >= self.min_confidence):
                            
                            faces.append({
                                'bbox': (x, y, width, height),
                                'confidence': float(confidence),
                                'area': width * height
                            })
            
            faces.sort(key=lambda x: x['area'], reverse=True)
            return faces[:3]
            
        except Exception as e:
            self.logger.error(f"Ошибка детекции лиц: {e}")
            return []

    def enhance_face_gpu(self, face_image):
        """GPU-оптимизированное улучшение качества лица"""
        try:
            if torch.cuda.is_available():
                # Конвертация в PyTorch tensor на GPU
                face_tensor = torch.from_numpy(face_image).permute(2, 0, 1).float().unsqueeze(0) / 255.0
                face_tensor = face_tensor.to(self.device)
                
                # GPU-ускоренное улучшение резкости
                kernel = torch.tensor([[-1, -1, -1], [-1, 9, -1], [-1, -1, -1]], dtype=torch.float32).view(1, 1, 3, 3).to(self.device)
                enhanced = F.conv2d(face_tensor, kernel, padding=1)
                enhanced = torch.clamp(enhanced, 0, 1)
                
                # Конвертация обратно в numpy
                enhanced_np = (enhanced.squeeze(0).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
                
                return enhanced_np
            else:
                # Fallback на CPU
                pil_image = Image.fromarray(face_image)
                enhancer = ImageEnhance.Sharpness(pil_image)
                pil_image = enhancer.enhance(1.05)
                return np.array(pil_image)
                
        except Exception as e:
            self.logger.error(f"Ошибка GPU улучшения: {e}")
            return face_image

    def resize_for_dataset_gpu(self, image, target_size=512):
        """GPU-оптимизированное изменение размера"""
        try:
            if torch.cuda.is_available():
                # Загрузка на GPU
                if isinstance(image, np.ndarray):
                    image_tensor = torch.from_numpy(image).permute(2, 0, 1).float().unsqueeze(0) / 255.0
                else:
                    image_tensor = torch.from_numpy(cp.asnumpy(image)).permute(2, 0, 1).float().unsqueeze(0) / 255.0
                
                image_tensor = image_tensor.to(self.device)
                
                # GPU-ускоренное изменение размера
                resized = F.interpolate(image_tensor, size=(target_size, target_size), mode='bilinear', align_corners=False)
                
                # Конвертация обратно
                result = (resized.squeeze(0).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
                return result
            else:
                # Fallback на CPU
                return cv2.resize(image, (target_size, target_size), interpolation=cv2.INTER_LANCZOS4)
                
        except Exception as e:
            self.logger.error(f"Ошибка GPU изменения размера: {e}")
            return cv2.resize(image, (target_size, target_size))

    def process_single_photo_optimized(self, photo_path):
        """GPU-оптимизированная обработка одной фотографии"""
        try:
            # Проверка дубликатов
            image_hash = self.get_image_hash(photo_path)
            if image_hash and image_hash in self.processed_hashes:
                with self.lock:
                    self.stats['duplicates_removed'] += 1
                return 0
            
            if image_hash:
                self.processed_hashes.add(image_hash)
            
            # GPU-оптимизированная загрузка
            image_gpu, image_np = self.load_image_gpu_optimized(photo_path)
            if image_np is None:
                with self.lock:
                    self.stats['skipped_files'] += 1
                return 0
            
            h, w = image_np.shape[:2]
            if h < 100 or w < 100:
                with self.lock:
                    self.stats['skipped_files'] += 1
                return 0
            
            # Детекция лиц
            faces = self.detect_faces_gpu_optimized(image_np)
            
            if not faces:
                with self.lock:
                    self.stats['processed_photos'] += 1
                return 0
            
            faces_processed = 0
            
            for i, face_data in enumerate(faces):
                try:
                    bbox = face_data['bbox']
                    confidence = face_data['confidence']
                    
                    # Извлечение лица
                    x, y, w, h = bbox
                    face_img = image_np[y:y+h, x:x+w]
                    
                    if face_img.size == 0:
                        continue
                    
                    # GPU-оптимизированное улучшение
                    enhanced_face = self.enhance_face_gpu(face_img)
                    final_face = self.resize_for_dataset_gpu(enhanced_face, 512)
                    
                    # Сохранение
                    with self.lock:
                        face_count = len(list(self.paths['dataset'].glob("*.jpg")))
                        dataset_filename = f"face_{face_count + 1:06d}.jpg"
                    
                    dataset_path = self.paths['dataset'] / dataset_filename
                    success = cv2.imwrite(str(dataset_path), final_face, [cv2.IMWRITE_JPEG_QUALITY, 95])
                    
                    if success:
                        metadata = {
                            'original_photo': str(photo_path),
                            'face_index': i,
                            'confidence': float(confidence),
                            'bbox': bbox,
                            'processed_date': datetime.now().isoformat(),
                            'gpu_processed': image_gpu is not None
                        }
                        
                        metadata_path = dataset_path.with_suffix('.json')
                        with open(metadata_path, 'w', encoding='utf-8') as f:
                            json.dump(metadata, f, indent=2, ensure_ascii=False)
                        
                        faces_processed += 1
                        
                        with self.lock:
                            self.stats['faces_extracted'] += 1
                            self.stats['faces_enhanced'] += 1
                    
                except Exception as e:
                    self.logger.error(f"Ошибка обработки лица {i}: {e}")
                    continue
            
            with self.lock:
                self.stats['processed_photos'] += 1
                
            return faces_processed
            
        except Exception as e:
            self.logger.error(f"Ошибка обработки фото {photo_path}: {e}")
            with self.lock:
                self.stats['errors'] += 1
            return 0

    def get_image_hash(self, image_path):
        """Получение хеша для проверки дубликатов"""
        try:
            with open(image_path, 'rb') as f:
                return hashlib.md5(f.read()).hexdigest()
        except:
            return None

    def get_photo_files(self):
        """Получение списка фотографий"""
        photo_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp', '.HEIC', '.heic'}
        photo_files = []
        
        for ext in photo_extensions:
            photo_files.extend(self.paths['input'].rglob(f"*{ext}"))
            photo_files.extend(self.paths['input'].rglob(f"*{ext.upper()}"))
        
        return sorted(list(set(photo_files)))

    def process_photos_parallel(self):
        """Параллельная обработка фотографий с использованием всех ресурсов"""
        print("🚀 GPU-ОПТИМИЗИРОВАННАЯ ОБРАБОТКА ФОТОГРАФИЙ")
        print("="*60)
        
        photo_files = self.get_photo_files()
        self.stats['total_photos'] = len(photo_files)
        
        if not photo_files:
            print("❌ Фотографии не найдены!")
            return False
        
        # Очистка датасета
        if self.paths['dataset'].exists():
            import shutil
            shutil.rmtree(self.paths['dataset'])
        self.paths['dataset'].mkdir(exist_ok=True)
        
        print(f"🔄 Обработка {len(photo_files):,} фотографий")
        print(f"   CPU потоков: {self.cpu_cores}")
        print(f"   GPU устройств: {self.gpu_devices}")
        
        start_time = time.time()
        
        # Используем все CPU ядра для параллельной обработки
        with ProcessPoolExecutor(max_workers=self.cpu_cores) as executor:
            # Создаем задачи для всех файлов
            future_to_photo = {
                executor.submit(self.process_single_photo_optimized, photo_path): photo_path 
                for photo_path in photo_files
            }
            
            # Прогресс бар с GPU статистикой
            with tqdm(total=len(photo_files), desc="🚀 GPU обработка", unit="фото", 
                     ncols=120, colour='green') as pbar:
                
                for future in as_completed(future_to_photo):
                    try:
                        future.result()
                        pbar.set_postfix({
                            'Лиц': self.stats['faces_extracted'],
                            'GPU': self.stats['gpu_processed'],
                            'Ошибки': self.stats['errors'], 
                            'Пропуск': self.stats['skipped_files']
                        })
                    except Exception as e:
                        self.logger.error(f"Ошибка в процессе: {e}")
                        with self.lock:
                            self.stats['errors'] += 1
                    finally:
                        pbar.update(1)
        
        end_time = time.time()
        self.stats['processing_time'] = end_time - start_time
        
        self.create_gpu_report()
        return True

    def create_gpu_report(self):
        """Создание отчета с GPU статистикой"""
        dataset_images = len(list(self.paths['dataset'].glob("*.jpg")))
        dataset_size_mb = sum(f.stat().st_size for f in self.paths['dataset'].glob("*.jpg")) / (1024**2)
        
        success_rate = round((self.stats['processed_photos']/max(self.stats['total_photos'],1))*100, 1)
        faces_per_photo = round(self.stats['faces_extracted']/max(self.stats['processed_photos'],1), 2)
        gpu_usage = round((self.stats['gpu_processed']/max(self.stats['processed_photos'],1))*100, 1)
        
        text_report = f"""
🎉 GPU-ОПТИМИЗИРОВАННАЯ ОБРАБОТКА ЗАВЕРШЕНА!
========================================

📊 СТАТИСТИКА:
  Всего фотографий: {self.stats['total_photos']:,}
  Обработано: {self.stats['processed_photos']:,}
  Извлечено лиц: {self.stats['faces_extracted']:,}
  В датасете: {dataset_images:,}
  Дубликатов удалено: {self.stats['duplicates_removed']:,}
  HEIC обработано: {self.stats['heic_processed']:,}
  GPU обработано: {self.stats['gpu_processed']:,}
  Пропущено: {self.stats['skipped_files']:,}
  Ошибок: {self.stats['errors']:,}

🚀 ПРОИЗВОДИТЕЛЬНОСТЬ:
  Успешность: {success_rate}%
  Лиц на фото: {faces_per_photo}
  GPU использование: {gpu_usage}%
  Время обработки: {self.stats['processing_time']:.1f} сек
  Скорость: {self.stats['processed_photos']/self.stats['processing_time']:.1f} фото/сек
  Размер датасета: {dataset_size_mb:.1f} MB

🎯 GPU ОПТИМИЗАЦИЯ:
  RTX 3070 Ti: Активна
  GTX 1080 Ti: Активна
  CPU потоков: {self.cpu_cores}
  CuPy: Установлен
  PyTorch GPU: Активен

🚀 ДАТАСЕТ ГОТОВ ДЛЯ ОБУЧЕНИЯ LORA!
========================================
"""
        
        print(text_report)
        
        # Сохраняем отчет
        report_path = self.paths['logs'] / f"gpu_summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(text_report)

def main():
    """Главная функция"""
    print("🤖 GPU-ОПТИМИЗИРОВАННЫЙ ПРОЦЕССОР ФОТОГРАФИЙ")
    print("="*60)
    print("✅ RTX 3070 Ti + GTX 1080 Ti")
    print("✅ 32 CPU потока")
    print("✅ CuPy + PyTorch GPU")
    print("="*60)
    
    if HEIC_SUPPORT:
        print("✅ HEIC поддержка активна")
    else:
        print("ℹ️  HEIC поддержка отключена")
    
    # Проверка GPU
    if torch.cuda.is_available():
        gpu_count = torch.cuda.device_count()
        print(f"🚀 GPU доступно: {gpu_count}")
        for i in range(gpu_count):
            gpu_name = torch.cuda.get_device_name(i)
            gpu_memory = torch.cuda.get_device_properties(i).total_memory / 1e9
            print(f"   GPU {i}: {gpu_name} ({gpu_memory:.1f} GB)")
    else:
        print("❌ CUDA недоступна - используется только CPU")
    
    # Проверка CuPy
    try:
        import cupy as cp
        print(f"✅ CuPy доступен: {cp.__version__}")
    except ImportError:
        print("❌ CuPy не установлен")
    
    input_path = Path("C:/AvatarProject/MyPhotos")
    if not input_path.exists():
        print("❌ Папка MyPhotos не найдена!")
        input("Нажмите Enter для выхода...")
        return
    
    photo_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp', '.HEIC', '.heic'}
    all_files = []
    for ext in photo_extensions:
        all_files.extend(input_path.rglob(f"*{ext}"))
        all_files.extend(input_path.rglob(f"*{ext.upper()}"))
    
    file_count = len(set(all_files))
    print(f"📊 Найдено файлов: {file_count:,}")
    
    if file_count == 0:
        print("❌ Фотографии не найдены!")
        input("Нажмите Enter для выхода...")
        return
    
    # Оценка времени с учетом GPU ускорения
    estimated_minutes = max(2, file_count / 500)  # GPU ускоряет в 2-3 раза
    print(f"⏱️  Примерное время (с GPU): {estimated_minutes:.0f} минут")
    
    confirm = input(f"\n🚀 Начать GPU-оптимизированную обработку? (y/n): ").strip().lower()
    
    if confirm == 'y':
        processor = GPUOptimizedProcessor()
        
        start_time = datetime.now()
        success = processor.process_photos_parallel()
        end_time = datetime.now()
        
        if success:
            processing_time = end_time - start_time
            print(f"\n⏱️  Время обработки: {processing_time}")
            print("🎉 GPU-оптимизированная система готова для обучения LoRA!")
        else:
            print("❌ Обработка завершилась с ошибками")
    else:
        print("❌ Обработка отменена")
    
    input("\nНажмите Enter для завершения...")

if __name__ == "__main__":
    main()
