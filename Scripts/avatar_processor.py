#!/usr/bin/env python3
"""
Оптимизированный обработчик фотографий БЕЗ MediaPipe/TensorFlow логов
"""

# ПОДАВЛЕНИЕ ЛОГОВ - ДОЛЖНО БЫТЬ В САМОМ НАЧАЛЕ
import os
import warnings
import logging

# Отключаем TensorFlow/MediaPipe логи
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['GLOG_minloglevel'] = '3'
os.environ['GLOG_stderrthreshold'] = '3'

# Подавляем warnings
warnings.filterwarnings('ignore')
logging.getLogger('tensorflow').setLevel(logging.ERROR)
logging.getLogger('mediapipe').setLevel(logging.ERROR)

import cv2
import json
import torch
import numpy as np
from PIL import Image, ImageEnhance
from pathlib import Path
from tqdm import tqdm
import mediapipe as mp
from datetime import datetime
import shutil
import hashlib
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

# Поддержка HEIC
try:
    from PIL import ImageFile
    ImageFile.LOAD_TRUNCATED_IMAGES = True
    import pillow_heif
    pillow_heif.register_heif_opener()
    HEIC_SUPPORT = True
except ImportError:
    HEIC_SUPPORT = False

class AvatarPhotoProcessor:
    def __init__(self, base_path=None):
        if base_path is None:
            # Определяем базовый путь автоматически (на уровень выше Scripts)
            self.base_path = Path(__file__).parent.parent
        else:
            self.base_path = Path(base_path)
        self.setup_paths()
        self.setup_logging()
        self.setup_face_detection()
        self.stats = {
            'total_photos': 0,
            'processed_photos': 0,
            'faces_extracted': 0,
            'faces_enhanced': 0,
            'duplicates_removed': 0,
            'errors': 0,
            'skipped_files': 0,
            'heic_processed': 0
        }
        self.processed_hashes = set()
        self.lock = threading.Lock()
        self.face_detection_lock = threading.Lock()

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
        """Настройка логирования только для важных сообщений"""
        log_file = self.paths['logs'] / f"processing_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
        
        # Очищаем предыдущие обработчики
        for handler in logging.root.handlers[:]:
            logging.root.removeHandler(handler)
        
        # Только CRITICAL и ERROR логи в консоль
        logging.basicConfig(
            level=logging.CRITICAL,  # Минимум логов
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(log_file, encoding='utf-8'),
                logging.StreamHandler()
            ]
        )
        self.logger = logging.getLogger(__name__)

    def setup_face_detection(self):
        """Настройка MediaPipe"""
        self.mp_face_detection = mp.solutions.face_detection
        self.min_face_size = 100
        self.quality_threshold = 0.4
        self.min_confidence = 0.6

    def get_face_detector(self):
        """Создание детектора для потока"""
        return self.mp_face_detection.FaceDetection(
            model_selection=1,
            min_detection_confidence=self.min_confidence
        )

    def load_image_safe(self, image_path):
        """Безопасная загрузка изображений с HEIC поддержкой"""
        try:
            if image_path.suffix.lower() in ['.heic', '.heif'] and HEIC_SUPPORT:
                pil_image = Image.open(image_path)
                with self.lock:
                    self.stats['heic_processed'] += 1
            else:
                pil_image = Image.open(image_path)
            
            if pil_image.mode != 'RGB':
                pil_image = pil_image.convert('RGB')
            
            image = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
            return image
            
        except Exception:
            return None

    def detect_faces_safe(self, image):
        """Детекция лиц без логов"""
        faces = []
        
        try:
            with self.face_detection_lock:
                face_detector = self.get_face_detector()
                time.sleep(0.001)  # Предотвращаем timestamp конфликты
                
                rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                h, w, _ = image.shape
                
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
                
                face_detector.close()
            
            faces.sort(key=lambda x: x['area'], reverse=True)
            return faces[:3]
            
        except Exception:
            return []

    def extract_face_with_context(self, image, bbox, padding=0.3):
        """Извлечение лица с контекстом"""
        x, y, w, h = bbox
        
        pad_x = int(w * padding)
        pad_y = int(h * padding * 1.5)
        
        x1 = max(0, x - pad_x)
        y1 = max(0, y - pad_y)
        x2 = min(image.shape[1], x + w + pad_x)
        y2 = min(image.shape[0], y + h + int(pad_y * 0.5))
        
        face_img = image[y1:y2, x1:x2]
        
        if face_img.size == 0:
            return None
        return face_img

    def assess_face_quality_advanced(self, face_image):
        """Оценка качества лица"""
        try:
            h, w = face_image.shape[:2]
            
            if min(h, w) < self.min_face_size:
                return 0.0
            
            gray = cv2.cvtColor(face_image, cv2.COLOR_BGR2GRAY)
            
            # Резкость
            laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
            sharpness_score = min(laplacian_var / 500.0, 1.0)
            
            # Яркость
            brightness = np.mean(gray) / 255.0
            brightness_score = 1.0 - abs(0.5 - brightness) * 1.5
            brightness_score = max(0, brightness_score)
            
            # Контраст
            contrast = np.std(gray) / 255.0
            contrast_score = min(contrast * 3, 1.0)
            
            # Детализация
            sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
            sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
            gradient_magnitude = np.sqrt(sobel_x**2 + sobel_y**2)
            detail_score = min(np.mean(gradient_magnitude) / 50.0, 1.0)
            
            # Размер
            size_score = min(min(h, w) / 300.0, 1.0)
            
            quality_score = (
                sharpness_score * 0.3 +
                brightness_score * 0.2 +
                contrast_score * 0.2 +
                detail_score * 0.2 +
                size_score * 0.1
            )
            
            return min(quality_score, 1.0)
            
        except Exception:
            return 0.0

    def enhance_face_image(self, face_image):
        """Улучшение качества лица"""
        try:
            pil_image = Image.fromarray(cv2.cvtColor(face_image, cv2.COLOR_BGR2RGB))
            
            gray_check = cv2.cvtColor(face_image, cv2.COLOR_BGR2GRAY)
            avg_brightness = np.mean(gray_check) / 255.0
            
            enhancer = ImageEnhance.Sharpness(pil_image)
            pil_image = enhancer.enhance(1.05)
            
            if avg_brightness < 0.3 or np.std(gray_check) < 30:
                enhancer = ImageEnhance.Contrast(pil_image)
                pil_image = enhancer.enhance(1.1)
            
            enhancer = ImageEnhance.Color(pil_image)
            pil_image = enhancer.enhance(1.02)
            
            enhanced = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
            return enhanced
            
        except Exception:
            return face_image

    def resize_for_dataset(self, image, target_size=512):
        """Изменение размера для датасета"""
        try:
            h, w = image.shape[:2]
            
            if h > w:
                new_h = target_size
                new_w = int(w * target_size / h)
            else:
                new_w = target_size
                new_h = int(h * target_size / w)
            
            resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)
            
            square_img = np.zeros((target_size, target_size, 3), dtype=np.uint8)
            
            y_offset = (target_size - new_h) // 2
            x_offset = (target_size - new_w) // 2
            
            square_img[y_offset:y_offset + new_h, x_offset:x_offset + new_w] = resized
            
            return square_img
            
        except Exception:
            return cv2.resize(image, (target_size, target_size))

    def get_image_hash(self, image_path):
        """Получение хеша для проверки дубликатов"""
        try:
            with open(image_path, 'rb') as f:
                return hashlib.md5(f.read()).hexdigest()
        except:
            return None

    def is_duplicate(self, image_hash):
        """Проверка на дубликат"""
        if not image_hash:
            return False
        if image_hash in self.processed_hashes:
            return True
        self.processed_hashes.add(image_hash)
        return False

    def process_single_photo(self, photo_path):
        """Обработка одной фотографии"""
        try:
            image_hash = self.get_image_hash(photo_path)
            if image_hash and self.is_duplicate(image_hash):
                with self.lock:
                    self.stats['duplicates_removed'] += 1
                return 0
            
            image = self.load_image_safe(photo_path)
            if image is None:
                with self.lock:
                    self.stats['skipped_files'] += 1
                return 0
            
            h, w = image.shape[:2]
            if h < 100 or w < 100:
                with self.lock:
                    self.stats['skipped_files'] += 1
                return 0
            
            faces = self.detect_faces_safe(image)
            
            if not faces:
                with self.lock:
                    self.stats['processed_photos'] += 1
                return 0
            
            faces_processed = 0
            
            for i, face_data in enumerate(faces):
                try:
                    bbox = face_data['bbox']
                    confidence = face_data['confidence']
                    
                    face_img = self.extract_face_with_context(image, bbox)
                    
                    if face_img is None or face_img.size == 0:
                        continue
                    
                    quality = self.assess_face_quality_advanced(face_img)
                    
                    if quality >= self.quality_threshold:
                        enhanced_face = self.enhance_face_image(face_img)
                        final_face = self.resize_for_dataset(enhanced_face, 512)
                        
                        with self.lock:
                            face_count = len(list(self.paths['dataset'].glob("*.jpg")))
                            dataset_filename = f"face_{face_count + 1:06d}.jpg"
                        
                        dataset_path = self.paths['dataset'] / dataset_filename
                        success = cv2.imwrite(str(dataset_path), final_face, 
                                            [cv2.IMWRITE_JPEG_QUALITY, 95])
                        
                        if success:
                            metadata = {
                                'original_photo': str(photo_path),
                                'face_index': i,
                                'confidence': float(confidence),
                                'quality_score': float(quality),
                                'bbox': bbox,
                                'processed_date': datetime.now().isoformat()
                            }
                            
                            metadata_path = dataset_path.with_suffix('.json')
                            with open(metadata_path, 'w', encoding='utf-8') as f:
                                json.dump(metadata, f, indent=2, ensure_ascii=False)
                            
                            faces_processed += 1
                            
                            with self.lock:
                                self.stats['faces_extracted'] += 1
                                self.stats['faces_enhanced'] += 1
                        
                except Exception:
                    continue
            
            with self.lock:
                self.stats['processed_photos'] += 1
                
            return faces_processed
            
        except Exception:
            with self.lock:
                self.stats['errors'] += 1
            return 0

    def get_photo_files(self):
        """Получение списка фотографий"""
        photo_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp', '.HEIC', '.heic'}
        photo_files = []
        
        for ext in photo_extensions:
            photo_files.extend(self.paths['input'].rglob(f"*{ext}"))
            photo_files.extend(self.paths['input'].rglob(f"*{ext.upper()}"))
        
        return sorted(list(set(photo_files)))

    def create_summary_report(self):
        """Создание отчета"""
        dataset_images = len(list(self.paths['dataset'].glob("*.jpg")))
        dataset_size_mb = sum(f.stat().st_size for f in self.paths['dataset'].glob("*.jpg")) / (1024**2)
        
        success_rate = round((self.stats['processed_photos']/max(self.stats['total_photos'],1))*100, 1)
        faces_per_photo = round(self.stats['faces_extracted']/max(self.stats['processed_photos'],1), 2)
        
        text_report = f"""
🎉 ОБРАБОТКА ЗАВЕРШЕНА!
========================================

📊 СТАТИСТИКА:
  Всего фотографий: {self.stats['total_photos']:,}
  Обработано: {self.stats['processed_photos']:,}
  Извлечено лиц: {self.stats['faces_extracted']:,}
  В датасете: {dataset_images:,}
  Дубликатов удалено: {self.stats['duplicates_removed']:,}
  HEIC обработано: {self.stats['heic_processed']:,}
  Пропущено: {self.stats['skipped_files']:,}
  Ошибок: {self.stats['errors']:,}

📈 РЕЗУЛЬТАТИВНОСТЬ:
  Успешность: {success_rate}%
  Лиц на фото: {faces_per_photo}
  Размер датасета: {dataset_size_mb:.1f} MB

🚀 ДАТАСЕТ ГОТОВ ДЛЯ ОБУЧЕНИЯ LORA!
========================================
"""
        
        print(text_report)
        
        # Сохраняем отчет
        report_path = self.paths['logs'] / f"summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(text_report)

    def process_photos(self, max_workers=4):
        """Основная функция обработки"""
        print("🚀 ТИХАЯ ОБРАБОТКА ФОТОГРАФИЙ (без MediaPipe логов)")
        
        photo_files = self.get_photo_files()
        self.stats['total_photos'] = len(photo_files)
        
        if not photo_files:
            print("❌ Фотографии не найдены!")
            return False
        
        if self.paths['dataset'].exists():
            shutil.rmtree(self.paths['dataset'])
        self.paths['dataset'].mkdir(exist_ok=True)
        
        print(f"🔄 Обработка {len(photo_files):,} фотографий")
        
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_photo = {
                executor.submit(self.process_single_photo, photo_path): photo_path 
                for photo_path in photo_files
            }
            
            with tqdm(total=len(photo_files), desc="📸 Обработка", unit="фото", 
                     ncols=120, colour='green') as pbar:
                
                for future in as_completed(future_to_photo):
                    try:
                        future.result()
                        pbar.set_postfix({
                            'Лиц': self.stats['faces_extracted'],
                            'Ошибки': self.stats['errors'], 
                            'Пропуск': self.stats['skipped_files'],
                            'HEIC': self.stats['heic_processed'] if HEIC_SUPPORT else 'N/A'
                        })
                    except Exception:
                        with self.lock:
                            self.stats['errors'] += 1
                    finally:
                        pbar.update(1)
        
        self.create_summary_report()
        print("✅ Обработка завершена!")
        
        return True

def main():
    """Главная функция"""
    print("🤖 ТИХИЙ ПРОЦЕССОР ФОТОГРАФИЙ v2.2")
    print("="*50)
    print("✅ MediaPipe/TensorFlow логи отключены")
    print("✅ Только важные сообщения")
    print("="*50)
    
    if HEIC_SUPPORT:
        print("✅ HEIC поддержка активна")
    else:
        print("ℹ️  HEIC поддержка отключена")
    
    if torch.cuda.is_available():
        gpu_count = torch.cuda.device_count()
        print(f"🚀 GPU доступно: {gpu_count}")
    else:
        print("ℹ️  Работает на CPU")
    
    # Определяем путь к папке MyPhotos относительно скрипта
    base_path = Path(__file__).parent.parent
    input_path = base_path / "MyPhotos"
    if not input_path.exists():
        print("❌ Папка MyPhotos не найдена!")
        print(f"   Ожидаемый путь: {input_path}")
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
    
    estimated_minutes = max(5, file_count / 200)
    print(f"⏱️  Примерное время: {estimated_minutes:.0f} минут")
    
    confirm = input(f"\n🚀 Начать тихую обработку? (y/n): ").strip().lower()
    
    if confirm == 'y':
        processor = AvatarPhotoProcessor()
        max_workers = min(6, os.cpu_count())
        
        start_time = datetime.now()
        success = processor.process_photos(max_workers=max_workers)
        end_time = datetime.now()
        
        if success:
            processing_time = end_time - start_time
            print(f"\n⏱️  Время обработки: {processing_time}")
            print("🎉 Система готова для обучения LoRA!")
        else:
            print("❌ Обработка завершилась с ошибками")
    else:
        print("❌ Обработка отменена")
    
    input("\nНажмите Enter для завершения...")

if __name__ == "__main__":
    main()
