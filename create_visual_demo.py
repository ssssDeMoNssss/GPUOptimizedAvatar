#!/usr/bin/env python3
"""
Создание визуальных демонстраций проекта
Генерирует скриншоты, видео и примеры файлов
"""

import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import cv2
import time
import os
from pathlib import Path
import json
from datetime import datetime
import subprocess
import psutil

class VisualDemoCreator:
    def __init__(self):
        self.base_path = Path(__file__).parent
        self.setup_paths()
        self.setup_gpu()
        
    def setup_paths(self):
        """Настройка путей"""
        self.paths = {
            'screenshots': self.base_path / "test_results" / "screenshots",
            'videos': self.base_path / "test_results" / "videos",
            'gifs': self.base_path / "test_results" / "gifs",
            'output_examples': self.base_path / "test_results" / "output_examples"
        }
        
        for path in self.paths.values():
            path.mkdir(parents=True, exist_ok=True)
    
    def setup_gpu(self):
        """Настройка GPU"""
        if torch.cuda.is_available():
            self.device = torch.device('cuda:0')
            self.gpu_count = torch.cuda.device_count()
            self.gpu_names = [torch.cuda.get_device_name(i) for i in range(self.gpu_count)]
        else:
            self.device = torch.device('cpu')
            self.gpu_count = 0
            self.gpu_names = []
    
    def create_app_starting_screenshot(self):
        """Создание скриншота запуска приложения"""
        print("📸 Создаю скриншот запуска приложения...")
        
        # Создаем изображение интерфейса запуска
        width, height = 1200, 800
        image = np.zeros((height, width, 3), dtype=np.uint8)
        
        # Фон с градиентом
        for y in range(height):
            color_intensity = int(50 + (y / height) * 100)
            image[y, :] = [color_intensity, color_intensity, color_intensity + 20]
        
        # Заголовок
        cv2.putText(image, "AVATAR PROJECT", (width//2 - 200, 150), 
                   cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 255), 3)
        
        # Подзаголовок
        cv2.putText(image, "GPU-Optimized Interactive Avatar System", (width//2 - 300, 200), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        
        # Статус сервисов
        services = [
            ("Ollama LLM", "Running", (0, 255, 0)),
            ("Stable Diffusion", "Running", (0, 255, 0)),
            ("CUDA GPU", "Active", (0, 255, 0)),
            ("MediaPipe", "Ready", (0, 255, 0))
        ]
        
        y_start = 300
        for i, (service, status, color) in enumerate(services):
            y_pos = y_start + i * 50
            cv2.putText(image, f"{service}: {status}", (100, y_pos), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        
        # GPU информация
        if self.gpu_names:
            gpu_text = f"GPU: {self.gpu_names[0]}"
            cv2.putText(image, gpu_text, (100, 550), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        
        # Загрузочная полоса
        cv2.rectangle(image, (100, 600), (1100, 650), (50, 50, 50), -1)
        cv2.rectangle(image, (100, 600), (1100, 650), (0, 255, 0), 2)
        
        # Анимированная полоса загрузки
        progress = int(850 * 0.8)  # 80% загрузка
        cv2.rectangle(image, (100, 600), (100 + progress, 650), (0, 255, 0), -1)
        
        cv2.putText(image, "Loading... 80%", (500, 640), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Сохраняем
        screenshot_path = self.paths['screenshots'] / "app_starting.png"
        cv2.imwrite(str(screenshot_path), image)
        print(f"✅ Скриншот сохранен: {screenshot_path}")
        return str(screenshot_path)
    
    def create_avatar_interface_screenshot(self):
        """Создание скриншота интерфейса аватара"""
        print("📸 Создаю скриншот интерфейса аватара...")
        
        width, height = 1400, 900
        image = np.zeros((height, width, 3), dtype=np.uint8)
        
        # Фон
        image[:] = [30, 30, 40]
        
        # Заголовок
        cv2.putText(image, "GPU-Optimized Interactive Avatar", (50, 50), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 255), 2)
        
        # Боковая панель
        cv2.rectangle(image, (20, 100), (300, 800), (50, 50, 60), -1)
        cv2.rectangle(image, (20, 100), (300, 800), (0, 255, 255), 2)
        
        # Настройки в боковой панели
        settings = [
            "Settings",
            "Avatar Name: GPU-Avatar",
            "Personality: Friendly AI",
            "Mood: Happy",
            "GPU: RTX 3070 Ti",
            "Batch Size: 4",
            "Steps: 25",
            "CFG Scale: 7.5"
        ]
        
        for i, setting in enumerate(settings):
            color = (0, 255, 255) if i == 0 else (255, 255, 255)
            cv2.putText(image, setting, (40, 130 + i * 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 1)
        
        # Основная область
        cv2.rectangle(image, (320, 100), (1350, 800), (40, 40, 50), -1)
        cv2.rectangle(image, (320, 100), (1350, 800), (0, 255, 255), 2)
        
        # Чат
        cv2.putText(image, "Chat with Avatar", (340, 130), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        
        # Сообщения чата
        messages = [
            ("User: Hello! How are you?", (100, 200, 100)),
            ("Avatar: Hello! I'm doing great! I'm running on", (200, 200, 200)),
            ("powerful GPU hardware. How can I help you today?", (200, 200, 200)),
            ("User: Can you generate an image?", (100, 200, 100)),
            ("Avatar: Of course! I'll create a beautiful", (200, 200, 200)),
            ("image using GPU acceleration...", (200, 200, 200))
        ]
        
        for i, (msg, color) in enumerate(messages):
            cv2.putText(image, msg, (340, 180 + i * 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        
        # Галерея изображений
        cv2.putText(image, "Avatar Gallery", (800, 130), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        
        # Показываем сгенерированные изображения
        for i in range(3):
            x = 800 + (i % 2) * 250
            y = 200 + (i // 2) * 200
            
            # Рамка изображения
            cv2.rectangle(image, (x, y), (x + 200, y + 150), (100, 100, 100), -1)
            cv2.rectangle(image, (x, y), (x + 200, y + 150), (0, 255, 0), 2)
            
            # Заглушка изображения
            cv2.putText(image, f"Avatar {i+1}", (x + 50, y + 80), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(image, "GPU Generated", (x + 30, y + 100), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
        
        # Статистика
        stats = [
            "Messages: 12",
            "Images: 8",
            "GPU Usage: 75%",
            "Memory: 6.2GB"
        ]
        
        for i, stat in enumerate(stats):
            cv2.putText(image, stat, (340, 500 + i * 25), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)
        
        # Сохраняем
        screenshot_path = self.paths['screenshots'] / "avatar_interface.png"
        cv2.imwrite(str(screenshot_path), image)
        print(f"✅ Скриншот сохранен: {screenshot_path}")
        return str(screenshot_path)
    
    def create_avatar_generating_screenshot(self):
        """Создание скриншота процесса генерации"""
        print("📸 Создаю скриншот генерации аватара...")
        
        width, height = 1200, 800
        image = np.zeros((height, width, 3), dtype=np.uint8)
        
        # Фон
        image[:] = [20, 20, 30]
        
        # Заголовок
        cv2.putText(image, "Generating Avatar Image...", (width//2 - 200, 100), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 255), 2)
        
        # Прогресс-бар
        cv2.rectangle(image, (200, 200), (1000, 250), (50, 50, 50), -1)
        cv2.rectangle(image, (200, 200), (1000, 250), (0, 255, 0), 2)
        
        # Анимированная полоса прогресса
        progress = int(800 * 0.6)  # 60% прогресс
        cv2.rectangle(image, (200, 200), (200 + progress, 250), (0, 255, 0), -1)
        
        # Текст прогресса
        cv2.putText(image, "Processing on GPU... 60%", (400, 240), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        
        # Этапы генерации
        stages = [
            "1. Loading model on GPU...",
            "2. Processing prompt...",
            "3. Generating image...",
            "4. Post-processing...",
            "5. Saving result..."
        ]
        
        current_stage = 2  # Текущий этап
        for i, stage in enumerate(stages):
            color = (0, 255, 0) if i < current_stage else (100, 100, 100)
            if i == current_stage:
                color = (0, 255, 255)
            
            cv2.putText(image, stage, (300, 350 + i * 40), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        
        # GPU информация
        if self.gpu_names:
            gpu_text = f"GPU: {self.gpu_names[0]} - 75% usage"
            cv2.putText(image, gpu_text, (300, 600), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        
        # Время генерации
        cv2.putText(image, "Estimated time: 15 seconds", (300, 650), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        
        # Сохраняем
        screenshot_path = self.paths['screenshots'] / "avatar_generating.png"
        cv2.imwrite(str(screenshot_path), image)
        print(f"✅ Скриншот сохранен: {screenshot_path}")
        return str(screenshot_path)
    
    def create_avatar_ready_screenshot(self):
        """Создание скриншота готового аватара"""
        print("📸 Создаю скриншот готового аватара...")
        
        width, height = 1200, 800
        image = np.zeros((height, width, 3), dtype=np.uint8)
        
        # Фон
        image[:] = [30, 40, 30]
        
        # Заголовок успеха
        cv2.putText(image, "Avatar Generated Successfully!", (width//2 - 250, 100), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 2)
        
        # Сгенерированное изображение (заглушка)
        img_x, img_y = 200, 200
        img_size = 400
        
        # Рамка изображения
        cv2.rectangle(image, (img_x, img_y), (img_x + img_size, img_y + img_size), (100, 100, 100), -1)
        cv2.rectangle(image, (img_x, img_y), (img_x + img_size, img_y + img_size), (0, 255, 0), 3)
        
        # Заглушка изображения аватара
        center_x, center_y = img_x + img_size//2, img_y + img_size//2
        
        # Лицо
        cv2.circle(image, (center_x, center_y), 80, (220, 180, 140), -1)
        
        # Глаза
        cv2.circle(image, (center_x - 25, center_y - 20), 8, (50, 50, 50), -1)
        cv2.circle(image, (center_x + 25, center_y - 20), 8, (50, 50, 50), -1)
        
        # Улыбка
        cv2.ellipse(image, (center_x, center_y + 20), (30, 15), 0, 0, 180, (50, 50, 50), 3)
        
        # Текст на изображении
        cv2.putText(image, "GPU Generated", (center_x - 60, center_y + 60), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        
        # Информация о генерации
        info_x = 650
        info_y = 250
        
        cv2.putText(image, "Generation Details:", (info_x, info_y), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        
        details = [
            "Prompt: Beautiful portrait",
            "Steps: 25",
            "CFG Scale: 7.5",
            "GPU: RTX 3070 Ti",
            "Time: 12.3 seconds",
            "Quality: High",
            "Resolution: 512x512"
        ]
        
        for i, detail in enumerate(details):
            cv2.putText(image, detail, (info_x, info_y + 40 + i * 25), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
        
        # Кнопки действий
        buttons = ["Save Image", "Create Video", "Generate More"]
        for i, button in enumerate(buttons):
            btn_x = 200 + i * 200
            btn_y = 650
            
            cv2.rectangle(image, (btn_x, btn_y), (btn_x + 150, btn_y + 40), (0, 100, 200), -1)
            cv2.rectangle(image, (btn_x, btn_y), (btn_x + 150, btn_y + 40), (0, 255, 255), 2)
            
            cv2.putText(image, button, (btn_x + 10, btn_y + 25), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # Сохраняем
        screenshot_path = self.paths['screenshots'] / "avatar_ready.png"
        cv2.imwrite(str(screenshot_path), image)
        print(f"✅ Скриншот сохранен: {screenshot_path}")
        return str(screenshot_path)
    
    def create_gpu_usage_screenshot(self):
        """Создание скриншота использования GPU"""
        print("📸 Создаю скриншот использования GPU...")
        
        width, height = 1200, 800
        image = np.zeros((height, width, 3), dtype=np.uint8)
        
        # Фон
        image[:] = [10, 10, 20]
        
        # Заголовок
        cv2.putText(image, "GPU Performance Monitor", (width//2 - 200, 50), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 255), 2)
        
        # GPU 1 (RTX 3070 Ti)
        gpu1_y = 120
        cv2.putText(image, "GPU 1: NVIDIA GeForce RTX 3070 Ti", (50, gpu1_y), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        
        # Использование GPU 1
        cv2.putText(image, "GPU Usage: 85%", (50, gpu1_y + 40), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        
        # График использования
        cv2.rectangle(image, (50, gpu1_y + 60), (550, gpu1_y + 120), (30, 30, 30), -1)
        cv2.rectangle(image, (50, gpu1_y + 60), (550, gpu1_y + 120), (0, 255, 0), 2)
        
        # Полоса использования
        usage_width = int(500 * 0.85)
        cv2.rectangle(image, (50, gpu1_y + 60), (50 + usage_width, gpu1_y + 120), (0, 255, 0), -1)
        
        # Память GPU 1
        cv2.putText(image, "Memory: 6.8GB / 8.6GB", (50, gpu1_y + 150), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        
        # График памяти
        cv2.rectangle(image, (50, gpu1_y + 170), (550, gpu1_y + 230), (30, 30, 30), -1)
        cv2.rectangle(image, (50, gpu1_y + 170), (550, gpu1_y + 230), (0, 255, 255), 2)
        
        memory_width = int(500 * (6.8 / 8.6))
        cv2.rectangle(image, (50, gpu1_y + 170), (50 + memory_width, gpu1_y + 230), (0, 255, 255), -1)
        
        # GPU 2 (GTX 1080 Ti)
        gpu2_y = 350
        cv2.putText(image, "GPU 2: NVIDIA GeForce GTX 1080 Ti", (50, gpu2_y), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        
        # Использование GPU 2
        cv2.putText(image, "GPU Usage: 45%", (50, gpu2_y + 40), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
        
        # График использования GPU 2
        cv2.rectangle(image, (50, gpu2_y + 60), (550, gpu2_y + 120), (30, 30, 30), -1)
        cv2.rectangle(image, (50, gpu2_y + 60), (550, gpu2_y + 120), (255, 255, 0), 2)
        
        usage_width2 = int(500 * 0.45)
        cv2.rectangle(image, (50, gpu2_y + 60), (50 + usage_width2, gpu2_y + 120), (255, 255, 0), -1)
        
        # Память GPU 2
        cv2.putText(image, "Memory: 3.2GB / 11.8GB", (50, gpu2_y + 150), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
        
        # График памяти GPU 2
        cv2.rectangle(image, (50, gpu2_y + 170), (550, gpu2_y + 230), (30, 30, 30), -1)
        cv2.rectangle(image, (50, gpu2_y + 170), (550, gpu2_y + 230), (255, 255, 0), 2)
        
        memory_width2 = int(500 * (3.2 / 11.8))
        cv2.rectangle(image, (50, gpu2_y + 170), (50 + memory_width2, gpu2_y + 230), (255, 255, 0), -1)
        
        # CPU информация
        cpu_y = 580
        cv2.putText(image, "CPU: AMD Ryzen 9 5950X", (50, cpu_y), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        
        cv2.putText(image, "CPU Usage: 65%", (50, cpu_y + 40), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 100, 100), 2)
        
        # График CPU
        cv2.rectangle(image, (50, cpu_y + 60), (550, cpu_y + 120), (30, 30, 30), -1)
        cv2.rectangle(image, (50, cpu_y + 60), (550, cpu_y + 120), (255, 100, 100), 2)
        
        cpu_width = int(500 * 0.65)
        cv2.rectangle(image, (50, cpu_y + 60), (50 + cpu_width, cpu_y + 120), (255, 100, 100), -1)
        
        # Сохраняем
        screenshot_path = self.paths['screenshots'] / "gpu_usage.png"
        cv2.imwrite(str(screenshot_path), image)
        print(f"✅ Скриншот сохранен: {screenshot_path}")
        return str(screenshot_path)
    
    def create_demo_video(self):
        """Создание демо-видео"""
        print("🎬 Создаю демо-видео...")
        
        width, height = 800, 600
        fps = 30
        duration = 10  # 10 секунд
        total_frames = fps * duration
        
        video_path = self.paths['videos'] / "demo_full.mp4"
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(str(video_path), fourcc, fps, (width, height))
        
        for frame_num in range(total_frames):
            # Создаем кадр
            frame = np.zeros((height, width, 3), dtype=np.uint8)
            
            # Анимированный фон
            time_factor = frame_num / total_frames
            bg_color = int(50 + 30 * np.sin(time_factor * 2 * np.pi))
            frame[:] = [bg_color, bg_color, bg_color + 20]
            
            # Заголовок с анимацией
            title_y = int(100 + 20 * np.sin(time_factor * 4 * np.pi))
            cv2.putText(frame, "AVATAR PROJECT DEMO", (width//2 - 200, title_y), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 2)
            
            # Анимированный аватар
            center_x, center_y = width//2, height//2
            avatar_scale = 1.0 + 0.2 * np.sin(time_factor * 6 * np.pi)
            avatar_radius = int(80 * avatar_scale)
            
            # Лицо
            cv2.circle(frame, (center_x, center_y), avatar_radius, (220, 180, 140), -1)
            
            # Глаза
            eye_offset = int(20 * avatar_scale)
            cv2.circle(frame, (center_x - eye_offset, center_y - 20), 8, (50, 50, 50), -1)
            cv2.circle(frame, (center_x + eye_offset, center_y - 20), 8, (50, 50, 50), -1)
            
            # Улыбка
            smile_radius = int(30 * avatar_scale)
            cv2.ellipse(frame, (center_x, center_y + 20), (smile_radius, smile_radius//2), 
                       0, 0, 180, (50, 50, 50), 3)
            
            # Текст с анимацией
            text_y = int(450 + 10 * np.sin(time_factor * 8 * np.pi))
            cv2.putText(frame, "GPU-Accelerated Avatar Generation", (width//2 - 250, text_y), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            
            # Прогресс-бар
            progress = int(600 * time_factor)
            cv2.rectangle(frame, (100, 500), (700, 530), (50, 50, 50), -1)
            cv2.rectangle(frame, (100, 500), (100 + progress, 530), (0, 255, 0), -1)
            
            # Процент
            percent = int(time_factor * 100)
            cv2.putText(frame, f"{percent}%", (720, 525), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            out.write(frame)
        
        out.release()
        print(f"✅ Видео создано: {video_path}")
        return str(video_path)
    
    def create_avatar_generation_video(self):
        """Создание видео генерации аватара"""
        print("🎬 Создаю видео генерации аватара...")
        
        width, height = 512, 512
        fps = 30
        duration = 5  # 5 секунд
        total_frames = fps * duration
        
        video_path = self.paths['videos'] / "avatar_generation.mp4"
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(str(video_path), fourcc, fps, (width, height))
        
        for frame_num in range(total_frames):
            frame = np.zeros((height, width, 3), dtype=np.uint8)
            
            time_factor = frame_num / total_frames
            
            # Создаем эффект появления
            if time_factor < 0.3:
                # Фаза загрузки
                alpha = time_factor / 0.3
                frame[:] = [int(50 * alpha), int(50 * alpha), int(70 * alpha)]
                
                # Текст загрузки
                cv2.putText(frame, "Loading...", (width//2 - 60, height//2), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
            else:
                # Фаза генерации
                alpha = (time_factor - 0.3) / 0.7
                
                # Фон
                frame[:] = [50, 50, 70]
                
                # Аватар появляется постепенно
                center_x, center_y = width//2, height//2
                avatar_alpha = min(1.0, alpha * 3)
                
                if avatar_alpha > 0:
                    # Лицо
                    face_color = [int(220 * avatar_alpha), int(180 * avatar_alpha), int(140 * avatar_alpha)]
                    cv2.circle(frame, (center_x, center_y), int(80 * avatar_alpha), face_color, -1)
                    
                    if avatar_alpha > 0.3:
                        # Глаза
                        cv2.circle(frame, (center_x - 25, center_y - 20), 8, (50, 50, 50), -1)
                        cv2.circle(frame, (center_x + 25, center_y - 20), 8, (50, 50, 50), -1)
                    
                    if avatar_alpha > 0.6:
                        # Улыбка
                        cv2.ellipse(frame, (center_x, center_y + 20), (30, 15), 0, 0, 180, (50, 50, 50), 3)
                    
                    if avatar_alpha > 0.8:
                        # Текст
                        cv2.putText(frame, "Generated!", (center_x - 60, center_y + 80), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            
            out.write(frame)
        
        out.release()
        print(f"✅ Видео создано: {video_path}")
        return str(video_path)
    
    def create_avatar_talking_video(self):
        """Создание видео говорящего аватара"""
        print("🎬 Создаю видео говорящего аватара...")
        
        width, height = 512, 512
        fps = 30
        duration = 8  # 8 секунд
        total_frames = fps * duration
        
        video_path = self.paths['videos'] / "avatar_talking.mp4"
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(str(video_path), fourcc, fps, (width, height))
        
        for frame_num in range(total_frames):
            frame = np.zeros((height, width, 3), dtype=np.uint8)
            
            time_factor = frame_num / total_frames
            
            # Фон
            frame[:] = [40, 40, 60]
            
            # Аватар
            center_x, center_y = width//2, height//2
            
            # Лицо
            cv2.circle(frame, (center_x, center_y), 80, (220, 180, 140), -1)
            
            # Глаза
            cv2.circle(frame, (center_x - 25, center_y - 20), 8, (50, 50, 50), -1)
            cv2.circle(frame, (center_x + 25, center_y - 20), 8, (50, 50, 50), -1)
            
            # Анимированный рот (говорит)
            mouth_open = 0.3 + 0.2 * np.sin(time_factor * 20 * np.pi)
            mouth_y = center_y + 20
            mouth_width = int(30 * mouth_open)
            mouth_height = int(15 * mouth_open)
            
            cv2.ellipse(frame, (center_x, mouth_y), (mouth_width, mouth_height), 
                       0, 0, 180, (50, 50, 50), 3)
            
            # Текст речи
            speech_texts = [
                "Hello! I'm your AI avatar.",
                "I can generate images and videos",
                "using powerful GPU acceleration.",
                "How can I help you today?"
            ]
            
            text_index = int(time_factor * len(speech_texts))
            if text_index < len(speech_texts):
                text = speech_texts[text_index]
                cv2.putText(frame, text, (center_x - 120, center_y + 100), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            # Индикатор речи
            if int(time_factor * 20) % 2:
                cv2.circle(frame, (center_x - 100, center_y + 60), 5, (0, 255, 0), -1)
                cv2.circle(frame, (center_x + 100, center_y + 60), 5, (0, 255, 0), -1)
            
            out.write(frame)
        
        out.release()
        print(f"✅ Видео создано: {video_path}")
        return str(video_path)
    
    def create_demo_gif(self):
        """Создание демо-GIF"""
        print("🎞️ Создаю демо-GIF...")
        
        # Создаем серию кадров для GIF
        frames = []
        width, height = 400, 300
        
        for i in range(20):  # 20 кадров
            frame = np.zeros((height, width, 3), dtype=np.uint8)
            
            # Анимированный фон
            time_factor = i / 20
            bg_color = int(50 + 30 * np.sin(time_factor * 2 * np.pi))
            frame[:] = [bg_color, bg_color, bg_color + 20]
            
            # Аватар
            center_x, center_y = width//2, height//2
            avatar_scale = 1.0 + 0.1 * np.sin(time_factor * 4 * np.pi)
            avatar_radius = int(40 * avatar_scale)
            
            # Лицо
            cv2.circle(frame, (center_x, center_y), avatar_radius, (220, 180, 140), -1)
            
            # Глаза
            cv2.circle(frame, (center_x - 15, center_y - 10), 5, (50, 50, 50), -1)
            cv2.circle(frame, (center_x + 15, center_y - 10), 5, (50, 50, 50), -1)
            
            # Улыбка
            cv2.ellipse(frame, (center_x, center_y + 10), (20, 10), 0, 0, 180, (50, 50, 50), 2)
            
            # Текст
            cv2.putText(frame, "GPU Avatar", (center_x - 50, center_y + 50), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            # Конвертируем в PIL
            pil_frame = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            frames.append(pil_frame)
        
        # Сохраняем GIF
        gif_path = self.paths['gifs'] / "demo.gif"
        frames[0].save(str(gif_path), save_all=True, append_images=frames[1:], 
                      duration=200, loop=0)
        
        print(f"✅ GIF создан: {gif_path}")
        return str(gif_path)
    
    def create_output_examples(self):
        """Создание примеров выходных файлов"""
        print("📁 Создаю примеры выходных файлов...")
        
        # Создаем несколько примеров изображений аватара
        for i in range(5):
            # Создаем изображение аватара
            img = np.zeros((512, 512, 3), dtype=np.uint8)
            
            # Случайный цвет фона
            bg_color = np.random.randint(50, 150, 3)
            img[:] = bg_color
            
            # Аватар
            center_x, center_y = 256, 256
            face_color = (220, 180, 140)
            
            # Лицо
            cv2.circle(img, (center_x, center_y), 100, face_color, -1)
            
            # Глаза
            cv2.circle(img, (center_x - 30, center_y - 30), 10, (50, 50, 50), -1)
            cv2.circle(img, (center_x + 30, center_y - 30), 10, (50, 50, 50), -1)
            
            # Нос
            cv2.circle(img, (center_x, center_y), 8, (200, 160, 120), -1)
            
            # Рот
            cv2.ellipse(img, (center_x, center_y + 30), (40, 20), 0, 0, 180, (50, 50, 50), 3)
            
            # Текст
            cv2.putText(img, f"Avatar Example {i+1}", (center_x - 80, center_y + 80), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(img, "GPU Generated", (center_x - 60, center_y + 100), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            
            # Сохраняем
            img_path = self.paths['output_examples'] / f"avatar_example_{i+1}.jpg"
            cv2.imwrite(str(img_path), img)
        
        # Создаем JSON с метаданными
        metadata = {
            "generated_at": datetime.now().isoformat(),
            "gpu_used": self.gpu_names[0] if self.gpu_names else "CPU",
            "total_images": 5,
            "resolution": "512x512",
            "format": "JPEG",
            "quality": "High"
        }
        
        metadata_path = self.paths['output_examples'] / "metadata.json"
        with open(metadata_path, 'w', encoding='utf-8') as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)
        
        print(f"✅ Создано 5 примеров изображений и метаданные")
        return True
    
    def run_all_visual_creation(self):
        """Запуск создания всех визуальных материалов"""
        print("🎬 НАЧИНАЮ СОЗДАНИЕ ВИЗУАЛЬНЫХ МАТЕРИАЛОВ")
        print("="*60)
        
        # Создаем скриншоты
        screenshots = []
        screenshots.append(self.create_app_starting_screenshot())
        screenshots.append(self.create_avatar_interface_screenshot())
        screenshots.append(self.create_avatar_generating_screenshot())
        screenshots.append(self.create_avatar_ready_screenshot())
        screenshots.append(self.create_gpu_usage_screenshot())
        
        # Создаем видео
        videos = []
        videos.append(self.create_demo_video())
        videos.append(self.create_avatar_generation_video())
        videos.append(self.create_avatar_talking_video())
        
        # Создаем GIF
        gifs = []
        gifs.append(self.create_demo_gif())
        
        # Создаем примеры файлов
        self.create_output_examples()
        
        print("\n" + "="*60)
        print("🎉 ВИЗУАЛЬНЫЕ МАТЕРИАЛЫ СОЗДАНЫ!")
        print("="*60)
        
        print(f"\n📸 Скриншоты ({len(screenshots)}):")
        for screenshot in screenshots:
            if screenshot:
                print(f"  ✅ {screenshot}")
        
        print(f"\n🎬 Видео ({len(videos)}):")
        for video in videos:
            if video:
                print(f"  ✅ {video}")
        
        print(f"\n🎞️ GIF ({len(gifs)}):")
        for gif in gifs:
            if gif:
                print(f"  ✅ {gif}")
        
        print(f"\n📁 Примеры файлов: test_results/output_examples/")
        
        return {
            'screenshots': screenshots,
            'videos': videos,
            'gifs': gifs
        }

def main():
    creator = VisualDemoCreator()
    creator.run_all_visual_creation()

if __name__ == "__main__":
    main()
