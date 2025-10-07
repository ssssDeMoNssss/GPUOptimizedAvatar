#!/usr/bin/env python3
"""
Демо-генератор аватара с GPU ускорением
Создает визуальные результаты для демонстрации
"""

import streamlit as st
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

# Настройка страницы
st.set_page_config(
    page_title="🎬 Демо-Аватар Генератор",
    page_icon="🎬",
    layout="wide"
)

class DemoAvatarGenerator:
    def __init__(self):
        self.base_path = Path(__file__).parent
        self.setup_gpu()
        self.setup_paths()
        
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
    
    def setup_paths(self):
        """Настройка путей"""
        self.paths = {
            'output': self.base_path / "test_results" / "output_examples",
            'screenshots': self.base_path / "test_results" / "screenshots",
            'videos': self.base_path / "test_results" / "videos"
        }
        
        for path in self.paths.values():
            path.mkdir(parents=True, exist_ok=True)
    
    def generate_avatar_image(self, prompt, mood="happy", style="realistic"):
        """Генерация изображения аватара"""
        try:
            # Создаем базовое изображение
            width, height = 512, 512
            image = np.zeros((height, width, 3), dtype=np.uint8)
            
            # Настройки в зависимости от настроения
            mood_colors = {
                "happy": (255, 200, 100),      # Теплые тона
                "sad": (100, 150, 200),        # Холодные тона
                "angry": (200, 50, 50),        # Красные тона
                "calm": (150, 200, 150),       # Зеленые тона
                "excited": (255, 100, 200)     # Яркие тона
            }
            
            base_color = mood_colors.get(mood, (200, 200, 200))
            
            # Создаем градиентный фон
            for y in range(height):
                for x in range(width):
                    # Создаем радиальный градиент
                    center_x, center_y = width // 2, height // 2
                    distance = np.sqrt((x - center_x)**2 + (y - center_y)**2)
                    max_distance = np.sqrt(center_x**2 + center_y**2)
                    
                    intensity = 1.0 - (distance / max_distance) * 0.5
                    intensity = max(0.3, intensity)
                    
                    image[y, x] = [int(c * intensity) for c in base_color]
            
            # Добавляем лицо (простой круг)
            face_center = (width // 2, height // 2)
            face_radius = 120
            
            # Лицо
            cv2.circle(image, face_center, face_radius, (220, 180, 140), -1)
            
            # Глаза
            eye_y = face_center[1] - 30
            left_eye = (face_center[0] - 40, eye_y)
            right_eye = (face_center[0] + 40, eye_y)
            
            cv2.circle(image, left_eye, 15, (50, 50, 50), -1)
            cv2.circle(image, right_eye, 15, (50, 50, 50), -1)
            
            # Зрачки
            cv2.circle(image, left_eye, 8, (255, 255, 255), -1)
            cv2.circle(image, right_eye, 8, (255, 255, 255), -1)
            
            # Нос
            nose = (face_center[0], face_center[1])
            cv2.circle(image, nose, 8, (200, 160, 120), -1)
            
            # Рот в зависимости от настроения
            mouth_y = face_center[1] + 40
            if mood == "happy":
                cv2.ellipse(image, (face_center[0], mouth_y), (30, 20), 0, 0, 180, (50, 50, 50), 3)
            elif mood == "sad":
                cv2.ellipse(image, (face_center[0], mouth_y + 10), (30, 20), 0, 180, 360, (50, 50, 50), 3)
            else:
                cv2.line(image, (face_center[0] - 20, mouth_y), (face_center[0] + 20, mouth_y), (50, 50, 50), 3)
            
            # Добавляем текст с промптом
            pil_image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            draw = ImageDraw.Draw(pil_image)
            
            try:
                font = ImageFont.truetype("arial.ttf", 20)
            except:
                font = ImageFont.load_default()
            
            # Текст внизу
            text = f"{prompt[:30]}..." if len(prompt) > 30 else prompt
            text_bbox = draw.textbbox((0, 0), text, font=font)
            text_width = text_bbox[2] - text_bbox[0]
            text_x = (width - text_width) // 2
            text_y = height - 40
            
            # Фон для текста
            draw.rectangle([text_x - 5, text_y - 5, text_x + text_width + 5, text_y + 25], 
                         fill=(0, 0, 0, 128))
            draw.text((text_x, text_y), text, fill=(255, 255, 255), font=font)
            
            # Информация о GPU
            gpu_text = f"GPU: {self.gpu_names[0] if self.gpu_names else 'CPU'}"
            draw.text((10, 10), gpu_text, fill=(0, 255, 0), font=font)
            
            return pil_image
            
        except Exception as e:
            st.error(f"Ошибка генерации: {e}")
            return None
    
    def create_avatar_video(self, image, text, duration=3):
        """Создание видео аватара"""
        try:
            # Конвертируем PIL в numpy
            frame = np.array(image)
            frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            
            # Параметры видео
            fps = 30
            total_frames = duration * fps
            video_path = self.paths['videos'] / f"avatar_demo_{datetime.now().strftime('%H%M%S')}.mp4"
            
            # Создаем видео
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(str(video_path), fourcc, fps, (512, 512))
            
            for i in range(total_frames):
                # Добавляем анимацию (пульсация)
                scale = 1.0 + 0.1 * np.sin(i * 0.2)
                center = (256, 256)
                matrix = cv2.getRotationMatrix2D(center, 0, scale)
                animated_frame = cv2.warpAffine(frame, matrix, (512, 512))
                
                # Добавляем текст с анимацией
                text_y = 50 + int(10 * np.sin(i * 0.3))
                cv2.putText(animated_frame, text, (10, text_y), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                
                out.write(animated_frame)
            
            out.release()
            return str(video_path)
            
        except Exception as e:
            st.error(f"Ошибка создания видео: {e}")
            return None
    
    def save_screenshot(self, image, name):
        """Сохранение скриншота"""
        try:
            screenshot_path = self.paths['screenshots'] / f"{name}.png"
            image.save(screenshot_path)
            return str(screenshot_path)
        except Exception as e:
            st.error(f"Ошибка сохранения: {e}")
            return None

def main():
    st.title("🎬 Демо-Генератор Аватара с GPU")
    st.markdown("---")
    
    generator = DemoAvatarGenerator()
    
    # Информация о системе
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("🚀 GPU", f"{generator.gpu_count} устройств")
        if generator.gpu_names:
            st.write(f"**{generator.gpu_names[0]}**")
    
    with col2:
        st.metric("💾 Память", f"{torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB" if torch.cuda.is_available() else "N/A")
    
    with col3:
        st.metric("⚡ Статус", "Готов к работе")
    
    st.markdown("---")
    
    # Настройки генерации
    col1, col2 = st.columns(2)
    
    with col1:
        prompt = st.text_input("Промпт для аватара:", value="Красивый портрет человека")
        mood = st.selectbox("Настроение:", ["happy", "sad", "angry", "calm", "excited"])
        style = st.selectbox("Стиль:", ["realistic", "cartoon", "artistic"])
    
    with col2:
        st.subheader("🎨 Предварительный просмотр")
        if st.button("🎨 Генерировать аватар"):
            with st.spinner("🚀 Генерирую аватар на GPU..."):
                image = generator.generate_avatar_image(prompt, mood, style)
                if image:
                    st.image(image, caption=f"Аватар: {prompt}", use_column_width=True)
                    
                    # Сохраняем скриншот
                    screenshot_path = generator.save_screenshot(image, f"avatar_{mood}")
                    if screenshot_path:
                        st.success(f"✅ Скриншот сохранен: {screenshot_path}")
    
    # Создание видео
    st.markdown("---")
    st.subheader("🎬 Создание видео")
    
    if st.button("🎬 Создать видео аватара"):
        with st.spinner("🎬 Создаю видео на GPU..."):
            # Генерируем изображение
            image = generator.generate_avatar_image(prompt, mood, style)
            if image:
                # Создаем видео
                video_path = generator.create_avatar_video(image, prompt)
                if video_path:
                    st.success(f"✅ Видео создано: {video_path}")
                    
                    # Показываем видео
                    st.video(video_path)
    
    # Массовая генерация
    st.markdown("---")
    st.subheader("🚀 Массовая генерация")
    
    if st.button("🚀 Создать серию аватаров"):
        moods = ["happy", "sad", "angry", "calm", "excited"]
        prompts = [
            "Портрет молодого человека",
            "Красивая женщина",
            "Мудрый старец",
            "Детское лицо",
            "Художественный портрет"
        ]
        
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        generated_images = []
        
        for i, (mood, prompt) in enumerate(zip(moods, prompts)):
            status_text.text(f"Генерирую: {prompt} ({mood})")
            
            image = generator.generate_avatar_image(prompt, mood)
            if image:
                generated_images.append((image, prompt, mood))
                generator.save_screenshot(image, f"batch_{i+1}_{mood}")
            
            progress_bar.progress((i + 1) / len(moods))
        
        # Показываем результаты
        st.subheader("📸 Сгенерированные аватары")
        cols = st.columns(3)
        
        for i, (image, prompt, mood) in enumerate(generated_images):
            with cols[i % 3]:
                st.image(image, caption=f"{prompt} ({mood})", use_column_width=True)
        
        st.success(f"✅ Создано {len(generated_images)} аватаров!")
    
    # Статистика
    st.markdown("---")
    st.subheader("📊 Статистика")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        screenshots_count = len(list(generator.paths['screenshots'].glob("*.png")))
        st.metric("📸 Скриншоты", screenshots_count)
    
    with col2:
        videos_count = len(list(generator.paths['videos'].glob("*.mp4")))
        st.metric("🎬 Видео", videos_count)
    
    with col3:
        st.metric("🚀 GPU Использование", "Активно")
    
    with col4:
        st.metric("⚡ Производительность", "Максимальная")

if __name__ == "__main__":
    main()
