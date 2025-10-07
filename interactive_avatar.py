#!/usr/bin/env python3
"""
Интерактивный веб-интерфейс для общения с аватаром
Объединяет генерацию изображений, синтез речи и чат-бота
"""

import streamlit as st
import requests
import json
import os
import cv2
import numpy as np
from PIL import Image
import base64
import io
from pathlib import Path
import time
import torch
from datetime import datetime
import logging

# Настройка страницы
st.set_page_config(
    page_title="🤖 Мой Интерактивный Аватар",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

class AvatarInterface:
    def __init__(self):
        # Определяем базовый путь автоматически
        self.base_path = Path(__file__).parent
        self.setup_paths()
        self.load_config()
        self.setup_session_state()

    def setup_paths(self):
        """Настройка путей"""
        self.paths = {
            'generated_images': self.base_path / "Avatar/Images",
            'generated_videos': self.base_path / "Avatar/Videos", 
            'generated_audio': self.base_path / "Avatar/Audio",
            'dataset': self.base_path / "Processing/dataset",
            'models': self.base_path / "Models/LoRA"
        }
        
        for path in self.paths.values():
            path.mkdir(parents=True, exist_ok=True)

    def load_config(self):
        """Загрузка конфигурации"""
        config_path = self.base_path / "config.json"
        if config_path.exists():
            with open(config_path, 'r', encoding='utf-8') as f:
                self.config = json.load(f)
        else:
            self.config = self.get_default_config()

    def get_default_config(self):
        """Конфигурация по умолчанию"""
        return {
            "avatar_name": "Мой Аватар",
            "personality": "дружелюбный и умный помощник",
            "voice_settings": {
                "speed": 1.0,
                "pitch": 1.0,
                "emotion": "neutral"
            },
            "image_generation": {
                "model": "stable-diffusion",
                "steps": 25,
                "cfg_scale": 7.5,
                "width": 512,
                "height": 512
            }
        }

    def setup_session_state(self):
        """Инициализация состояния сессии"""
        if 'chat_history' not in st.session_state:
            st.session_state.chat_history = []
        if 'generated_images' not in st.session_state:
            st.session_state.generated_images = []
        if 'current_mood' not in st.session_state:
            st.session_state.current_mood = "happy"

    def check_services_status(self):
        """Проверка статуса сервисов"""
        services_status = {}
        
        # Проверка Ollama
        try:
            response = requests.get("http://localhost:11434/api/tags", timeout=3)
            services_status['ollama'] = response.status_code == 200
        except:
            services_status['ollama'] = False
        
        # Проверка Stable Diffusion WebUI
        try:
            response = requests.get("http://localhost:7860", timeout=3)
            services_status['stable_diffusion'] = response.status_code == 200
        except:
            services_status['stable_diffusion'] = False
        
        # Проверка CUDA
        services_status['cuda'] = torch.cuda.is_available()
        
        return services_status

    def generate_response_ollama(self, message, model="llama2:7b"):
        """Генерация ответа через Ollama"""
        try:
            url = "http://localhost:11434/api/generate"
            
            personality_prompt = f"""Ты - {self.config['avatar_name']}, {self.config['personality']}. 
            Отвечай естественно, как живой человек. Используй эмоции и личный опыт в ответах.
            Помни предыдущий контекст разговора."""
            
            full_prompt = f"{personality_prompt}\n\nПользователь: {message}\nОтвет:"
            
            payload = {
                "model": model,
                "prompt": full_prompt,
                "stream": False,
                "options": {
                    "temperature": 0.8,
                    "top_p": 0.9,
                    "num_ctx": 2048
                }
            }
            
            response = requests.post(url, json=payload, timeout=30)
            
            if response.status_code == 200:
                result = response.json()
                response_text = result.get('response', 'Извините, не смог сгенерировать ответ.')
                # Ограничиваем длину ответа
                if len(response_text) > 1000:
                    response_text = response_text[:1000] + "..."
                return response_text
            else:
                return f"Ошибка генерации ответа: {response.status_code}"
                
        except requests.exceptions.ConnectionError:
            return "❌ Не удается подключиться к Ollama. Убедитесь, что сервер запущен."
        except requests.exceptions.Timeout:
            return "⏱️ Превышено время ожидания ответа от Ollama."
        except Exception as e:
            return f"Ошибка связи с Ollama: {str(e)}"

    def generate_avatar_image(self, prompt, mood="neutral"):
        """Генерация изображения аватара"""
        try:
            # Проверяем, есть ли LoRA модель
            lora_files = list(self.paths['models'].glob("*.safetensors"))
            lora_prompt = ""
            
            if lora_files:
                lora_name = lora_files[0].stem
                lora_prompt = f", <lora:{lora_name}:0.8>"
            
            # Формируем промпт в зависимости от настроения
            mood_prompts = {
                "happy": "smiling, cheerful, bright lighting, warm colors",
                "sad": "melancholic, soft lighting, muted colors", 
                "angry": "serious expression, dramatic lighting",
                "excited": "energetic, dynamic pose, vibrant colors",
                "calm": "peaceful, serene expression, soft lighting"
            }
            
            mood_addition = mood_prompts.get(mood, "natural expression")
            
            full_prompt = f"portrait of person, {mood_addition}, {prompt}{lora_prompt}, high quality, detailed, 8k"
            
            # Отправляем запрос в Stable Diffusion WebUI
            url = "http://localhost:7860/sdapi/v1/txt2img"
            
            payload = {
                "prompt": full_prompt,
                "negative_prompt": "blurry, low quality, distorted, ugly, bad anatomy",
                "steps": self.config['image_generation']['steps'],
                "cfg_scale": self.config['image_generation']['cfg_scale'],
                "width": self.config['image_generation']['width'],
                "height": self.config['image_generation']['height'],
                "sampler_name": "Euler a",
                "batch_size": 1,
                "n_iter": 1,
                "seed": -1
            }
            
            response = requests.post(url, json=payload, timeout=60)
            
            if response.status_code == 200:
                result = response.json()
                if result.get('images'):
                    # Декодируем изображение
                    image_data = base64.b64decode(result['images'][0])
                    image = Image.open(io.BytesIO(image_data))
                    
                    # Сохраняем изображение
                    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                    filename = f"avatar_{timestamp}_{mood}.png"
                    save_path = self.paths['generated_images'] / filename
                    image.save(save_path)
                    
                    return image, str(save_path)
                else:
                    return None, "Не удалось сгенерировать изображение"
            else:
                return None, f"Ошибка API: {response.status_code}"
                
        except requests.exceptions.ConnectionError:
            return None, "❌ Не удается подключиться к Stable Diffusion WebUI. Убедитесь, что сервер запущен."
        except requests.exceptions.Timeout:
            return None, "⏱️ Превышено время ожидания генерации изображения."
        except Exception as e:
            return None, f"Ошибка генерации изображения: {str(e)}"

    def create_avatar_video(self, image_path, audio_text):
        """Создание видео с синхронизацией губ (заглушка для Wav2Lip)"""
        # Здесь будет интеграция с Wav2Lip
        # Пока возвращаем заглушку
        return f"Видео будет создано из {image_path} с текстом: {audio_text}"

def main():
    """Главная функция интерфейса"""
    avatar = AvatarInterface()
    
    # Заголовок
    st.title("🤖 Мой Интерактивный Аватар")
    st.markdown("---")
    
    # Проверка статуса сервисов
    services = avatar.check_services_status()
    
    # Боковая панель с настройками
    with st.sidebar:
        st.header("⚙️ Настройки")
        
        # Статус сервисов
        st.subheader("📊 Статус сервисов")
        st.write("🤖 Ollama LLM:", "✅ Работает" if services['ollama'] else "❌ Недоступен")
        st.write("🎨 Stable Diffusion:", "✅ Работает" if services['stable_diffusion'] else "❌ Недоступен")
        st.write("🚀 CUDA:", "✅ Доступна" if services['cuda'] else "❌ Недоступна")
        
        st.markdown("---")
        
        # Настройки аватара
        st.subheader("🎭 Настройки аватара")
        avatar_name = st.text_input("Имя аватара:", value=avatar.config['avatar_name'])
        
        personality = st.selectbox(
            "Характер:",
            ["дружелюбный и умный помощник", "серьезный консультант", "веселый друг", "мудрый наставник"],
            index=0
        )
        
        current_mood = st.selectbox(
            "Текущее настроение:",
            ["happy", "calm", "excited", "sad", "angry"],
            index=0,
            format_func=lambda x: {"happy": "😊 Радостный", "calm": "😌 Спокойный", 
                                 "excited": "🤩 Воодушевленный", "sad": "😔 Грустный", 
                                 "angry": "😠 Сердитый"}[x]
        )
        
        st.session_state.current_mood = current_mood
        
        st.markdown("---")
        
        # Настройки генерации
        st.subheader("🎨 Настройки изображений")
        steps = st.slider("Шаги генерации:", 10, 50, avatar.config['image_generation']['steps'])
        cfg_scale = st.slider("CFG Scale:", 1.0, 20.0, avatar.config['image_generation']['cfg_scale'])
        
        # Обновляем конфигурацию
        avatar.config['avatar_name'] = avatar_name
        avatar.config['personality'] = personality
        avatar.config['image_generation']['steps'] = steps
        avatar.config['image_generation']['cfg_scale'] = cfg_scale
    
    # Основной интерфейс
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("💬 Чат с аватаром")
        
        # Область чата
        chat_container = st.container()
        with chat_container:
            for message in st.session_state.chat_history:
                if message['role'] == 'user':
                    st.markdown(f"**👤 Вы:** {message['content']}")
                else:
                    st.markdown(f"**🤖 {avatar.config['avatar_name']}:** {message['content']}")
        
        # Поле ввода сообщения
        user_input = st.text_input("Напишите сообщение:", key="user_input")
        
        col_send, col_image, col_clear = st.columns([1, 1, 1])
        
        with col_send:
            if st.button("📤 Отправить", disabled=not services['ollama']):
                if user_input:
                    # Добавляем сообщение пользователя
                    st.session_state.chat_history.append({
                        'role': 'user',
                        'content': user_input,
                        'timestamp': datetime.now()
                    })
                    
                    # Генерируем ответ
                    with st.spinner("🤖 Думаю..."):
                        response = avatar.generate_response_ollama(user_input)
                    
                    # Добавляем ответ аватара
                    st.session_state.chat_history.append({
                        'role': 'assistant',
                        'content': response,
                        'timestamp': datetime.now()
                    })
                    
                    # Очищаем поле ввода
                    st.rerun()
        
        with col_image:
            if st.button("🎨 Генерировать образ", disabled=not services['stable_diffusion']):
                if user_input:
                    with st.spinner("🎨 Создаю изображение..."):
                        image, save_path = avatar.generate_avatar_image(user_input, current_mood)
                    
                    if image:
                        st.session_state.generated_images.append({
                            'image': image,
                            'path': save_path,
                            'prompt': user_input,
                            'mood': current_mood,
                            'timestamp': datetime.now()
                        })
                        st.success(f"✅ Изображение сохранено: {Path(save_path).name}")
                        st.rerun()
                    else:
                        st.error(f"❌ {save_path}")
        
        with col_clear:
            if st.button("🗑️ Очистить чат"):
                st.session_state.chat_history = []
                st.rerun()
    
    with col2:
        st.subheader("🖼️ Галерея аватара")
        
        if st.session_state.generated_images:
            # Показываем последние сгенерированные изображения
            for i, img_data in enumerate(reversed(st.session_state.generated_images[-5:])):
                with st.expander(f"Изображение {len(st.session_state.generated_images)-i}"):
                    st.image(img_data['image'], caption=f"Настроение: {img_data['mood']}")
                    st.write(f"**Промпт:** {img_data['prompt']}")
                    st.write(f"**Время:** {img_data['timestamp'].strftime('%H:%M:%S')}")
                    
                    # Кнопка создания видео
                    if st.button(f"🎬 Создать видео", key=f"video_{i}"):
                        with st.spinner("🎬 Создаю видео..."):
                            # Здесь будет интеграция с Wav2Lip
                            st.info("Функция создания видео в разработке...")
        else:
            st.info("Пока нет сгенерированных изображений")
            st.write("Используйте кнопку '🎨 Генерировать образ' в чате")
    
    # Нижняя панель со статистикой
    st.markdown("---")
    
    col_stat1, col_stat2, col_stat3, col_stat4 = st.columns(4)
    
    with col_stat1:
        st.metric("💬 Сообщений в чате", len(st.session_state.chat_history))
    
    with col_stat2:
        st.metric("🖼️ Изображений создано", len(st.session_state.generated_images))
    
    with col_stat3:
        dataset_path = avatar.paths['dataset']
        dataset_count = len(list(dataset_path.glob("*.jpg"))) if dataset_path.exists() else 0
        st.metric("📸 Лиц в датасете", dataset_count)
    
    with col_stat4:
        lora_models = len(list(avatar.paths['models'].glob("*.safetensors")))
        st.metric("🤖 LoRA моделей", lora_models)
    
    # Инструкции для пользователя
    if not any(services.values()):
        st.error("""
        ❌ **Сервисы не запущены!**
        
        Для работы аватара необходимо запустить:
        1. **Ollama**: `ollama serve`
        2. **Stable Diffusion WebUI**: запустите `webui-user.bat`
        
        Или используйте `start_avatar.bat` для автоматического запуска всех сервисов.
        """)
    elif not all(services.values()):
        st.warning("""
        ⚠️ **Некоторые сервисы недоступны**
        
        Проверьте статус сервисов в боковой панели и убедитесь, что они запущены.
        """)

# Дополнительные страницы
def show_dataset_info():
    """Страница с информацией о датасете"""
    st.title("📊 Информация о датасете")
    
    avatar = AvatarInterface()
    dataset_path = avatar.paths['dataset']
    
    if not dataset_path.exists():
        st.warning("Датасет не найден. Запустите обработку фотографий.")
        return
    
    # Статистика файлов
    jpg_files = list(dataset_path.glob("*.jpg"))
    json_files = list(dataset_path.glob("*.json"))
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("🖼️ Изображений лиц", len(jpg_files))
    
    with col2:
        st.metric("📄 Файлов метаданных", len(json_files))
    
    with col3:
        total_size = sum(f.stat().st_size for f in jpg_files) / (1024**2)
        st.metric("💾 Размер датасета", f"{total_size:.1f} MB")
    
    # Показываем примеры изображений
    st.subheader("🖼️ Примеры из датасета")
    
    if jpg_files:
        # Показываем случайные 12 изображений
        import random
        sample_files = random.sample(jpg_files, min(12, len(jpg_files)))
        
        cols = st.columns(4)
        for i, img_file in enumerate(sample_files):
            with cols[i % 4]:
                img = Image.open(img_file)
                st.image(img, caption=img_file.name, width=150)
    else:
        st.info("В датасете пока нет изображений")

def show_training_page():
    """Страница обучения LoRA"""
    st.title("🎓 Обучение LoRA модели")
    
    avatar = AvatarInterface()
    
    st.markdown("""
    Эта страница для настройки и запуска обучения LoRA модели на вашем датасете лиц.
    """)
    
    # Настройки обучения
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("⚙️ Параметры обучения")
        
        network_rank = st.slider("Network Rank:", 8, 128, 32)
        network_alpha = st.slider("Network Alpha:", 8, 128, 32)
        learning_rate = st.number_input("Learning Rate:", 0.0001, 0.01, 0.001, format="%.4f")
        max_steps = st.number_input("Max Training Steps:", 500, 5000, 1500)
        batch_size = st.selectbox("Batch Size:", [1, 2, 4, 8], index=2)
        
    with col2:
        st.subheader("📊 Информация о датасете")
        
        dataset_path = avatar.paths['dataset']
        if dataset_path.exists():
            jpg_count = len(list(dataset_path.glob("*.jpg")))
            st.write(f"🖼️ Изображений для обучения: {jpg_count}")
            
            if jpg_count > 0:
                estimated_time = (max_steps * batch_size * 0.5) / 60  # примерная оценка
                st.write(f"⏱️ Примерное время обучения: {estimated_time:.1f} минут")
                
                if st.button("🚀 Начать обучение LoRA"):
                    st.info("Функция обучения в разработке. Используйте Kohya_ss для обучения.")
            else:
                st.warning("Недостаточно изображений для обучения")
        else:
            st.error("Датасет не найден. Сначала обработайте фотографии.")

# Навигация
def main_app():
    """Основное приложение с навигацией"""
    st.sidebar.title("🧭 Навигация")
    
    pages = {
        "🏠 Главная": main,
        "📊 Датасет": show_dataset_info, 
        "🎓 Обучение": show_training_page
    }
    
    selected_page = st.sidebar.radio("Выберите страницу:", list(pages.keys()))
    
    # Запускаем выбранную страницу
    pages[selected_page]()

if __name__ == "__main__":
    main_app()
