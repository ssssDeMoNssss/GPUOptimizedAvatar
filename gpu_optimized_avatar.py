#!/usr/bin/env python3
"""
GPU-оптимизированный интерактивный веб-интерфейс для общения с аватаром
Максимальное использование RTX 3070 Ti + GTX 1080 Ti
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
import torch.nn.functional as F
from datetime import datetime
import logging
import threading
from concurrent.futures import ThreadPoolExecutor
import multiprocessing as mp

# GPU оптимизированные импорты
try:
    import cupy as cp
    CUPY_AVAILABLE = True
except ImportError:
    CUPY_AVAILABLE = False

# Настройка страницы
st.set_page_config(
    page_title="🚀 GPU-Оптимизированный Аватар",
    page_icon="🚀",
    layout="wide",
    initial_sidebar_state="expanded"
)

class GPUOptimizedAvatarInterface:
    def __init__(self):
        # Определяем базовый путь автоматически
        self.base_path = Path(__file__).parent
        self.setup_gpu()
        self.setup_paths()
        self.load_config()
        self.setup_session_state()
        self.setup_parallel_processing()

    def setup_gpu(self):
        """Настройка GPU для максимальной производительности"""
        if torch.cuda.is_available():
            # Настройка CUDA для максимальной производительности
            torch.backends.cudnn.benchmark = True
            torch.backends.cudnn.deterministic = False
            
            # Установка устройств
            self.device = torch.device('cuda:0')  # RTX 3070 Ti
            self.device_secondary = torch.device('cuda:1')  # GTX 1080 Ti
            
            # Инициализация CuPy
            if CUPY_AVAILABLE:
                try:
                    cp.cuda.Device(0).use()
                    self.cupy_available = True
                except:
                    self.cupy_available = False
            else:
                self.cupy_available = False
                
            self.gpu_count = torch.cuda.device_count()
            self.gpu_names = [torch.cuda.get_device_name(i) for i in range(self.gpu_count)]
        else:
            self.device = torch.device('cpu')
            self.device_secondary = torch.device('cpu')
            self.gpu_count = 0
            self.gpu_names = []
            self.cupy_available = False

    def setup_parallel_processing(self):
        """Настройка параллельной обработки"""
        self.cpu_cores = mp.cpu_count()
        self.max_workers = min(32, self.cpu_cores)  # Используем все ядра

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
            "avatar_name": "GPU-Аватар",
            "personality": "дружелюбный и умный помощник с GPU ускорением",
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
            },
            "gpu_settings": {
                "use_gpu": True,
                "primary_gpu": 0,
                "secondary_gpu": 1,
                "batch_size": 4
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
        if 'gpu_stats' not in st.session_state:
            st.session_state.gpu_stats = {
                'gpu_usage': 0,
                'memory_usage': 0,
                'processed_images': 0
            }

    def check_services_status(self):
        """Проверка статуса сервисов с GPU информацией"""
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
        services_status['cupy'] = self.cupy_available
        services_status['gpu_count'] = self.gpu_count
        services_status['gpu_names'] = self.gpu_names
        
        return services_status

    def get_gpu_memory_info(self):
        """Получение информации об использовании GPU памяти"""
        if torch.cuda.is_available():
            memory_info = {}
            for i in range(torch.cuda.device_count()):
                memory_info[f'gpu_{i}'] = {
                    'allocated': torch.cuda.memory_allocated(i) / 1e9,
                    'cached': torch.cuda.memory_reserved(i) / 1e9,
                    'total': torch.cuda.get_device_properties(i).total_memory / 1e9
                }
            return memory_info
        return {}

    def generate_response_ollama_parallel(self, message, model="llama2:7b"):
        """Параллельная генерация ответа через Ollama"""
        try:
            url = "http://localhost:11434/api/generate"
            
            personality_prompt = f"""Ты - {self.config['avatar_name']}, {self.config['personality']}. 
            Отвечай естественно, как живой человек. Используй эмоции и личный опыт в ответах.
            Помни предыдущий контекст разговора. Ты работаешь на мощном GPU сервере."""
            
            full_prompt = f"{personality_prompt}\n\nПользователь: {message}\nОтвет:"
            
            payload = {
                "model": model,
                "prompt": full_prompt,
                "stream": False,
                "options": {
                    "temperature": 0.8,
                    "top_p": 0.9,
                    "num_ctx": 2048,
                    "num_gpu": 1  # Используем GPU для LLM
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

    def enhance_image_gpu(self, image):
        """GPU-оптимизированное улучшение изображения"""
        try:
            if torch.cuda.is_available() and self.config['gpu_settings']['use_gpu']:
                # Конвертация в PyTorch tensor на GPU
                if isinstance(image, np.ndarray):
                    image_tensor = torch.from_numpy(image).permute(2, 0, 1).float().unsqueeze(0) / 255.0
                else:
                    image_tensor = torch.from_numpy(np.array(image)).permute(2, 0, 1).float().unsqueeze(0) / 255.0
                
                image_tensor = image_tensor.to(self.device)
                
                # GPU-ускоренное улучшение
                # Улучшение контраста
                enhanced = torch.clamp(image_tensor * 1.1, 0, 1)
                
                # Улучшение резкости
                kernel = torch.tensor([[-1, -1, -1], [-1, 9, -1], [-1, -1, -1]], dtype=torch.float32).view(1, 1, 3, 3).to(self.device)
                sharpened = F.conv2d(enhanced, kernel, padding=1)
                sharpened = torch.clamp(sharpened, 0, 1)
                
                # Смешивание оригинального и улучшенного
                final = 0.7 * enhanced + 0.3 * sharpened
                final = torch.clamp(final, 0, 1)
                
                # Конвертация обратно в PIL Image
                result_np = (final.squeeze(0).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
                return Image.fromarray(result_np)
            else:
                # Fallback на CPU
                return image
                
        except Exception as e:
            st.error(f"Ошибка GPU улучшения: {e}")
            return image

    def generate_avatar_image_gpu(self, prompt, mood="neutral"):
        """GPU-оптимизированная генерация изображения аватара"""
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
            
            full_prompt = f"portrait of person, {mood_addition}, {prompt}{lora_prompt}, high quality, detailed, 8k, gpu rendered"
            
            # Отправляем запрос в Stable Diffusion WebUI с GPU настройками
            url = "http://localhost:7860/sdapi/v1/txt2img"
            
            payload = {
                "prompt": full_prompt,
                "negative_prompt": "blurry, low quality, distorted, ugly, bad anatomy",
                "steps": self.config['image_generation']['steps'],
                "cfg_scale": self.config['image_generation']['cfg_scale'],
                "width": self.config['image_generation']['width'],
                "height": self.config['image_generation']['height'],
                "sampler_name": "Euler a",
                "batch_size": self.config['gpu_settings']['batch_size'],
                "n_iter": 1,
                "seed": -1,
                "enable_hr": True,  # High-res fix для лучшего качества
                "hr_scale": 1.5,
                "hr_upscaler": "R-ESRGAN 4x+"
            }
            
            response = requests.post(url, json=payload, timeout=120)  # Увеличиваем таймаут для GPU обработки
            
            if response.status_code == 200:
                result = response.json()
                if result.get('images'):
                    # Декодируем изображение
                    image_data = base64.b64decode(result['images'][0])
                    image = Image.open(io.BytesIO(image_data))
                    
                    # GPU-оптимизированное улучшение
                    enhanced_image = self.enhance_image_gpu(image)
                    
                    # Сохраняем изображение
                    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                    filename = f"gpu_avatar_{timestamp}_{mood}.png"
                    save_path = self.paths['generated_images'] / filename
                    enhanced_image.save(save_path)
                    
                    # Обновляем статистику GPU
                    with st.session_state.gpu_stats as stats:
                        stats['processed_images'] += 1
                    
                    return enhanced_image, str(save_path)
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

    def create_avatar_video_gpu(self, image_path, audio_text):
        """Создание видео с GPU ускорением (заглушка для Wav2Lip)"""
        # Здесь будет интеграция с Wav2Lip с GPU ускорением
        return f"GPU-ускоренное видео будет создано из {image_path} с текстом: {audio_text}"

def main():
    """Главная функция GPU-оптимизированного интерфейса"""
    avatar = GPUOptimizedAvatarInterface()
    
    # Заголовок
    st.title("🚀 GPU-Оптимизированный Интерактивный Аватар")
    st.markdown("---")
    
    # Проверка статуса сервисов
    services = avatar.check_services_status()
    
    # Боковая панель с настройками
    with st.sidebar:
        st.header("⚙️ GPU Настройки")
        
        # Статус сервисов
        st.subheader("📊 Статус сервисов")
        st.write("🤖 Ollama LLM:", "✅ Работает" if services['ollama'] else "❌ Недоступен")
        st.write("🎨 Stable Diffusion:", "✅ Работает" if services['stable_diffusion'] else "❌ Недоступен")
        st.write("🚀 CUDA:", "✅ Доступна" if services['cuda'] else "❌ Недоступна")
        st.write("🔥 CuPy:", "✅ Доступен" if services['cupy'] else "❌ Недоступен")
        
        # GPU информация
        if services['gpu_count'] > 0:
            st.subheader("🎮 GPU Информация")
            for i, gpu_name in enumerate(services['gpu_names']):
                st.write(f"GPU {i}: {gpu_name}")
            
            # Информация о памяти GPU
            memory_info = avatar.get_gpu_memory_info()
            if memory_info:
                st.subheader("💾 GPU Память")
                for gpu_id, info in memory_info.items():
                    st.write(f"{gpu_id.upper()}:")
                    st.write(f"  Использовано: {info['allocated']:.1f} GB")
                    st.write(f"  Кэш: {info['cached']:.1f} GB")
                    st.write(f"  Всего: {info['total']:.1f} GB")
        
        st.markdown("---")
        
        # Настройки аватара
        st.subheader("🎭 Настройки аватара")
        avatar_name = st.text_input("Имя аватара:", value=avatar.config['avatar_name'])
        
        personality = st.selectbox(
            "Характер:",
            ["дружелюбный и умный помощник с GPU ускорением", "серьезный консультант", "веселый друг", "мудрый наставник"],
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
        
        # GPU настройки
        st.subheader("🚀 GPU Настройки")
        use_gpu = st.checkbox("Использовать GPU", value=avatar.config['gpu_settings']['use_gpu'])
        batch_size = st.slider("Batch Size:", 1, 8, avatar.config['gpu_settings']['batch_size'])
        
        # Настройки генерации
        st.subheader("🎨 Настройки изображений")
        steps = st.slider("Шаги генерации:", 10, 50, avatar.config['image_generation']['steps'])
        cfg_scale = st.slider("CFG Scale:", 1.0, 20.0, avatar.config['image_generation']['cfg_scale'])
        
        # Обновляем конфигурацию
        avatar.config['avatar_name'] = avatar_name
        avatar.config['personality'] = personality
        avatar.config['image_generation']['steps'] = steps
        avatar.config['image_generation']['cfg_scale'] = cfg_scale
        avatar.config['gpu_settings']['use_gpu'] = use_gpu
        avatar.config['gpu_settings']['batch_size'] = batch_size
    
    # Основной интерфейс
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("💬 Чат с GPU-аватаром")
        
        # Область чата
        chat_container = st.container()
        with chat_container:
            for message in st.session_state.chat_history:
                if message['role'] == 'user':
                    st.markdown(f"**👤 Вы:** {message['content']}")
                else:
                    st.markdown(f"**🚀 {avatar.config['avatar_name']}:** {message['content']}")
        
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
                    with st.spinner("🚀 GPU думает..."):
                        response = avatar.generate_response_ollama_parallel(user_input)
                    
                    # Добавляем ответ аватара
                    st.session_state.chat_history.append({
                        'role': 'assistant',
                        'content': response,
                        'timestamp': datetime.now()
                    })
                    
                    # Очищаем поле ввода
                    st.rerun()
        
        with col_image:
            if st.button("🎨 GPU Генерация", disabled=not services['stable_diffusion']):
                if user_input:
                    with st.spinner("🚀 GPU создает изображение..."):
                        image, save_path = avatar.generate_avatar_image_gpu(user_input, current_mood)
                    
                    if image:
                        st.session_state.generated_images.append({
                            'image': image,
                            'path': save_path,
                            'prompt': user_input,
                            'mood': current_mood,
                            'timestamp': datetime.now(),
                            'gpu_processed': True
                        })
                        st.success(f"✅ GPU-изображение сохранено: {Path(save_path).name}")
                        st.rerun()
                    else:
                        st.error(f"❌ {save_path}")
        
        with col_clear:
            if st.button("🗑️ Очистить чат"):
                st.session_state.chat_history = []
                st.rerun()
    
    with col2:
        st.subheader("🖼️ GPU Галерея аватара")
        
        if st.session_state.generated_images:
            # Показываем последние сгенерированные изображения
            for i, img_data in enumerate(reversed(st.session_state.generated_images[-5:])):
                with st.expander(f"GPU Изображение {len(st.session_state.generated_images)-i}"):
                    st.image(img_data['image'], caption=f"Настроение: {img_data['mood']}")
                    st.write(f"**Промпт:** {img_data['prompt']}")
                    st.write(f"**Время:** {img_data['timestamp'].strftime('%H:%M:%S')}")
                    if img_data.get('gpu_processed'):
                        st.write("🚀 **GPU обработано**")
                    
                    # Кнопка создания видео
                    if st.button(f"🎬 GPU Видео", key=f"video_{i}"):
                        with st.spinner("🎬 GPU создает видео..."):
                            # Здесь будет интеграция с Wav2Lip
                            st.info("GPU-ускоренная функция создания видео в разработке...")
        else:
            st.info("Пока нет GPU-сгенерированных изображений")
            st.write("Используйте кнопку '🎨 GPU Генерация' в чате")
    
    # Нижняя панель со статистикой
    st.markdown("---")
    
    col_stat1, col_stat2, col_stat3, col_stat4, col_stat5 = st.columns(5)
    
    with col_stat1:
        st.metric("💬 Сообщений в чате", len(st.session_state.chat_history))
    
    with col_stat2:
        st.metric("🖼️ GPU Изображений", len(st.session_state.generated_images))
    
    with col_stat3:
        dataset_path = avatar.paths['dataset']
        dataset_count = len(list(dataset_path.glob("*.jpg"))) if dataset_path.exists() else 0
        st.metric("📸 Лиц в датасете", dataset_count)
    
    with col_stat4:
        lora_models = len(list(avatar.paths['models'].glob("*.safetensors")))
        st.metric("🤖 LoRA моделей", lora_models)
    
    with col_stat5:
        gpu_processed = sum(1 for img in st.session_state.generated_images if img.get('gpu_processed'))
        st.metric("🚀 GPU Обработано", gpu_processed)
    
    # Инструкции для пользователя
    if not any([services['ollama'], services['stable_diffusion']]):
        st.error("""
        ❌ **Сервисы не запущены!**
        
        Для работы GPU-аватара необходимо запустить:
        1. **Ollama**: `ollama serve`
        2. **Stable Diffusion WebUI**: запустите `webui-user.bat`
        
        Или используйте `start_avatar_fixed.bat` для автоматического запуска всех сервисов.
        """)
    elif not all([services['ollama'], services['stable_diffusion']]):
        st.warning("""
        ⚠️ **Некоторые сервисы недоступны**
        
        Проверьте статус сервисов в боковой панели и убедитесь, что они запущены.
        """)
    else:
        st.success("""
        ✅ **Все сервисы работают!**
        
        GPU-оптимизированный аватар готов к работе с максимальной производительностью!
        """)

if __name__ == "__main__":
    main()
