#!/usr/bin/env python3
"""
Скрипт для тестирования всех компонентов системы аватара
"""

import torch
import cv2
import numpy as np
import requests
import subprocess
import sys
from pathlib import Path

class SystemTester:
    def __init__(self):
        self.results = {}

    def test_pytorch_cuda(self):
        """Тест PyTorch и CUDA"""
        print("🧪 Тестирование PyTorch и CUDA...")

        try:
            cuda_available = torch.cuda.is_available()
            device_count = torch.cuda.device_count()

            self.results['pytorch'] = {
                'cuda_available': cuda_available,
                'device_count': device_count,
                'devices': []
            }

            if cuda_available:
                for i in range(device_count):
                    device_name = torch.cuda.get_device_name(i)
                    memory = torch.cuda.get_device_properties(i).total_memory / 1e9
                    self.results['pytorch']['devices'].append({
                        'id': i,
                        'name': device_name,
                        'memory_gb': round(memory, 1)
                    })
                    print(f"  ✅ GPU {i}: {device_name} ({round(memory, 1)} GB)")
            else:
                print("  ❌ CUDA недоступна!")

        except Exception as e:
            print(f"  ❌ Ошибка PyTorch: {e}")
            self.results['pytorch'] = {'error': str(e)}

    def test_opencv(self):
        """Тест OpenCV"""
        print("🧪 Тестирование OpenCV...")

        try:
            # Создаем тестовое изображение
            test_img = cv2.imread('test_image.jpg') if Path('test_image.jpg').exists() else None

            # Тест создания изображения
            blank_img = np.zeros((100, 100, 3), dtype=np.uint8)

            self.results['opencv'] = {
                'version': cv2.__version__,
                'working': True
            }
            print(f"  ✅ OpenCV {cv2.__version__} работает!")

        except Exception as e:
            print(f"  ❌ Ошибка OpenCV: {e}")
            self.results['opencv'] = {'error': str(e)}

    def test_face_libraries(self):
        """Тест библиотек для работы с лицами"""
        print("🧪 Тестирование библиотек распознавания лиц...")

        # Тест MediaPipe (основная библиотека)
        try:
            import mediapipe as mp
            self.results['mediapipe'] = {
                'available': True,
                'version': getattr(mp, '__version__', 'unknown')
            }
            print("  ✅ MediaPipe доступен")
        except Exception as e:
            print(f"  ❌ MediaPipe: {e}")
            self.results['mediapipe'] = {'error': str(e)}

        # Тест face_recognition (опциональная)
        try:
            import face_recognition
            self.results['face_recognition'] = {
                'available': True,
                'version': getattr(face_recognition, '__version__', 'unknown')
            }
            print("  ✅ face_recognition доступен")
        except ImportError:
            print("  ℹ️  face_recognition не установлен (опционально)")
            self.results['face_recognition'] = {'available': False, 'note': 'optional'}
        except Exception as e:
            print(f"  ❌ face_recognition: {e}")
            self.results['face_recognition'] = {'error': str(e)}

        # Тест InsightFace (опциональная)
        try:
            import insightface
            self.results['insightface'] = {'available': True}
            print("  ✅ InsightFace доступен")
        except ImportError:
            print("  ℹ️  InsightFace не установлен (опционально)")
            self.results['insightface'] = {'available': False, 'note': 'optional'}
        except Exception as e:
            print(f"  ❌ InsightFace: {e}")
            self.results['insightface'] = {'error': str(e)}

    def test_ollama(self):
        """Тест Ollama LLM"""
        print("🧪 Тестирование Ollama...")

        try:
            response = requests.get("http://localhost:11434/api/tags", timeout=5)
            if response.status_code == 200:
                models = response.json().get('models', [])
                self.results['ollama'] = {
                    'available': True,
                    'models': [model['name'] for model in models]
                }
                print(f"  ✅ Ollama работает! Доступно моделей: {len(models)}")
            else:
                print("  ❌ Ollama недоступен")
                self.results['ollama'] = {'available': False}
        except Exception as e:
            print(f"  ❌ Ошибка Ollama: {e}")
            self.results['ollama'] = {'error': str(e)}

    def test_streamlit(self):
        """Тест Streamlit"""
        print("🧪 Тестирование Streamlit...")

        try:
            import streamlit as st
            self.results['streamlit'] = {
                'available': True,
                'version': st.__version__
            }
            print(f"  ✅ Streamlit {st.__version__} доступен")
        except Exception as e:
            print(f"  ❌ Streamlit: {e}")
            self.results['streamlit'] = {'error': str(e)}

    def generate_report(self):
        """Генерация отчета о тестировании"""
        print("\n" + "="*50)
        print("📊 ОТЧЕТ О ТЕСТИРОВАНИИ СИСТЕМЫ")
        print("="*50)

        total_tests = len(self.results)
        passed_tests = sum(1 for r in self.results.values() if 'error' not in r)

        print(f"\n🎯 Общая статистика:")
        print(f"   Всего тестов: {total_tests}")
        print(f"   Пройдено: {passed_tests}")
        print(f"   Не пройдено: {total_tests - passed_tests}")
        print(f"   Успешность: {(passed_tests/total_tests)*100:.1f}%")

        print("\n📋 Детальные результаты:")
        for component, result in self.results.items():
            status = "✅" if 'error' not in result else "❌"
            print(f"   {status} {component.upper()}")

        # Рекомендации
        if passed_tests < total_tests:
            print("\n⚠️  РЕКОМЕНДАЦИИ:")
            for component, result in self.results.items():
                if 'error' in result:
                    print(f"   🔧 Исправьте {component}: {result['error']}")

        if passed_tests == total_tests:
            print("\n🎉 Все компоненты работают! Система готова к использованию!")

    def run_all_tests(self):
        """Запуск всех тестов"""
        print("🧪 НАЧАЛО ТЕСТИРОВАНИЯ СИСТЕМЫ АВАТАРА")
        print("="*50)

        self.test_pytorch_cuda()
        self.test_opencv()
        self.test_face_libraries()
        self.test_ollama()
        self.test_streamlit()

        self.generate_report()

if __name__ == "__main__":
    tester = SystemTester()
    tester.run_all_tests()
