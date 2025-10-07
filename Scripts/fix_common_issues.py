#!/usr/bin/env python3
"""
Скрипт для исправления распространенных проблем в проекте аватара
"""

import os
import sys
import json
import shutil
from pathlib import Path
import subprocess

class AvatarFixer:
    def __init__(self):
        self.base_path = Path(__file__).parent.parent
        self.issues_found = []
        self.issues_fixed = []

    def check_python_version(self):
        """Проверка версии Python"""
        print("🐍 Проверка версии Python...")
        version = sys.version_info
        if version.major < 3 or (version.major == 3 and version.minor < 8):
            self.issues_found.append(f"Python версия {version.major}.{version.minor} слишком старая. Требуется 3.8+")
            return False
        else:
            print(f"  ✅ Python {version.major}.{version.minor}.{version.micro} подходит")
            return True

    def check_virtual_environment(self):
        """Проверка виртуального окружения"""
        print("🔧 Проверка виртуального окружения...")
        venv_path = self.base_path / "avatar_env"
        if not venv_path.exists():
            self.issues_found.append("Виртуальное окружение не найдено")
            print("  ❌ Виртуальное окружение не найдено")
            return False
        else:
            print("  ✅ Виртуальное окружение найдено")
            return True

    def check_required_directories(self):
        """Проверка необходимых директорий"""
        print("📁 Проверка структуры директорий...")
        required_dirs = [
            "MyPhotos", "Processing", "Models", "Avatar", 
            "Voice", "Logs", "Scripts"
        ]
        
        missing_dirs = []
        for dir_name in required_dirs:
            dir_path = self.base_path / dir_name
            if not dir_path.exists():
                missing_dirs.append(dir_name)
                print(f"  ❌ Отсутствует папка: {dir_name}")
            else:
                print(f"  ✅ Папка найдена: {dir_name}")
        
        if missing_dirs:
            self.issues_found.append(f"Отсутствуют папки: {', '.join(missing_dirs)}")
            return False
        return True

    def create_missing_directories(self):
        """Создание отсутствующих директорий"""
        print("📁 Создание отсутствующих директорий...")
        required_dirs = [
            "MyPhotos", "Processing", "Processing/dataset", "Processing/temp",
            "Models", "Models/LoRA", "Models/Checkpoints",
            "Avatar", "Avatar/Images", "Avatar/Videos", "Avatar/Audio",
            "Voice", "Voice/Samples", "Logs"
        ]
        
        for dir_name in required_dirs:
            dir_path = self.base_path / dir_name
            if not dir_path.exists():
                dir_path.mkdir(parents=True, exist_ok=True)
                print(f"  ✅ Создана папка: {dir_name}")
                self.issues_fixed.append(f"Создана папка: {dir_name}")

    def check_config_file(self):
        """Проверка и исправление config.json"""
        print("⚙️ Проверка конфигурации...")
        config_path = self.base_path / "config.json"
        
        if not config_path.exists():
            print("  ❌ Файл config.json не найден")
            self.issues_found.append("Отсутствует config.json")
            return False
        
        try:
            with open(config_path, 'r', encoding='utf-8') as f:
                config = json.load(f)
            
            # Проверяем, что пути относительные
            paths = config.get('paths', {})
            for key, path in paths.items():
                if 'C:' in str(path) or '\\' in str(path):
                    print(f"  ⚠️  Обнаружен абсолютный путь: {key} = {path}")
                    self.issues_found.append(f"Абсолютный путь в config.json: {key}")
            
            print("  ✅ Конфигурация загружена")
            return True
            
        except Exception as e:
            print(f"  ❌ Ошибка чтения config.json: {e}")
            self.issues_found.append(f"Ошибка config.json: {e}")
            return False

    def check_requirements(self):
        """Проверка requirements.txt"""
        print("📦 Проверка requirements.txt...")
        req_path = self.base_path / "requirements.txt"
        
        if not req_path.exists():
            print("  ❌ requirements.txt не найден")
            self.issues_found.append("Отсутствует requirements.txt")
            return False
        
        print("  ✅ requirements.txt найден")
        return True

    def check_batch_files(self):
        """Проверка .bat файлов"""
        print("🔧 Проверка .bat файлов...")
        batch_files = [
            "start_avatar.bat", "process_photos.bat", "install.bat"
        ]
        
        for batch_file in batch_files:
            file_path = self.base_path / batch_file
            if not file_path.exists():
                print(f"  ❌ Отсутствует: {batch_file}")
                self.issues_found.append(f"Отсутствует {batch_file}")
            else:
                print(f"  ✅ Найден: {batch_file}")

    def fix_path_issues(self):
        """Исправление проблем с путями"""
        print("🛠️ Исправление проблем с путями...")
        
        # Исправляем config.json если нужно
        config_path = self.base_path / "config.json"
        if config_path.exists():
            try:
                with open(config_path, 'r', encoding='utf-8') as f:
                    config = json.load(f)
                
                # Заменяем абсолютные пути на относительные
                paths = config.get('paths', {})
                updated = False
                for key, path in paths.items():
                    if 'C:' in str(path) or '\\' in str(path):
                        # Извлекаем только имя папки
                        folder_name = Path(path).name
                        paths[key] = folder_name
                        updated = True
                        print(f"  ✅ Исправлен путь: {key} -> {folder_name}")
                
                if updated:
                    with open(config_path, 'w', encoding='utf-8') as f:
                        json.dump(config, f, indent=4, ensure_ascii=False)
                    self.issues_fixed.append("Исправлены пути в config.json")
                
            except Exception as e:
                print(f"  ❌ Ошибка исправления config.json: {e}")

    def check_python_imports(self):
        """Проверка импортов Python"""
        print("🐍 Проверка Python импортов...")
        
        # Проверяем основные модули
        modules_to_check = [
            'torch', 'cv2', 'numpy', 'PIL', 'streamlit', 
            'requests', 'mediapipe', 'tqdm'
        ]
        
        missing_modules = []
        for module in modules_to_check:
            try:
                __import__(module)
                print(f"  ✅ {module}")
            except ImportError:
                missing_modules.append(module)
                print(f"  ❌ {module}")
        
        if missing_modules:
            self.issues_found.append(f"Отсутствуют модули: {', '.join(missing_modules)}")
            return False
        return True

    def generate_fix_report(self):
        """Генерация отчета об исправлениях"""
        print("\n" + "="*60)
        print("📊 ОТЧЕТ ОБ ИСПРАВЛЕНИИ ПРОБЛЕМ")
        print("="*60)
        
        if self.issues_found:
            print(f"\n❌ Найдено проблем: {len(self.issues_found)}")
            for i, issue in enumerate(self.issues_found, 1):
                print(f"  {i}. {issue}")
        else:
            print("\n✅ Проблем не найдено!")
        
        if self.issues_fixed:
            print(f"\n✅ Исправлено проблем: {len(self.issues_fixed)}")
            for i, fix in enumerate(self.issues_fixed, 1):
                print(f"  {i}. {fix}")
        
        print("\n📋 РЕКОМЕНДАЦИИ:")
        if self.issues_found:
            print("  1. Установите отсутствующие зависимости: pip install -r requirements.txt")
            print("  2. Создайте виртуальное окружение: python -m venv avatar_env")
            print("  3. Активируйте окружение: avatar_env\\Scripts\\activate.bat")
            print("  4. Переустановите зависимости в окружении")
        else:
            print("  🎉 Система готова к работе!")
            print("  🚀 Запустите: start_avatar.bat")

    def run_all_checks(self):
        """Запуск всех проверок"""
        print("🔍 ДИАГНОСТИКА СИСТЕМЫ АВАТАРА")
        print("="*60)
        
        self.check_python_version()
        self.check_virtual_environment()
        self.check_required_directories()
        self.create_missing_directories()
        self.check_config_file()
        self.check_requirements()
        self.check_batch_files()
        self.fix_path_issues()
        self.check_python_imports()
        
        self.generate_fix_report()

def main():
    """Главная функция"""
    fixer = AvatarFixer()
    fixer.run_all_checks()
    
    input("\nНажмите Enter для завершения...")

if __name__ == "__main__":
    main()
