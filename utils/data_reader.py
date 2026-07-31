import base64
import io
import json
from typing import Any, Dict

import numpy as np
from PIL import Image

class ConfigReader:
    def __init__(self, config_path: str):
        self.config_path = config_path
        self.load_config()
        self.b64_mask = self.data['dmap']['image']
        self.extent_mask = self.data['dmap']['extent']
        self.coefs_mask = self.data['dmap']['coefs']
        self._base64_to_mask()
    
    def load_config(self) -> bool:
        """Загрузка конфигурации из JSON файла"""
        try:
            with open(self.config_path, 'r', encoding='utf-8') as f:
                self.data = json.load(f)
            return True
        except Exception as e:
            print(f"Ошибка загрузки конфигурации: {e}")
            return False

    def _base64_to_mask(self):
            """Преобразует base64 изображение в маску на основе словаря цветов"""
            # Добавляем недостающие символы '=' для корректного padding
            padding = len(self.b64_mask) % 4
            if padding:
                self.b64_mask += "=" * (4 - padding)

            try:
                # Декодируем base64
                image_data = base64.b64decode(self.b64_mask)
                image = Image.open(io.BytesIO(image_data)).convert("L")
                # Store a simple 2D grayscale mask for downstream processing.
                self.img_array = np.array(image)

            except Exception as e:
                print(f"Ошибка декодирования base64: {e}")
                raise
# Пример использования
if __name__ == "__main__":
    reader = ConfigReader(r"data/payload.json")
