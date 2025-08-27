import subprocess
import threading
import cv2
import numpy as np
from queue import Queue
import time

class NikonVideoStream:
    """
    Класс для получения видеопотока с DSLR-камеры Nikon через gphoto2.
    Работает в отдельном потоке, чтобы не блокировать основную программу.
    Включает Live View программно перед началом захвата.
    """
    def __init__(self):
        # Используем stdbuf для отключения буферизации, это решило проблему с "потерей соединения"
        self.capture_movie_cmd = ["stdbuf", "-o0", "gphoto2", "--capture-movie", "--stdout"]
        self.enable_live_view_cmd = ["gphoto2", "--set-config", "viewfinder=1"]
        self.disable_live_view_cmd = ["gphoto2", "--set-config", "viewfinder=0"]
        
        self.process = None
        self.thread = None
        self.frame_queue = Queue(maxsize=2)
        self._is_running = False

    def start(self):
        """Запускает процесс gphoto2 и поток для чтения кадров."""
        try:
            print("Активация режима Live View на камере...")
            subprocess.run(self.enable_live_view_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            print("Live View активирован (или уже был активен).")
            time.sleep(1) 
            
            self.process = subprocess.Popen(self.capture_movie_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=10**8)
            self._is_running = True
            
            self.thread = threading.Thread(target=self._read_stream, daemon=True)
            self.thread.start()
            print("Источник видео с Nikon запущен.")
            return True
            
        except FileNotFoundError:
            print("ОШИБКА: команда 'gphoto2' или 'stdbuf' не найдена.")
            self._is_running = False
            return False
        except Exception as e:
            print(f"ОШИБКА: Не удалось запустить gphoto2: {e}")
            self._is_running = False
            return False

    def _read_stream(self):
        image_data = b''
        while self._is_running:
            try:
                byte = self.process.stdout.read(1)
                image_data += byte
                if image_data.endswith(b'\xff\xd9'):
                    np_arr = np.frombuffer(image_data, np.uint8)
                    frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
                    if frame is not None:
                        if self.frame_queue.full():
                            self.frame_queue.get_nowait()
                        self.frame_queue.put(frame)
                    image_data = b''
            except Exception:
                self._is_running = False
                break

    def read(self):
        if not self.is_running():
            return False, None
        if not self.frame_queue.empty():
            return True, self.frame_queue.get()
        return False, None

    def stop(self):
        """Корректно останавливает поток, процесс gphoto2 и отключает Live View."""
        self._is_running = False
        if self.thread is not None:
            self.thread.join(timeout=2)
        if self.process is not None:
            self.process.terminate()
            self.process.wait()
            print("Процесс захвата видео остановлен.")
        
        try:
            print("Отключение режима Live View на камере...")
            subprocess.run(self.disable_live_view_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            print("Live View отключен.")
        except Exception as e:
            print(f"Не удалось отключить Live View: {e}")
            
        print("Источник видео с Nikon полностью остановлен.")

    def is_running(self):
        return self._is_running and self.process.poll() is None
