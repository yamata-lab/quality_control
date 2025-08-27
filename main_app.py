import cv2
import numpy as np
from camera_source import NikonVideoStream 
import time
from PIL import ImageFont, ImageDraw, Image
from scipy.spatial import distance as dist

FONT_PATH = "/usr/share/fonts/TTF/JetBrainsMonoNLNerdFontPropo-Regular.ttf" 
FONT_SIZE = 24


MIN_CONTOUR_AREA = 4000
MAX_DISTANCE = 75 


class ObjectTracker:
    def __init__(self):
        self.next_object_id = 0
        self.objects = {}
        self.analyzed_ids = set()
    def update(self, contours):
        if len(contours) == 0:
            # Дерегистрируем все объекты, если нет контуров
            disappeared_ids = list(self.objects.keys())
            for object_id in disappeared_ids:
                self.deregister(object_id)
            return {}
        input_centroids = np.zeros((len(contours), 2), dtype="int")
        for (i, c) in enumerate(contours):
            M = cv2.moments(c)
            cX = int(M["m10"] / M["m00"])
            cY = int(M["m01"] / M["m00"])
            input_centroids[i] = (cX, cY)
        if len(self.objects) == 0:
            for i in range(len(input_centroids)): self.register(input_centroids[i])
            return self.objects
        object_ids = list(self.objects.keys())
        object_centroids = np.array(list(self.objects.values()))
        D = dist.cdist(object_centroids, input_centroids)
        rows = D.min(axis=1).argsort()
        cols = D.argmin(axis=1)[rows]
        used_rows, used_cols = set(), set()
        for (row, col) in zip(rows, cols):
            if row in used_rows or col in used_cols: continue
            if D[row, col] > MAX_DISTANCE: continue
            object_id = object_ids[row]
            self.objects[object_id] = input_centroids[col]
            used_rows.add(row)
            used_cols.add(col)
        unused_rows = set(range(object_centroids.shape[0])).difference(used_rows)
        for row in unused_rows:
            object_id = object_ids[row]
            self.deregister(object_id)
        unused_cols = set(range(input_centroids.shape[0])).difference(used_cols)
        for col in unused_cols:
            self.register(input_centroids[col])
        return self.objects
    def register(self, centroid):
        self.objects[self.next_object_id] = centroid
        self.next_object_id += 1
    def deregister(self, object_id):
        if object_id in self.objects: del self.objects[object_id]
        if object_id in self.analyzed_ids: self.analyzed_ids.remove(object_id)


def put_text_utf8(image, text, position, font_path, font_size, color):
    pil_image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil_image)
    try: font = ImageFont.truetype(font_path, font_size)
    except IOError: font = ImageFont.load_default()
    draw.text(position, text, font=font, fill=color[::-1])
    return cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)

def main():
    video_source = NikonVideoStream()
    if not video_source.start(): return
    time.sleep(3)

    window_name = "Quality Control System"
    cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE)

    background_model = None
    tracker = ObjectTracker()

    while True:
        ret, frame = video_source.read()
        if not ret:
            if not video_source.is_running(): break
            continue

        frame_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        frame_gray = cv2.GaussianBlur(frame_gray, (21, 21), 0)
        if background_model is None:
            background_model = frame_gray.copy().astype("float")
            continue
        cv2.accumulateWeighted(frame_gray, background_model, 0.05) # Можно еще замедлить
        background = cv2.convertScaleAbs(background_model)
        frame_delta = cv2.absdiff(background, frame_gray)
        
        thresh = cv2.threshold(frame_delta, 25, 255, cv2.THRESH_BINARY)[1]
        
        thresh = cv2.dilate(thresh, None, iterations=7) 
        thresh = cv2.erode(thresh, None, iterations=5)
      
        
        contours, _ = cv2.findContours(thresh.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        valid_contours = [c for c in contours if cv2.contourArea(c) > MIN_CONTOUR_AREA]
        
        rects = [cv2.boundingRect(c) for c in valid_contours]
        
        centroids = [(int(x + w / 2), int(y + h / 2)) for (x, y, w, h) in rects]
        
        tracked_centroids = tracker.update(valid_contours) 
        
        for (object_id, centroid) in tracked_centroids.items():
            for r in rects:
                x, y, w, h = r
                if abs(centroid[0] - (x + w/2)) < w/2 and abs(centroid[1] - (y + h/2)) < h/2:
                    cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                    text = f"ID {object_id}"
                    cv2.putText(frame, text, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                    
                    if object_id not in tracker.analyzed_ids:
                        print(f">>> ОБНАРУЖЕН НОВЫЙ ОБЪЕКТ ID {object_id}! Запуск анализа...")
                        tracker.analyzed_ids.add(object_id)
                    break 
        
        info_text = f"Отслеживается объектов: {len(tracked_centroids)}"
        frame = put_text_utf8(frame, info_text, (10, 20), FONT_PATH, FONT_SIZE, (0, 255, 255))
        
        # отладка
        cv2.imshow("Motion Mask", thresh)
        cv2.imshow(window_name, frame)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'): break
        elif key == ord('s'): cv2.imwrite(f"snapshot_{int(time.time())}.png", frame)

    video_source.stop()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
