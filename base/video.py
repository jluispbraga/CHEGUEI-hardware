from utils import defaults_vars as dv
from base.load_faces import Faces

import face_recognition
import cv2


class Video:
    def __init__(self):
        self.video = cv2.VideoCapture(0)
        self.face_locations = None
        self.face_encodings = None
        self.frame = None
        self.ret = None
        self.known_faces, self.known_names = Faces.load()

        if not self.video.isOpened():
            raise RuntimeError("Não foi possível abrir a webcam")

    def split_channels(self):
        self.ret, self.frame = self.video.read()

        # Se tiver 4 canais (ex: BGRA), converte para BGR
        if len(self.frame.shape) == 3 and self.frame.shape[2] == 4:
            self.frame = cv2.cvtColor(self.frame, cv2.COLOR_BGRA2BGR)
        # Reduz tamanho para acelerar e converter para uint8 se necessario
        small_frame = cv2.resize(self.frame, None, fx=0.25, fy=0.25)
        rgb_small = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

        self.face_locations = face_recognition.face_locations(rgb_small)
        self.face_encodings = face_recognition.face_encodings(rgb_small, self.face_locations)

    def draw_boxes(self, text, f_location):
        # face_location está na escala pequena; converter pra frame original
        top, right, bottom, left = f_location
        top *= 4
        right *= 4
        bottom *= 4
        left *= 4

        # desenhar caixa
        cv2.rectangle(
            self.frame, (left, top), (right, bottom),
            (0, 255, 0), dv.FRAME_THICKNESS)
        # label
        cv2.putText(
            self.frame, text, (left, top - 10),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255),
            dv.FONT_THICKNESS)

    def show_video(self, name):
        cv2.imshow(name, self.frame)

    def __exit__(self):
        self.video.release()
        cv2.destroyAllWindows()
        return self.frame
