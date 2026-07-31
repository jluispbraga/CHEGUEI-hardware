import cv2
import face_recognition
import os

from base.load_faces import Faces
from utils import defaults_vars as dv


class Video:
    def __init__(self, camera_index=0):
        self.video = cv2.VideoCapture(camera_index)
        self.face_locations = None
        self.face_encodings = None
        self.frame = None
        self.ret = None
        
        self.known_faces, self.known_names = Faces.load_from_api()

        if not self.video.isOpened():
            raise RuntimeError(f"Não foi possível abrir a câmera. Verifique se a câmera está conectada.")

    def split_channels(self):
        """ Captures a camera frame and processes it for face detection. """
        self.ret, self.frame = self.video.read()
        
        if not self.ret or self.frame is None:
            self.face_locations = []
            self.face_encodings = []
            print("Aviso: Não foi possível ler o frame da câmera.")
            return

        self.frame = cv2.flip(self.frame, 1)

        if len(self.frame.shape) == 3 and self.frame.shape[2] == 4:
            self.frame = cv2.cvtColor(self.frame, cv2.COLOR_BGRA2BGR)
        
        rgb_small = self.reduce_frame(self.frame)

        self.face_locations = self.load_face_locations(rgb_small)
        self.face_encodings = self.load_face_encodings(rgb_small, self.face_locations)

    @staticmethod
    def reduce_frame(frame):
        small_frame = cv2.resize(frame, None, fx=0.25, fy=0.25)
        return cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

    @staticmethod
    def load_face_locations(rgb_small):
        return face_recognition.face_locations(rgb_small)

    @staticmethod
    def load_face_encodings(rgb_small, face_locations):
        return face_recognition.face_encodings(rgb_small, face_locations)

    def draw_boxes(self, text, f_location):
        if getattr(self, 'frame', None) is None:
            return
        top, right, bottom, left = f_location
        top *= 4
        right *= 4
        bottom *= 4
        left *= 4

        cv2.rectangle(
            self.frame, (left, top), (right, bottom),
            (0, 255, 0), dv.FRAME_THICKNESS)
        cv2.putText(
            self.frame, text, (left, top - 10),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255),
            dv.FONT_THICKNESS)

    def show_video(self, name):
        if getattr(self, 'frame', None) is not None:
            cv2.imshow(name, self.frame)

    def release(self):
        """ Releases the camera features and closes the windows. """
        if hasattr(self, 'video') and self.video.isOpened():
            self.video.release()
        cv2.destroyAllWindows()

    def __exit__(self, exc_type, exc_val, exc_tb):
        """ Context manager exit - Automatically releases resources. """
        self.release()
        return False
