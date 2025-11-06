from utils import defaults_vars as dv
from base.video import Video

import cv2
import face_recognition
import numpy as np


class Recognition(Video):
    def compare_faces(self):
        for face_encoding, face_location in zip(self.face_encodings, self.face_locations):
            # compara com encodings conhecidos
            distances = face_recognition.face_distance(self.known_faces, face_encoding)
            if len(distances) > 0:
                best_idx = np.argmin(distances)
                if distances[best_idx] <= dv.TOLERANCE:
                    name = self.known_names[best_idx]
                else:
                    name = "Desconhecido"
            else:
                name = "Desconhecido"

            self.draw_boxes(name, face_location)

    def run(self):
        print("Iniciando captura. Pressione 'q' para sair.")
        while True:
            self.split_channels()
            self.compare_faces()
            self.show_video("Reconhecimento de face")
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

# Para fins de teste descomente a linha
# Recognition().run()
