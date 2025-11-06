import os
import face_recognition

from utils import defaults_vars as dv

class Faces:
    @staticmethod
    def load():
        print("Carregando faces conhecidas...")
        known_faces = []
        known_names = []
        for name in os.listdir(dv.KNOWN_FACES_DIR):
            person_dir = os.path.join(dv.KNOWN_FACES_DIR, name)
            if not os.path.isdir(person_dir):
                continue

            for filename in os.listdir(person_dir):
                filepath = os.path.join(person_dir, filename)
                image = face_recognition.load_image_file(filepath)
                encodings = face_recognition.face_encodings(image)

                if len(encodings) == 0:
                    print(f"-> Aviso: nenhuma face encontrada em {filepath}")
                    continue

                known_faces.append(encodings[0])
                known_names.append(name)
        print(f"Faces carregadas: {len(known_faces)}")
        return known_faces, known_names