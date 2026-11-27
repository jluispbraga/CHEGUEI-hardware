import numpy as np

from base.api import APIRequest
from base.enroll_from_photo import enroll_pending


class Faces:
    @staticmethod
    def load_from_api():
        """Loads the known faces from the API (users with face_encodings in the bank)."""
        print("Carregando faces conhecidas da API...")
        known_faces = []
        known_names = []
        try:
            api = APIRequest(endpoint="core/user/")
            try:
                enroll_pending(api)
            except Exception as e:
                print(f"Aviso: não foi possível gerar encodings a partir das fotos: {e}")
            users = api.get_users_with_faces()
            for user in users:
                try:
                    enc = user.get("face_encodings")
                    name = user.get("username") or user.get("name") or "Sem nome"
                    if enc and len(enc) == 128:
                        known_faces.append(np.array(enc, dtype=np.float64))
                        known_names.append(str(name))
                    else:
                        print(f" Aviso: usuário '{name}' sem encoding válido (128 valores), ignorado.")
                except Exception as e:
                    print(f"Erro ao processar face do usuário: {e}")
            print(f"Total de faces carregadas da API: {len(known_faces)}")
        except Exception as e:
            print(f"Erro ao carregar faces da API: {e}")
        return known_faces, known_names
