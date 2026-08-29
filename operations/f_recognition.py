from datetime import datetime, timedelta

import cv2
import face_recognition
import numpy as np

from base.api import APIRequest
from base.video import Video
from utils import defaults_vars as dv

BEAT_LABELS = {
    "in": "ENTRADA",
    "out": "SAIDA",
}
BEAT_COLORS = {
    "in": (0, 200, 0),
    "out": (0, 100, 255),
}


class Recognition(Video):
    def __init__(self, camera_index=0):
        super().__init__(camera_index)
        self._api = APIRequest()
        # Tracks last beat time per username to enforce local cooldown
        self._last_beat: dict[str, datetime] = {}
        # Tracks last beat result per username for on-screen display
        self._last_beat_result: dict[str, tuple[str, datetime]] = {}

    def _cooldown_elapsed(self, username: str) -> bool:
        last = self._last_beat.get(username)
        if last is None:
            return True
        return datetime.now() - last >= timedelta(seconds=dv.BEAT_COOLDOWN_SECONDS)

    def _try_register_beat(self, username: str):
        """Calls the API to register a beat if cooldown has elapsed."""
        if not self._cooldown_elapsed(username):
            return

        result = self._api.register_beat(username)
        self._last_beat[username] = datetime.now()

        if result is None:
            beat_type = "error"
            label = "ERRO AO REGISTRAR"
            print(f"[Ponto] Falha ao registrar ponto para '{username}'.")
        else:
            beat_type = result.get("beat_type", "")
            label = BEAT_LABELS.get(beat_type, beat_type.upper())
            print(f"[Ponto] {username} → {label}")

        self._last_beat_result[username] = (label, datetime.now())

    def _get_display_label(self, username: str, distance: float) -> tuple[str, tuple]:
        """Returns the label and color to draw on the bounding box."""
        result = self._last_beat_result.get(username)
        if result:
            label, ts = result
            # Show the beat result for 4 seconds, then revert to name
            if datetime.now() - ts <= timedelta(seconds=4):
                beat_type = next((k for k, v in BEAT_LABELS.items() if v == label), None)
                color = BEAT_COLORS.get(beat_type, (255, 255, 255))
                return f"{username}: {label}", color

        return f"{username} ({distance:.2f})", (0, 255, 0)

    def compare_faces(self):
        """Compares detected faces with known faces, registers beats and draws bounding boxes."""
        if not self.face_encodings or len(self.face_encodings) == 0:
            return

        if len(self.known_faces) == 0:
            for face_location in self.face_locations:
                self.draw_boxes("Nenhuma face cadastrada", face_location)
            return

        for face_encoding, face_location in zip(self.face_encodings, self.face_locations):
            try:
                distances = face_recognition.face_distance(self.known_faces, face_encoding)

                if len(distances) > 0:
                    best_idx = np.argmin(distances)
                    best_distance = distances[best_idx]

                    if best_distance <= dv.TOLERANCE:
                        username = self.known_names[best_idx]
                        self._try_register_beat(username)
                        label, color = self._get_display_label(username, best_distance)
                    else:
                        label, color = "Desconhecido", (0, 0, 255)
                else:
                    label, color = "Desconhecido", (0, 0, 255)

                self.draw_boxes(label, face_location, color)

            except Exception as e:
                print(f"Erro ao comparar face: {e}")
                self.draw_boxes("Erro", face_location)

    def draw_boxes(self, text, f_location, color=(0, 255, 0)):
        """Draws a bounding box and label; color can be overridden."""
        if getattr(self, "frame", None) is None:
            return

        top, right, bottom, left = f_location
        top *= 4
        right *= 4
        bottom *= 4
        left *= 4

        cv2.rectangle(self.frame, (left, top), (right, bottom), color, dv.FRAME_THICKNESS)
        cv2.putText(
            self.frame,
            text,
            (left, top - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            dv.FONT_THICKNESS,
        )

    def run(self):
        print("=" * 50)
        print("MODO DE RECONHECIMENTO DE FACES")
        print("=" * 50)
        print(f"Faces conhecidas carregadas: {len(self.known_faces)}")
        print("Instruções:")
        print("  - Pressione 'q' para sair")
        print("=" * 50)

        if len(self.known_faces) == 0:
            print("AVISO: Nenhuma face conhecida foi carregada!")
            print("Por favor, registre algumas faces primeiro usando a opção 1 do menu.")
            input("Pressione Enter para continuar mesmo assim...")

        try:
            while True:
                self.split_channels()
                self.compare_faces()
                self.show_video("Reconhecimento de face - Pressione 'q' para sair")

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    print("Saindo do modo de reconhecimento...")
                    break

        except KeyboardInterrupt:
            print("\nInterrompido pelo usuário.")
        except Exception as e:
            print(f"Erro durante execução: {e}")
        finally:
            if hasattr(self, "video"):
                self.video.release()
            cv2.destroyAllWindows()
