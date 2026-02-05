from utils import defaults_vars as dv
from base.video import Video

import cv2
import face_recognition
import numpy as np


class Recognition(Video):
    def compare_faces(self):
        """ Compares the detected faces with the known faces and draws the boxes. """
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
                        name = self.known_names[best_idx]
                        name_with_distance = f"{name} ({best_distance:.2f})"
                    else:
                        name_with_distance = "Desconhecido"
                else:
                    name_with_distance = "Desconhecido"

                self.draw_boxes(name_with_distance, face_location)

            except Exception as e:
                print(f"Erro ao comparar face: {e}")
                self.draw_boxes("Erro", face_location)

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
                
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    print("Saindo do modo de reconhecimento...")
                    break
                    
        except KeyboardInterrupt:
            print("\nInterrompido pelo usuário.")
        except Exception as e:
            print(f"Erro durante execução: {e}")
        finally:
            if hasattr(self, 'video'):
                self.video.release()
            cv2.destroyAllWindows()
