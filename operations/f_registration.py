from utils import defaults_vars as dv
from base.video import Video

import cv2
import os
import unicodedata


class Registration(Video):
    @staticmethod
    def pre_process_image(img_name):
        # Padroniza o nome da pessoa e salva em um diretorio
        person_name = img_name.lower().replace(" ", "_")
        person_dir = os.path.join(
            dv.KNOWN_FACES_DIR,
            unicodedata.normalize('NFD', person_name)
            .encode('ascii', 'ignore').decode('utf-8')
        )
        if not os.path.exists(person_dir):
            os.makedirs(person_dir)
        else:
            len(os.listdir(person_dir))
            person_name = person_name + str(
                len(os.listdir(person_dir)) + 1
            )

        return person_name + "_img.jpg", person_dir

    def register_faces(self):
        img_name = input("Digite o nome do fulano: ")
        img_name, person_dir = self.pre_process_image(img_name)
        img_dir = os.path.join(person_dir, img_name)
        cv2.imwrite(img_dir, self.frame)
        print(f"Foto tirada")

    def run(self):
        print("Iniciando captura. Pressione 'q' para sair.")
        print("Pressione 's' para tirar uma foto.")
        while True:
            key = cv2.waitKey(1) & 0xFF

            self.split_channels()
            if key == ord('s'):
                self.register_faces()
            self.show_video("Registro de face")
            if key == ord('q'):
                break


# Para fins de teste descomente a linha
# Registration().run()