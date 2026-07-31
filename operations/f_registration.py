from utils import defaults_vars as dv
from base.video import Video
from base.api import APIRequest

import cv2
import os
import unicodedata
import base64


class Registration(Video):
    @staticmethod
    def pre_process_image(img_name):
        """ Standardizes the person's name and creates the directory if necessary. """
        person_name = img_name.lower().strip().replace(" ", "_")
        person_name = unicodedata.normalize('NFD', person_name).encode('ascii', 'ignore').decode('utf-8')
        
        invalid_chars = '<>:"/\\|?*'
        for char in invalid_chars:
            person_name = person_name.replace(char, '_')
        if not person_name.strip('_'):
            person_name = 'usuario_desconhecido'
        
        person_dir = os.path.join(dv.KNOWN_FACES_DIR, person_name)
        
        if not os.path.exists(person_dir):
            os.makedirs(person_dir, exist_ok=True)
            img_filename = f"{person_name}_img.jpg"
        else:
            existing_images = [f for f in os.listdir(person_dir) if f.endswith(('.jpg', '.jpeg', '.png'))]
            img_filename = f"{person_name}{len(existing_images) + 1}_img.jpg"

        return img_filename, person_dir

    def validate_face_detected(self):
        """ Validates whether a face has been detected in the current frame. """
        if not self.face_locations or len(self.face_locations) == 0:
            print("Erro: Nenhuma face detectada no frame. Posicione-se melhor na frente da câmera.")
            return False
        if len(self.face_locations) > 1:
            print("Aviso: Múltiplas faces detectadas. Certifique-se de que apenas uma pessoa está na frente da câmera.")
            return False
        return True

    def register_faces(self):
        """ Registers a new face by capturing a photo and saving it to the system. """
        if not self.validate_face_detected():
            return None

        while True:
            img_name = input("Digite o nome da pessoa: ").strip()
            if img_name:
                break
            print("Nome não pode estar vazio. Tente novamente.")

        try:
            img_filename, person_dir = self.pre_process_image(img_name)
            img_dir = os.path.join(person_dir, img_filename)
            
            success = cv2.imwrite(img_dir, self.frame)
            if not success:
                print(f"Erro: não foi possível salvar a imagem em {img_dir}")
                return None
            
            print(f"Foto salva em: {img_dir}")
            
            self.save_on_database(img_dir)
            
            return img_dir
            
        except Exception as e:
            print(f"Erro ao registrar face: {e}")
            return None

    def save_on_database(self, img_path):
        """ Save user on database """
        print("\n--- Dados para cadastro no banco de dados ---")
        
        while True:
            user = input("Digite o usuário: ").strip()
            if user:
                break
            print("Usuário não pode estar vazio.")
        
        while True:
            email = input("Digite o email: ").strip()
            if email and '@' in email:
                break
            print("Email inválido. Digite um email válido.")

        try:
            rgb_small = self.reduce_frame(self.frame)
            face_locations = self.load_face_locations(rgb_small)
            face_encodings = self.load_face_encodings(rgb_small, face_locations)

            if not face_encodings or len(face_encodings) == 0:
                print("Aviso: Não foi possível gerar encoding da face. Dados não serão enviados à API.")
                return

            api_client = APIRequest(endpoint='core/user/')
            encoding_serialized = api_client.serialize_encoding(face_encodings[0])

            with open(img_path, 'rb') as img_file:
                img_data = img_file.read()
                img_base64 = base64.b64encode(img_data).decode('utf-8')

            payload = {
                "username": str(user),
                "name": str(user),
                "email": str(email),
                "face_encodings": encoding_serialized,
                "face_images": img_base64
            }

            success = api_client.post_or_patch_request(payload=payload, username=str(user))

            if success:
                print("Dados salvos no banco de dados com sucesso!")
                # Busca o user criado/atualizado para obter o ID
                created_user = api_client.get_user_by_username(str(user))
                if created_user:
                    self._register_employee(api_client, created_user.get('id'), str(user))
                else:
                    print("Aviso: Não foi possível buscar o usuário criado. Cadastre o funcionário manualmente no sistema web.")
            else:
                print("Aviso: Dados não foram salvos na API, mas a imagem foi salva localmente.")
                
        except Exception as e:
            print(f"Erro ao salvar no banco de dados: {e}")
            print("A imagem foi salva localmente, mas não foi possível enviar à API.")

    def _register_employee(self, api_client: APIRequest, user_id: int, username: str):
        """Selects an enterprise and creates the Employee record for the given user."""
        print("\n--- Cadastro de Funcionário ---")
        enterprises = api_client.get_enterprises()

        if not enterprises:
            print("Aviso: Nenhuma empresa encontrada na API. Cadastre o funcionário manualmente no sistema web.")
            return

        print("Empresas disponíveis:")
        for idx, ent in enumerate(enterprises, start=1):
            print(f"  {idx} - {ent.get('name', 'Sem nome')} (id={ent.get('id')})")

        while True:
            choice = input(f"Escolha a empresa [1-{len(enterprises)}]: ").strip()
            if choice.isdigit() and 1 <= int(choice) <= len(enterprises):
                selected = enterprises[int(choice) - 1]
                break
            print(f"Opção inválida. Digite um número entre 1 e {len(enterprises)}.")

        enrollment = input("Matrícula do funcionário (opcional, pressione Enter para pular): ").strip() or None

        created = api_client.create_employee(
            user_id=user_id,
            enterprise_id=selected.get('id'),
            enrollment=enrollment,
        )

        if created:
            print(f"Funcionário '{username}' cadastrado na empresa '{selected.get('name')}' com sucesso!")
            print("Agora o ponto pode ser registrado ao reconhecer o rosto.")
        else:
            print("Aviso: Funcionário não foi criado. Cadastre manualmente no sistema web antes de registrar o ponto.")


    def run(self):
        print("=" * 50)
        print("MODO DE REGISTRO DE FACES")
        print("=" * 50)
        print("Instruções:")
        print("  - Pressione 's' para tirar uma foto")
        print("  - Pressione 'q' para sair")
        print("=" * 50)
        
        try:
            while True:
                self.split_channels()
                self.show_video('Registro de face')
                key = cv2.waitKey(1) & 0xFF
                
                if key == ord('s'):
                    self.register_faces()
                
                self.show_video("Registro de face - Pressione 's' para capturar")
                
                if key == ord('q'):
                    print("Saindo do modo de registro...")
                    break
                    
        except KeyboardInterrupt:
            print("\nInterrompido pelo usuário.")
        except Exception as e:
            print(f"Erro durante execução: {e}")
        finally:
            if hasattr(self, 'video'):
                self.video.release()
            cv2.destroyAllWindows()
