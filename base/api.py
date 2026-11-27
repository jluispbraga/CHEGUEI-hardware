import numpy as np
import requests

from utils import defaults_vars as dv


class APIRequest:
    def __init__(self, endpoint=None, params=None):
        self.base_endpoint = dv.API + endpoint if endpoint else dv.API
        self.endpoint = self.base_endpoint
        if params:
            self.endpoint = f"{self.base_endpoint}?{params}"
        self.request = requests

    def clear_params(self):
        """Removes query string parameters from the endpoint."""
        self.endpoint = self.base_endpoint

    def check_user_exists(self, username: str):
        """Checks if a user already exists in the API by username."""
        try:
            # Monta endpoint com parâmetro de busca
            search_endpoint = f"{self.base_endpoint}?username={username}"
            response = self.request.get(search_endpoint, headers=dv.GET_HEADERS, timeout=10)

            if response.status_code == 200:
                data = response.json()
                if isinstance(data, dict):
                    results = data.get("results", [])
                    if results and len(results) > 0:
                        return results[0]
                    if data.get("id") or data.get("username") == username:
                        return data
                elif isinstance(data, list) and len(data) > 0:
                    return data[0]

            return None

        except requests.exceptions.Timeout:
            print("Erro: Timeout ao verificar usuário na API.")
            return None
        except requests.exceptions.ConnectionError:
            print("Erro: Não foi possível conectar à API para verificar usuário.")
            return None
        except requests.exceptions.RequestException as e:
            print(f"Erro ao verificar usuário: {e}")
            return None
        except (KeyError, IndexError, TypeError) as e:
            print(f"Erro ao processar resposta da API: {e}")
            return None

    def post_or_patch_request(self, payload: dict, username: str):
        """Checks if the user exists and posts or updates as needed"""
        if username is None:
            username = payload.get("username")

        if not username:
            print("Erro: Username é necessário para verificar existência do usuário.")
            return False

        existing_user = self.check_user_exists(username)

        try:
            if existing_user:
                user_id = existing_user.get("id")
                if not user_id:
                    print("Erro: ID do usuário não encontrado na resposta da API.")
                    return False

                patch_endpoint = f"{self.base_endpoint}{user_id}/"
                response = self.request.patch(
                    patch_endpoint,
                    headers=dv.PATCH_HEADERS,
                    json=payload,
                    timeout=10,
                )
            else:
                response = self.request.post(
                    self.base_endpoint,
                    headers=dv.POST_HEADERS,
                    json=payload,
                    timeout=10,
                )
            try:
                print(response.json())
            except Exception:
                print(response.text)

            if response.status_code == 201:
                print(f"Sucesso! Usuário '{username}' criado com sucesso.")
                print("Resposta da API:", response.json())
                return True
            elif response.status_code == 200:
                print(f"Sucesso! Usuário '{username}' processado.")
                print("Resposta da API:", response.json())
                return True
            else:
                print(f"Falha ao criar usuário. Código de status: {response.status_code}")
                print("Corpo da resposta:", response.text)
                return False

        except requests.exceptions.Timeout:
            print("Erro: Timeout ao conectar à API. Verifique se a API está rodando.")
            return False
        except requests.exceptions.ConnectionError:
            print(
                "Erro: Não foi possível conectar à API. Verifique se a API está rodando em",
                dv.API,
            )
            return False
        except requests.exceptions.RequestException as e:
            print(f"Ocorreu um erro ao conectar à API: {e}")
            return False

    def get_request(self):
        """Send a GET request to API"""
        try:
            response = self.request.get(self.endpoint, headers=dv.GET_HEADERS, timeout=10)

            if response.status_code == 200:
                return response.json()
            else:
                print(f"Erro na requisição GET. Código de status: {response.status_code}")
                return False

        except requests.exceptions.Timeout:
            print("Erro: Timeout ao conectar à API. Verifique se a API está rodando.")
            return False
        except requests.exceptions.ConnectionError:
            print(
                "Erro: Não foi possível conectar à API. Verifique se a API está rodando em",
                dv.API,
            )
            return False
        except requests.exceptions.RequestException as e:
            print(f"Ocorreu um erro ao conectar à API: {e}")
            return False

    def get_users_with_faces(self):
        """Search the API for all users who have face_encodings (registered for recognition)."""
        self.clear_params()
        self.endpoint = f"{self.base_endpoint}?has_face_encodings=true&limit=500"
        data = self.get_request()
        if data is False:
            return []
        if isinstance(data, dict) and "results" in data:
            return data.get("results", [])
        if isinstance(data, list):
            return data
        return []

    def get_users_pending_encoding(self):
        """Users that have a photo (face_images) but no face_encodings yet (e.g. photo taken in the web panel)."""
        self.clear_params()
        self.endpoint = f"{self.base_endpoint}?has_face_encodings=false&limit=500"
        data = self.get_request()
        if data is False:
            return []
        users = data.get("results", []) if isinstance(data, dict) else data
        if not isinstance(users, list):
            return []
        return [u for u in users if u.get("face_images")]

    def save_encoding(self, user_id, encoding) -> bool:
        """Stores the face_encodings of an existing user (PATCH)."""
        try:
            response = self.request.patch(
                f"{self.base_endpoint}{user_id}/",
                headers=dv.PATCH_HEADERS,
                json={"face_encodings": self.serialize_encoding(encoding)},
                timeout=10,
            )
            return response.status_code == 200
        except requests.exceptions.RequestException as e:
            print(f"Erro ao salvar encoding do usuário {user_id}: {e}")
            return False

    def get_enterprises(self) -> list:
        """Returns the list of enterprises registered in the API."""
        try:
            endpoint = f"{dv.API}registration/enterprise/"
            response = self.request.get(
                endpoint,
                headers=dv.GET_HEADERS,
                timeout=10,
            )
            if response.status_code == 200:
                data = response.json()
                if isinstance(data, dict) and "results" in data:
                    return data.get("results", [])
                if isinstance(data, list):
                    return data
            print(f"Erro ao buscar empresas. Status: {response.status_code} - {response.text}")
            return []
        except requests.exceptions.Timeout:
            print("Erro: Timeout ao buscar empresas.")
            return []
        except requests.exceptions.ConnectionError:
            print(f"Erro: Sem conexão com a API em {dv.API}")
            return []
        except requests.exceptions.RequestException as e:
            print(f"Erro ao buscar empresas: {e}")
            return []

    def get_user_by_username(self, username: str) -> dict | None:
        """Returns the user dict for the given username, or None if not found."""
        try:
            endpoint = f"{dv.API}core/user/?username={username}"
            response = self.request.get(
                endpoint,
                headers=dv.GET_HEADERS,
                timeout=10,
            )
            if response.status_code == 200:
                data = response.json()
                if isinstance(data, dict):
                    if "results" in data:
                        results = data.get("results", [])
                        return results[0] if results else None
                    if "id" in data or "username" in data:
                        return data
                elif isinstance(data, list) and len(data) > 0:
                    return data[0]
            return None
        except requests.exceptions.RequestException as e:
            print(f"Erro ao buscar usuário: {e}")
            return None

    def create_employee(self, user_id: int, enterprise_id: int, enrollment: str | None = None) -> bool:
        """
        Creates an Employee record linking the given user_id to enterprise_id.
        Returns True on success, False otherwise.
        """
        try:
            endpoint = f"{dv.API}registration/employee/"
            payload = {
                "user": user_id,
                "enterprise": enterprise_id,
                "active": True,
            }
            if enrollment:
                payload["enrollment"] = enrollment

            # Verifica se já existe Employee para esse user
            check_endpoint = f"{endpoint}?user_id={user_id}"
            check_resp = self.request.get(check_endpoint, headers=dv.GET_HEADERS, timeout=10)
            if check_resp.status_code == 200:
                existing = check_resp.json()
                results = existing.get("results", []) if isinstance(existing, dict) else existing
                if results:
                    print(f"Funcionário já cadastrado para este usuário (id={results[0].get('id')}).")
                    return True

            response = self.request.post(
                endpoint,
                headers=dv.POST_HEADERS,
                json=payload,
                timeout=10,
            )
            if response.status_code in (200, 201):
                print(f"Funcionário criado com sucesso! id={response.json().get('id')}")
                return True
            print(f"Erro ao criar funcionário. Status: {response.status_code} - {response.text}")
            return False
        except requests.exceptions.Timeout:
            print("Erro: Timeout ao criar funcionário.")
            return False
        except requests.exceptions.ConnectionError:
            print(f"Erro: Sem conexão com a API em {dv.API}")
            return False
        except requests.exceptions.RequestException as e:
            print(f"Erro ao criar funcionário: {e}")
            return False

    def register_beat(self, username: str):
        """
        Registers a clock-in or clock-out beat for the given username.
        Calls POST /api/beat/journey_record/beat/ with {"username": username}.
        Returns a dict with keys 'beat_type' ('in' or 'out') and 'record', or None on failure.
        """
        try:
            endpoint = f"{dv.API}beat/journey_record/beat/"
            response = self.request.post(
                endpoint,
                headers=dv.BEAT_HEADERS,
                json={"username": username},
                timeout=10,
            )
            if response.status_code in (200, 201):
                return response.json()
            print(f"Erro ao registrar ponto para '{username}'. Status: {response.status_code} - {response.text}")
            return None
        except requests.exceptions.Timeout:
            print("Erro: Timeout ao registrar ponto.")
            return None
        except requests.exceptions.ConnectionError:
            print(f"Erro: Sem conexão com a API em {dv.API}")
            return None
        except requests.exceptions.RequestException as e:
            print(f"Erro ao registrar ponto: {e}")
            return None

    @staticmethod
    def serialize_encoding(encoding):
        if isinstance(encoding, np.ndarray):
            return encoding.tolist()
        return encoding
