import os

# Conf da camera
KNOWN_FACES_DIR = "known_faces"
TOLERANCE = 0.6
FRAME_THICKNESS = 2
FONT_THICKNESS = 2

# Cooldown local (segundos) entre dois registros de ponto para o mesmo usuário
BEAT_COOLDOWN_SECONDS = 10

# Boleans
process_this_frame = True

# Requests
API = os.environ.get("CHEGUEI_API_URL", "http://127.0.0.1:8000/api").strip().rstrip("/") + "/"
JSON_HEADERS = {
    "Content-Type": "application/json",
    "Accept": "application/json",
}

# Token DRF da conta de serviço do terminal (gerado na API com
# `python manage.py drf_create_token <username>`). Exigido pela API em
# /core/user/, /registration/enterprise/ e /registration/employee/.
HARDWARE_SERVICE_TOKEN = os.environ.get("HARDWARE_SERVICE_TOKEN", "").strip()


def build_auth_headers(token: str) -> dict:
    """Returns the JSON headers plus `Authorization: Token <token>` when a token is set."""
    if not token:
        return dict(JSON_HEADERS)
    return {**JSON_HEADERS, "Authorization": f"Token {token}"}


POST_HEADERS = build_auth_headers(HARDWARE_SERVICE_TOKEN)
GET_HEADERS = build_auth_headers(HARDWARE_SERVICE_TOKEN)
PATCH_HEADERS = build_auth_headers(HARDWARE_SERVICE_TOKEN)

# Chave compartilhada exigida pela API para registrar ponto por username
# (terminal não autenticado por token). Deve bater com HARDWARE_API_KEY na API.
# Não envia o token de serviço: a rota de batida é pública e um token inválido
# faria o DRF responder 401 antes de validar a chave do dispositivo.
HARDWARE_API_KEY = os.environ.get("HARDWARE_API_KEY", "")
BEAT_HEADERS = {
    **JSON_HEADERS,
    "X-Hardware-Api-Key": HARDWARE_API_KEY,
}
