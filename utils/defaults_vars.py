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
API = "http://127.0.0.1:8000/api/"
POST_HEADERS = {
    "Content-Type": "application/json",
    "Accept": "application/json",
}
GET_HEADERS = {
    "Content-Type": "application/json",
    "Accept": "application/json",
}
PATCH_HEADERS = {
    "Content-Type": "application/json",
    "Accept": "application/json",
}
