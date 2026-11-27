import base64

import cv2
import face_recognition
import numpy as np


def encoding_from_base64(image_b64: str):
    """Returns the 128-value face encoding of the only face in a base64 image, or None."""
    try:
        raw = base64.b64decode(image_b64)
        bgr = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            return None
        encodings = face_recognition.face_encodings(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    except Exception as e:
        print(f"Erro ao processar a foto: {e}")
        return None
    if len(encodings) != 1:
        return None
    return encodings[0]


def enroll_pending(api) -> int:
    """Generates and saves the encoding of users that only have a photo. Returns how many were enrolled."""
    enrolled = 0
    for user in api.get_users_pending_encoding():
        name = user.get("username") or user.get("name") or user.get("id")
        encoding = encoding_from_base64(user["face_images"])
        if encoding is None:
            print(f" Aviso: não foi possível gerar o encoding da foto de '{name}' (precisa de exatamente 1 rosto).")
            continue
        if api.save_encoding(user["id"], encoding):
            print(f" Encoding gerado a partir da foto de '{name}'.")
            enrolled += 1
        else:
            print(f" Aviso: a API não aceitou o encoding de '{name}'.")
    return enrolled
