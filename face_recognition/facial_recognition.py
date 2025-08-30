import face_recognition
import cv2
import numpy as np
from picamera2 import Picamera2
import time
import pickle

# Carrega as face ja conhecidas
print("[INFO] loading encodings...")
with open("encodings.pickle", "rb") as f:
    data = pickle.loads(f.read())
known_face_encodings = data["encodings"]
known_face_names = data["names"]

# Iniciar a camera
picam2 = Picamera2()
picam2.configure(picam2.create_preview_configuration(main={"format": 'XRGB8888', "size": (1920, 1080)}))
picam2.start()

cv_scaler = 4 # tem que ser um valor int

face_locations = []
face_encodings = []
face_names = []
frame_count = 0
start_time = time.time()
fps = 0

def process_frame(frame):
    global face_locations, face_encodings, face_names
    
    # Redimensione o quadro usando cv_scaler para aumentar o desempenho (menos pixels processados, menos tempo gasto)
    resized_frame = cv2.resize(frame, (0, 0), fx=(1/cv_scaler), fy=(1/cv_scaler))
    
    # Converter a imagem de BGR para RGB Color Space, a biblioteca de reconhecimento facial usa RGB, OpenCV usa BGR
    rgb_resized_frame = cv2.cvtColor(resized_frame, cv2.COLOR_BGR2RGB)
    
    # Encontre todos os rostos e codificações de rosto no quadro atual do vídeo
    face_locations = face_recognition.face_locations(rgb_resized_frame)
    face_encodings = face_recognition.face_encodings(rgb_resized_frame, face_locations, model='large')
    
    face_names = []
    for face_encoding in face_encodings:
        # Veja se o rosto é uma combinação para o (s) rosto (s) conhecido (s)
        matches = face_recognition.compare_faces(known_face_encodings, face_encoding)
        name = "Unknown"
        
        # Use o rosto conhecido com a menor distância da nova face
        face_distances = face_recognition.face_distance(known_face_encodings, face_encoding)
        best_match_index = np.argmin(face_distances)
        if matches[best_match_index]:
            name = known_face_names[best_match_index]
        face_names.append(name)
    
    return frame

def draw_results(frame):
    # Exibir os resultados
    for (top, right, bottom, left), name in zip(face_locations, face_names):
        # A escala de backup está com os locais do rosto desde que o quadro que detectamos foi escalado
        top *= cv_scaler
        right *= cv_scaler
        bottom *= cv_scaler
        left *= cv_scaler
        
        # Desenhe uma caixa ao redor do rosto
        cv2.rectangle(frame, (left, top), (right, bottom), (244, 42, 3), 3)
        
        # Desenhe um rótulo com um nome abaixo do rosto
        cv2.rectangle(frame, (left -3, top - 35), (right+3, top), (244, 42, 3), cv2.FILLED)
        font = cv2.FONT_HERSHEY_DUPLEX
        cv2.putText(frame, name, (left + 6, top - 6), font, 1.0, (255, 255, 255), 1)
    
    return frame

def calculate_fps():
    global frame_count, start_time, fps
    frame_count += 1
    elapsed_time = time.time() - start_time
    if elapsed_time > 1:
        fps = frame_count / elapsed_time
        frame_count = 0
        start_time = time.time()
    return fps

while True:
    # Capture um quadro da câmera
    frame = picam2.capture_array()
    
    # Processe o quadro com a função
    processed_frame = process_frame(frame)
    
    # Obtenha o texto e as caixas a serem desenhados com base no quadro processado
    display_frame = draw_results(processed_frame)
    
    # Calcule e atualize o FPS
    current_fps = calculate_fps()
    
    # Anexe o contador FPS ao texto e caixas
    cv2.putText(display_frame, f"FPS: {current_fps:.1f}", (display_frame.shape[1] - 150, 30), 
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    
    # Exiba tudo sobre o feed de vídeo.
    cv2.imshow('Video', display_frame)
    
    # Quebre o loop e pare o script se 'q' for pressionado
    if cv2.waitKey(1) == ord("q"):
        break

# Ao quebrar o loop, executamos este código aqui que fecha tudo
cv2.destroyAllWindows()
picam2.stop()