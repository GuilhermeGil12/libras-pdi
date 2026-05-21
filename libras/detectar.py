import cv2 
import mediapipe as mp
import joblib
import numpy as np




modelo = joblib.load("modelo.pkl")

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path='hand_landmarker.task'),
    running_mode=VisionRunningMode.IMAGE,
    num_hands=1
)

cap = cv2.VideoCapture(1)

with HandLandmarker.create_from_options(options) as detector:
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # converte para RGB
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        # detecta a mão
        resultado = detector.detect(mp_image)


        # desenha os pontos se detectou mão
        if resultado.hand_landmarks:
            
            pontos_salvos = []

            for mao in resultado.hand_landmarks:
                for indice, ponto in enumerate(mao):
                    h, w, _ = frame.shape
                    x = int(ponto.x * w)
                    y = int(ponto.y * h)
                    pontos_salvos += [ponto.x, ponto.y]
                    cv2.circle(frame, (x, y), 5, (0, 255, 0), -1)
                    cv2.putText(frame, str(indice), (x, y -10), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1 )

                # conexões da mão
                CONEXOES = [
                    (0,1),(1,2),(2,3),(3,4),       # polegar
                    (0,5),(5,6),(6,7),(7,8),       # indicador
                    (0,9),(9,10),(10,11),(11,12),  # médio
                    (0,13),(13,14),(14,15),(15,16),# anelar
                    (0,17),(17,18),(18,19),(19,20),# mínimo
                    (5,9),(9,13),(13,17)           # palma
                ]

                for inicio, fim in CONEXOES:
                    x1 = int(mao[inicio].x * w)
                    y1 = int(mao[inicio].y * h)
                    x2 = int(mao[fim].x * w)
                    y2 = int(mao[fim].y * h)
                    cv2.line(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

                if len(pontos_salvos) == 42:
                    entrada = np.array(pontos_salvos).reshape(1, -1)
                    letra = modelo.predict(entrada)[0]
                    cv2.putText(frame, letra, (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 3)

        cv2.imshow("LIBRAS", frame)

        tecla = cv2.waitKey(1) & 0xFF
        if tecla == ord('q'):
             break
        

cap.release()
cv2.destroyAllWindows()