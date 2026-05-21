import cv2
import mediapipe as mp
import pandas as pd

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path='hand_landmarker.task'),
    running_mode=VisionRunningMode.IMAGE,
    num_hands=1
)
letra = input("Qual letra você vai gravar?")

#pega a camera do DroidCam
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

        pontos_salvos = []

        # desenha os pontos se detectou mão
        if resultado.hand_landmarks:
            
            for mao in resultado.hand_landmarks:
                for indice, ponto in enumerate(mao):
                    h, w, _ = frame.shape
                    x = int(ponto.x * w)
                    y = int(ponto.y * h)
                    pontos_salvos += [ponto.x, ponto.y]
                    cv2.circle(frame, (x, y), 5, (0, 255, 0), -1)
                    cv2.putText(frame, str(indice), (x, y -10), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1 )

        cv2.imshow("LIBRAS", frame)

        tecla = cv2.waitKey(1) & 0xFF
        if tecla == ord('q'):
             break
        elif tecla == ord(' '):  # espaço
            linha = [letra] + pontos_salvos
            df = pd.DataFrame([linha])
            df.to_csv("dados.csv", mode='a', header=False, index=False)
            print(f"Salvo! Letra: {letra}")
            # salva aqui

cap.release()
cv2.destroyAllWindows()