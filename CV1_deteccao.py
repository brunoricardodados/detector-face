"""
Pre-processamento e Deteccao

- Captura de video via webcam
- Pre-processamento da imagem (reducao de ruido)
- Deteccao de faces usando OpenCV (Haar Cascade)
- Extracao da Regiao de Interesse (ROI)

O ROI (rosto recortado) nao contem fundo, evitando overfitting nos modelos.
"""

import cv2
import os

SAVE_DIR = "faces_detectadas"
os.makedirs(SAVE_DIR, exist_ok=True)

# carrega o classificador haar cascade (ja vem com o opencv)
cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
face_cascade = cv2.CascadeClassifier(cascade_path)


def preprocess(frame):
    """aplica escala de cinza e filtro gaussiano pra reduzir ruido."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    return blur


def detect_faces(frame):
    """detecta faces na imagem usando haar cascade. retorna lista de (x, y, w, h)."""
    gray = preprocess(frame)
    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(80, 80)
    )

    if len(faces) == 0:
        return []

    return [tuple(f) for f in faces]


def extract_roi(frame, face):
    """extrai a regiao do rosto (roi) a partir da bounding box."""
    x, y, w, h = face
    x = max(0, x)
    y = max(0, y)
    roi = frame[y:y+h, x:x+w]
    return roi


def process_frame(frame):
    """
    executa o pipeline completo: pre-processamento, deteccao e extracao de roi.

    retorna:
        roi: imagem do rosto
        face: bounding box (x, y, w, h)
    """
    faces = detect_faces(frame)

    if len(faces) > 0:
        roi = extract_roi(frame, faces[0])
        return roi, faces[0]

    return None, None


def save_face(roi, index):
    """salva a face detectada em disco."""
    if roi is not None:
        filename = os.path.join(SAVE_DIR, f"face_{index}.jpg")
        cv2.imwrite(filename, roi)
        print(f"[info] Face salva em: {filename}")


def main():
    """inicializa webcam e executa o pipeline em tempo real."""
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("[erro] Nao foi possivel acessar a webcam")
        return

    print("[info] Pressione 'S' para salvar a face")
    print("[info] Pressione 'ESC' para sair")

    count = 0

    while True:
        ret, frame = cap.read()

        if not ret:
            print("[erro] Falha ao capturar frame")
            break

        roi, face = process_frame(frame)

        if face is not None:
            x, y, w, h = face
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)

        if roi is not None:
            cv2.imshow("ROI - Face", roi)

        cv2.imshow("Video", frame)

        key = cv2.waitKey(1) & 0xFF

        if key == 27:
            break
        elif key == ord('s'):
            if roi is not None:
                save_face(roi, count)
                count += 1
            else:
                print("[aviso] Nenhuma face detectada")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()