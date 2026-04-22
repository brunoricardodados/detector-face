"""
Arquiteto de Integracao e Tratamento de Excecoes

Pipeline completo de autenticacao facial da Quantum Finance.
Une deteccao (Int.1), reconhecimento (Int.2) e liveness (Int.3)
em um fluxo continuo com esteira de rejeicao.

Dependencias:
    pip install opencv-python numpy mediapipe torch torchvision timm

Uso:
    1. Tenha as faces do cliente salvas na pasta 'faces_detectadas/'
    2. Tenha o modelo treinado 'modelo_lbph_cliente.yml'
       (rode CV2_reconhecimento.py antes se ainda nao tiver)
    3. Execute: python CV4_pipeline.py
"""

import cv2
import numpy as np
import torch
import os
import json
from datetime import datetime

import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

import CV1_deteccao
import CV2_reconhecimento


# configuracoes gerais

PASTA_EVIDENCIAS = "evidencias_rejeicao"
ARQUIVO_LOG = os.path.join(PASTA_EVIDENCIAS, "log_rejeicoes.json")
LIMIAR_CONFIANCA = 60          # lbph: abaixo disso = cliente valido
MIN_DEPTH_VARIANCE = 150       # midas: variancia minima pra considerar 3d
MIN_YAW_ANGLE = 15             # graus minimos de rotacao lateral
MODELO_LBPH = "modelo_lbph_cliente.yml"
LANDMARKER_PATH = "face_landmarker.task"

os.makedirs(PASTA_EVIDENCIAS, exist_ok=True)


# bloco 1 - inicializacao dos modelos pesados (roda uma vez so)

def inicializar_landmarker():
    """Carrega o detector de landmarks do MediaPipe."""
    if not os.path.exists(LANDMARKER_PATH):
        print(f"[erro] Arquivo '{LANDMARKER_PATH}' nao encontrado.")
        print("       Baixe em: https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task")
        return None

    base_options = mp_python.BaseOptions(model_asset_path=LANDMARKER_PATH)
    options = vision.FaceLandmarkerOptions(
        base_options=base_options,
        output_face_blendshapes=False,
        output_facial_transformation_matrixes=False,
        num_faces=1
    )
    return vision.FaceLandmarker.create_from_options(options)


def inicializar_midas():
    """Carrega o modelo MiDaS para estimativa de profundidade."""
    try:
        midas = torch.hub.load("intel-isl/MiDaS", "MiDaS_small")
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        midas.to(device)
        midas.eval()

        transforms = torch.hub.load("intel-isl/MiDaS", "transforms")
        transform = transforms.small_transform

        print(f"[info] MiDaS carregado no dispositivo: {device}")
        return midas, transform, device
    except Exception as e:
        print(f"[erro] Falha ao carregar MiDaS: {e}")
        return None, None, None


# bloco 2 - esteira de rejeicao (salvar evidencia + simular envio)

def salvar_evidencia(frame, motivo):
    """
    Salva o frame como imagem de evidencia e registra no log JSON.
    Simula o envio para a equipe de IA.
    """
    agora = datetime.now()
    timestamp = agora.strftime("%Y%m%d_%H%M%S")
    nome_imagem = f"evidencia_{timestamp}.jpg"
    caminho_imagem = os.path.join(PASTA_EVIDENCIAS, nome_imagem)

    cv2.imwrite(caminho_imagem, frame)

    registro = {
        "data_hora": agora.isoformat(),
        "motivo": motivo,
        "imagem": caminho_imagem
    }

    # carrega log existente ou cria novo
    historico = []
    if os.path.exists(ARQUIVO_LOG):
        try:
            with open(ARQUIVO_LOG, "r", encoding="utf-8") as f:
                historico = json.load(f)
        except (json.JSONDecodeError, IOError):
            historico = []

    historico.append(registro)

    with open(ARQUIVO_LOG, "w", encoding="utf-8") as f:
        json.dump(historico, f, indent=2, ensure_ascii=False)

    print(f"[rejeicao] Motivo: {motivo}")
    print(f"[rejeicao] Evidencia salva em: {caminho_imagem}")
    print(f"[rejeicao] Enviando evidencia para equipe de IA para revisao dos parametros...")

    return registro


# bloco 3 - liveness (adaptado do int.3 para rodar local, sem colab)

def verificar_liveness(frame_rgb, landmarker, midas, transform, device):
    """
    Recebe um frame RGB (numpy array) e executa a validacao de liveness.

    Retorna:
        aprovado (bool): True se passou nos dois testes
        detalhes (dict): yaw, pitch, roll, variancia, motivo
    """
    h_img, w_img, _ = frame_rgb.shape

    # converte pra formato do mediapipe
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
    resultado = landmarker.detect(mp_image)

    if not resultado.face_landmarks:
        return False, {"motivo": "Liveness: nenhum landmark facial detectado"}

    landmarks = resultado.face_landmarks[0]

    # extrair roi a partir dos landmarks
    x_min = min(lm.x for lm in landmarks)
    x_max = max(lm.x for lm in landmarks)
    y_min = min(lm.y for lm in landmarks)
    y_max = max(lm.y for lm in landmarks)

    margem = 0.1
    x1 = max(0, int((x_min - margem) * w_img))
    y1 = max(0, int((y_min - margem) * h_img))
    x2 = min(w_img, int((x_max + margem) * w_img))
    y2 = min(h_img, int((y_max + margem) * h_img))

    roi_face = frame_rgb[y1:y2, x1:x2]

    if roi_face.size == 0:
        return False, {"motivo": "Liveness: ROI facial vazia"}

    # pose 3d via solvepnp
    face_3d = []
    face_2d = []
    pontos_chave = [1, 152, 226, 446, 57, 287]

    for idx, lm in enumerate(landmarks):
        if idx in pontos_chave:
            x = int(lm.x * w_img)
            y = int(lm.y * h_img)
            face_2d.append([x, y])
            face_3d.append([lm.x, lm.y, lm.z])

    face_2d = np.array(face_2d, dtype=np.float64)
    face_3d = np.array(face_3d, dtype=np.float64)

    focal_length = 1 * w_img
    cam_matrix = np.array([
        [focal_length, 0, w_img / 2],
        [0, focal_length, h_img / 2],
        [0, 0, 1]
    ])
    dist_matrix = np.zeros((4, 1), dtype=np.float64)

    sucesso, rot_vec, trans_vec = cv2.solvePnP(face_3d, face_2d, cam_matrix, dist_matrix)
    rmat, _ = cv2.Rodrigues(rot_vec)
    angulos, _, _, _, _, _ = cv2.RQDecomp3x3(rmat)

    pitch = angulos[0] * 360
    yaw = angulos[1] * 360
    roll = angulos[2] * 360

    # profundidade com midas (so no roi)
    input_batch = transform(roi_face).to(device)

    with torch.no_grad():
        prediction = midas(input_batch)
        prediction = torch.nn.functional.interpolate(
            prediction.unsqueeze(1),
            size=roi_face.shape[:2],
            mode="bicubic",
            align_corners=False,
        ).squeeze()

    depth_map = prediction.cpu().numpy()
    depth_variance = np.std(depth_map)

    # decisao
    eh_3d = depth_variance > MIN_DEPTH_VARIANCE
    eh_rotacionado = abs(yaw) > MIN_YAW_ANGLE

    detalhes = {
        "yaw": round(yaw, 2),
        "pitch": round(pitch, 2),
        "roll": round(roll, 2),
        "variancia_profundidade": round(depth_variance, 2),
        "superficie_3d": eh_3d,
        "rotacao_ok": eh_rotacionado
    }

    if eh_3d and eh_rotacionado:
        detalhes["motivo"] = "Liveness aprovado"
        return True, detalhes
    elif eh_3d and not eh_rotacionado:
        detalhes["motivo"] = "Liveness recusado: falta rotacao (rosto de frente)"
        return False, detalhes
    else:
        detalhes["motivo"] = "Liveness recusado: superficie plana (possivel fraude 2D)"
        return False, detalhes


# bloco 4 - pipeline principal

def executar_pipeline():
    """
    Fluxo completo:
        etapa 1 - deteccao de face (int.1)
        etapa 2 - reconhecimento facial (int.2)
        etapa 3 - verificacao de liveness (int.3)
        rejeicao - salva evidencia se qualquer etapa falhar
    """

    # inicializar modelos pesados uma vez
    print("[info] Carregando modelos...")
    landmarker = inicializar_landmarker()
    midas, transform, device = inicializar_midas()

    if landmarker is None or midas is None:
        print("[erro] Nao foi possivel carregar os modelos. Abortando.")
        return

    # checar se o modelo lbph existe
    if not os.path.exists(MODELO_LBPH):
        print(f"[info] Modelo '{MODELO_LBPH}' nao encontrado. Treinando agora...")
        sucesso = CV2_reconhecimento.treinar_modelo_lbph(CV2_reconhecimento.DIR_FACES)
        if not sucesso:
            print("[erro] Falha no treinamento. Verifique a pasta de faces.")
            return

    # iniciar webcam
    print("[info] Iniciando webcam...")
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("[erro] Nao foi possivel acessar a webcam.")
        print("       Tente mudar o indice: VideoCapture(1) ou VideoCapture(2)")
        return

    print("[info] Pipeline ativo. Pressione ESC para sair.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[erro] Falha ao capturar frame.")
            break

        texto_tela = ""
        cor_tela = (255, 255, 255)

        # etapa 1: deteccao (int.1)
        roi, face_bbox = CV1_deteccao.process_frame(frame)

        if roi is None or face_bbox is None:
            texto_tela = "Sem rosto detectado"
            cor_tela = (0, 0, 255)
            cv2.putText(frame, texto_tela, (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, cor_tela, 2)
            cv2.imshow("Quantum Finance - Autenticacao", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == 27:
                break
            continue

        x, y, w, h = face_bbox
        cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 255, 0), 2)

        # etapa 2: reconhecimento (int.2)
        id_predito, confianca = CV2_reconhecimento.reconhecer_cliente(roi)

        if id_predito is None or confianca is None:
            salvar_evidencia(frame, "Reconhecimento: modelo nao carregado")
            texto_tela = "Erro no modelo"
            cor_tela = (0, 0, 255)

        elif id_predito != 1 or confianca >= LIMIAR_CONFIANCA:
            salvar_evidencia(frame,
                f"Reconhecimento: cliente nao identificado "
                f"(id={id_predito}, confianca={confianca:.1f})")
            texto_tela = f"Acesso negado - Conf: {confianca:.1f}"
            cor_tela = (0, 0, 255)

        else:
            # etapa 3: liveness (int.3)
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            aprovado, detalhes = verificar_liveness(
                frame_rgb, landmarker, midas, transform, device
            )

            if aprovado:
                texto_tela = "Acesso autorizado"
                cor_tela = (0, 255, 0)
                print(f"[ok] Cliente autenticado | Yaw: {detalhes['yaw']} | "
                      f"Var: {detalhes['variancia_profundidade']}")
            else:
                salvar_evidencia(frame, detalhes["motivo"])
                texto_tela = "Acesso negado - Liveness"
                cor_tela = (0, 0, 255)

        # desenhar resultado na tela
        cv2.putText(frame, texto_tela, (x, y - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, cor_tela, 2)
        cv2.imshow("Quantum Finance - Autenticacao", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == 27:
            break

    cap.release()
    cv2.destroyAllWindows()
    print("[info] Pipeline encerrado.")


if __name__ == "__main__":
    executar_pipeline()