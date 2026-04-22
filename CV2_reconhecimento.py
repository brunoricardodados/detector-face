"""
Integrante 2: Reconhecimento Facial

- Treinar um modelo LBPH com os rostos capturados (ROIs).
- Realizar a predição (identificação 1-para-1) de um rosto recebido.

"""

import cv2
import numpy as np
import os

# =============================
# CONFIGURAÇÕES E CAMINHOS
# =============================

# Pasta onde o Integrante 1 salvou as fotos
DIR_FACES = "faces_detectadas" 
ARQUIVO_MODELO = "modelo_lbph_cliente.yml"


# 1. TREINAMENTO DO MODELO

# Lê as imagens salvas pela detecção, atribui uma label (ID) e treina o reconhecedor facial.
def treinar_modelo_lbph(diretorio_imagens):
    

    print("[INFO] Iniciando treinamento do modelo LBPH...")
    
    # Cria a instância do reconhecedor LBPH
    reconhecedor = cv2.face.LBPHFaceRecognizer_create()
    
    rostos = []
    ids = []
    
    # ID fixo para o cliente legítimo da conta (Autenticação 1-para-1)
    ID_CLIENTE = 1 

    if not os.path.exists(diretorio_imagens) or not os.listdir(diretorio_imagens):
        print(f"[ERRO] Nenhuma imagem encontrada na pasta '{diretorio_imagens}'. Favor capturar faces primeiro.")
        return False

    for nome_arquivo in os.listdir(diretorio_imagens):
        if nome_arquivo.endswith(".jpg") or nome_arquivo.endswith(".png"):
            caminho_completo = os.path.join(diretorio_imagens, nome_arquivo)
            
            # Carrega a imagem já em escala de cinza
            imagem = cv2.imread(caminho_completo, cv2.IMREAD_GRAYSCALE)
            
            if imagem is not None:
                rostos.append(imagem)
                ids.append(ID_CLIENTE)

    if len(rostos) > 0:
        # Treina o modelo com as ROIs e seus respectivos IDs
        reconhecedor.train(rostos, np.array(ids))
        
        # Salva o modelo treinado em um arquivo .yml
        reconhecedor.write(ARQUIVO_MODELO)
        print(f"[INFO] Modelo treinado com {len(rostos)} imagens e salvo como '{ARQUIVO_MODELO}'.")
        return True
    else:
        print("[ERRO] Não foi possível ler as imagens para treinamento.")
        return False


# 2. PREDIÇÃO (RECONHECIMENTO)

def reconhecer_cliente(roi_rosto, caminho_modelo=ARQUIVO_MODELO):
    """
    Recebe uma imagem (ROI) e tenta reconhecer.
    
    Retorna:
        id_predito: O ID que o modelo acha que é.
        confianca: A "distância" do cálculo (quanto menor, mais parecido).
    """
    # Carrega o modelo treinado
    reconhecedor = cv2.face.LBPHFaceRecognizer_create()
    
    try:
        reconhecedor.read(caminho_modelo)
    except Exception as e:
        print(f"[ERRO] Modelo não encontrado. Rode o treinamento primeiro. Detalhe: {e}")
        return None, None

    if len(roi_rosto.shape) > 2:
        roi_rosto = cv2.cvtColor(roi_rosto, cv2.COLOR_BGR2GRAY)

    # Faz a predição
    id_predito, distancia = reconhecedor.predict(roi_rosto)
    
    return id_predito, distancia


# ÁREA DE TESTE ISOLADA

if __name__ == "__main__":
    
    print("--- Teste Isolado: Módulo de Reconhecimento ---")
    
    # 1. Simula a rotina de treinamento
    sucesso_treino = treinar_modelo_lbph(DIR_FACES)
    
    if sucesso_treino:
        # 2. Simula o recebimento de uma nova face capturada (usando uma foto existente para teste)

        arquivos = os.listdir(DIR_FACES)
        if arquivos:
            imagem_teste_caminho = os.path.join(DIR_FACES, arquivos[0])
            roi_teste = cv2.imread(imagem_teste_caminho, cv2.IMREAD_GRAYSCALE)
            
            id_achado, confianca_achada = reconhecer_cliente(roi_teste)
            
            print("\n[RESULTADO DO TESTE]")
            print(f"ID Identificado: {id_achado}")
            print(f"Distância (Confiança): {confianca_achada:.2f} (Valores menores que 50/60 geralmente são bons matches)")