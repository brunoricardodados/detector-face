# Autenticação Facial com Liveness

Sistema de autenticação facial em tempo real com verificação de vivacidade (liveness detection), desenvolvido para mitigar fraudes em contextos bancários e financeiros.

O pipeline valida se o usuário é uma pessoa real, presente no momento da autenticação e devidamente autorizada, bloqueando tentativas com fotos, vídeos, telas ou máscaras.

---

## Problema de Negócio

Soluções tradicionais de autenticação facial são vulneráveis a ataques de spoofing (ex: fotos ou vídeos).  
Este projeto resolve esse gap adicionando uma camada ativa de verificação de vida, reduzindo riscos operacionais e financeiros.

---

## Arquitetura da Solução

O sistema opera em tempo real via webcam e executa três etapas sequenciais:

### 1. Detecção de Face
- Identifica o rosto no frame
- Recorta a região de interesse (ROI)
- Remove interferências de fundo  
- Tecnologia: Haar Cascade (OpenCV)

### 2. Reconhecimento Facial
- Compara a ROI com modelo previamente treinado
- Utiliza algoritmo LBPH (Local Binary Pattern Histogram)
- Critério:
  - Confiança < 60 → usuário autenticado
  - Caso contrário → rejeição

### 3. Verificação de Liveness
Validação baseada em dois fatores simultâneos:

**Movimento (rotação de cabeça)**
- Estimado via SolvePnP
- Exige rotação mínima de 15° no eixo Y (yaw)

**Profundidade facial**
- Estimada com MiDaS (deep learning)
- Mede variação de profundidade
- Regra:
  - Variância > 150 → estrutura 3D (face real)
  - Caso contrário → possível superfície plana (fraude)

---

## Tratamento de Fraudes

Se qualquer etapa falhar:

- O frame é capturado automaticamente
- Salvo na pasta: `evidencias_rejeicao/`
- Um log JSON é gerado com:
  - Data e hora
  - Motivo da rejeição

Simula um fluxo real de auditoria e revisão antifraude.

---

## Estrutura do Projeto

| Arquivo | Responsabilidade |
|--------|----------------|
| CV1_deteccao.py | Detecção facial e captura de ROI |
| CV2_reconhecimento.py | Treinamento e inferência com LBPH |
| CV4_pipeline.py | Orquestração do pipeline completo |
| face_landmarker.task | Modelo de landmarks faciais (MediaPipe) |
| faces_detectadas/ | Base de imagens para treino |
| modelo_lbph_cliente.yml | Modelo treinado |
| evidencias_rejeicao/ | Evidências e logs de falhas |

---

## Como Executar

### 1. Instalar dependências
pip install opencv-python opencv-contrib-python numpy mediapipe==0.10.33 torch torchvision timm

### 2. Baixar modelo de landmarks
https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task

Colocar o arquivo na raiz do projeto.

### 3. Capturar imagens de treino
- Executar: CV1_deteccao.py  
- Pressionar **S** ~10 vezes com o rosto enquadrado  
- Pressionar **ESC** para sair  

### 4. Rodar o pipeline
Executar: CV4_pipeline.py

### 5. Ajuste de webcam (se necessário)
Alterar:
VideoCapture(0) → VideoCapture(1)

---

## Stack Tecnológica

| Tecnologia | Uso |
|-----------|----|
| OpenCV | Detecção facial, LBPH, SolvePnP |
| MediaPipe | Extração de landmarks faciais |
| PyTorch | Base para modelos de deep learning |
| MiDaS | Estimativa de profundidade monocular |

---

## Diferenciais do Projeto

- Pipeline completo de autenticação em tempo real  
- Combinação de visão computacional clássica + deep learning  
- Implementação prática de anti-spoofing  
- Simulação de fluxo antifraude corporativo  
- Estrutura modular e escalável  

---

## Possíveis Evoluções

- Integração com APIs bancárias  
- Deploy em cloud (AWS / Azure)  
- Substituição do LBPH por embeddings (FaceNet / ArcFace)  
- Otimização para dispositivos mobile  
- Monitoramento em tempo real com dashboards  

---

## Contexto

Projeto desenvolvido com foco em aplicações reais de segurança digital, especialmente em ambientes financeiros, onde autenticação robusta é crítica para prevenção de fraudes.

---