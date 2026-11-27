# CHEGUEI-hardware

Sistema de reconhecimento facial para uso em hardware embarcado (controle de acesso, presença, etc.). Permite **cadastrar colaboradores** por foto e **reconhecer em tempo real** quem está na frente da câmera, usando dados (rostos e encodings) vindos de uma API/banco de dados. Pensado para rodar em postos com câmera e integração com um backend (API) que centraliza usuários e encodings faciais.

---

## Visão Geral

- **Problema que resolve:** Autenticação/identificação por rosto em pontos físicos (ex.: catraca, totem), sem depender só de senha ou cartão, com dados de rostos sincronizados com uma API.
- **Para quem foi feito:** Equipes que precisam de controle de acesso ou registro de presença por reconhecimento facial, com backend próprio.
- **Contexto de uso:** Posto com câmera (ex.: Windows/Linux embarcado) que consome uma API REST para listar usuários com face cadastrada e para enviar novos cadastros (foto + encoding).

---

## Tecnologias

- **Python 3.12**
- **dlib** — detecção de faces e encodings (no Windows: instalar via `.whl`, ver seção *Como rodar*)
- **face_recognition** — reconhecimento e comparação de rostos
- **OpenCV (cv2)** — captura de vídeo e exibição
- **requests** — cliente HTTP para a API
- **pytest** + **pytest-cov** + **pytest-mock** — testes e cobertura

---

## Funcionalidades

- **Registro de colaborador:** captura de foto pela câmera, cadastro de nome/usuário/email e envio à API (face_encodings + imagem em base64). Se o usuário já existir, é feito PATCH.
- **Reconhecimento em tempo real:** carrega da API os usuários com face cadastrada, exibe o vídeo e identifica quem está na frente da câmera (ou “Desconhecido”), com tolerância configurável.
- **Cliente de API reutilizável:** módulo `base.api` com GET, POST, PATCH, verificação de usuário existente e listagem de usuários com encodings.
- **Carregamento de faces da API:** ao iniciar reconhecimento, o sistema busca da API todos os usuários com `face_encodings` válidos (128 valores) e usa no comparador.

---

## Como rodar o projeto

### Pré-requisitos

- Python 3.12
- Câmera conectada (para registro e reconhecimento)
- API backend rodando e acessível (ex.: `http://127.0.0.1:8000/api/`)

### Variáveis de ambiente / configuração

A base da API é definida em **`utils/defaults_vars.py`**:

```python
API = os.environ.get(
    "CHEGUEI_API_URL", "http://127.0.0.1:8000/api"
)  # defina CHEGUEI_API_URL para o endereço da sua API
```

Outras opções no mesmo arquivo: `TOLERANCE` (similaridade facial), `KNOWN_FACES_DIR`, espessura de caixa/fonte no vídeo.

Credenciais (lidas de variáveis de ambiente — **nunca** coloque os valores no código):

| Variável | Uso |
| --- | --- |
| `HARDWARE_SERVICE_TOKEN` | Token DRF da conta de serviço do terminal. Enviado como `Authorization: Token <token>` em todos os GET/POST/PATCH (`/core/user/`, `/registration/enterprise/`, `/registration/employee/`). Sem ele a API responde **401**. |
| `CHEGUEI_API_URL` | Endereço da API (ex.: `https://api.exemplo.com/api`). Padrão: `http://127.0.0.1:8000/api`. |
| `HARDWARE_API_KEY` | Chave compartilhada enviada como `X-Hardware-Api-Key` no registro de ponto (`/beat/journey_record/beat/`). Deve ser igual a `HARDWARE_API_KEY` da API. |

O registro de ponto **não** envia o token de serviço: a rota é pública e o DRF rejeitaria a batida com 401 caso o token estivesse inválido/revogado.

#### Criando a conta de serviço e o token (na API `CHEGUEI-api`)

Execute uma vez, no servidor da API, com o ambiente da API ativado:

1. Crie um usuário dedicado ao terminal, sem senha utilizável (não faz login, só autentica por token):

   ```bash
   python manage.py shell -c "from django.contrib.auth import get_user_model; U = get_user_model(); u, _ = U.objects.get_or_create(username='hardware_terminal'); u.set_unusable_password(); u.save()"
   ```

2. Gere o token da conta:

   ```bash
   python manage.py drf_create_token hardware_terminal
   ```

   Para trocar um token vazado/antigo: `python manage.py drf_create_token -r hardware_terminal`. O token anterior para de funcionar na hora, então atualize os terminais logo em seguida.

3. Defina o token no terminal antes de iniciar o `main.py`:

   ```bash
   # Windows (PowerShell)
   $env:HARDWARE_SERVICE_TOKEN = "<token gerado>"
   $env:HARDWARE_API_KEY = "<mesma chave configurada na API>"
   # Linux
   export HARDWARE_SERVICE_TOKEN="<token gerado>"
   export HARDWARE_API_KEY="<mesma chave configurada na API>"
   ```

A conta **não** precisa ser `is_staff`: as rotas usadas pelo terminal exigem apenas `IsAuthenticated`. Use uma conta exclusiva por instalação para poder revogar o token sem afetar usuários reais.

### Passo a passo

1. Clone o repositório e entre na pasta:

   ```bash
   git clone <url-do-repositorio>
   cd CHEGUEI-hardware
   ```

2. Crie e ative um ambiente virtual (recomendado):

   ```bash
   python -m venv .venv
   .venv\Scripts\activate   # Windows
   # source .venv/bin/activate   # Linux/macOS
   ```

3. Instale as dependências:

   ```bash
   pip install -r requirements.txt
   ```

4. **Windows + Python 3.12:** instale o dlib via wheel (ex.: o que está no projeto ou o do link abaixo):

   ```bash
   pip install dlib-19.24.99-cp312-cp312-win_amd64.whl
   ```

   Se não tiver o `.whl` no projeto, é possível usar um build compatível, por exemplo: [Dlib Windows Python 3.x](https://github.com/z-mahmud22/Dlib_Windows_Python3.x).

5. Ajuste a URL da API em `utils/defaults_vars.py` (variável `API`) e defina `HARDWARE_SERVICE_TOKEN` e `HARDWARE_API_KEY` (ver *Credenciais* acima).

6. Execute o sistema:

   ```bash
   python main.py
   ```

No menu: **1** = Registrar colaborador, **2** = Reconhecimento (faces da API), **3** = Sair.

---

## Arquitetura

- **Tipo:** aplicação monolítica em Python, pensada para rodar em um único processo (ex.: máquina com câmera).
- **Estrutura de pastas:**
  - **`base/`** — núcleo: `api.py` (cliente HTTP), `video.py` (captura e detecção de faces), `load_faces.py` (carrega encodings/nomes da API).
  - **`operations/`** — fluxos: `f_registration.py` (registro de face + envio à API), `f_recognition.py` (reconhecimento em tempo real).
  - **`utils/`** — configuração centralizada em `defaults_vars.py`.
- **Padrões:** uso de classes para Video/Registration/Recognition; API encapsulada em `APIRequest` com métodos GET/POST/PATCH e serialização de encodings (numpy → list) para JSON.

---

## Regras de negócio

- **Registro:** no frame deve haver **exatamente uma face**; múltiplas faces ou nenhuma impedem o registro e exibem mensagem ao usuário.
- **Cadastro na API:** é obrigatório informar **nome/usuário** e **email** (com `@`). A foto é salva localmente e também enviada em base64 junto com o encoding facial.
- **Encoding:** apenas encodings com **128 valores** são aceitos na API e no carregamento para reconhecimento; usuários com encoding inválido são ignorados ao carregar faces.
- **Usuário já existente:** se já existir usuário com o mesmo `username` na API, o sistema faz **PATCH** (atualização) em vez de POST.
- **Reconhecimento:** a similaridade é definida por **TOLERANCE** em `defaults_vars.py` (ex.: 0,6). Abaixo ou igual = reconhecido; acima = “Desconhecido”.
- **Faces conhecidas:** vêm somente da API (endpoint que retorna usuários com `face_encodings`). Não há uso de pasta local de fotos para o modo reconhecimento.

---

## Testes

- **Ferramentas:** pytest, pytest-cov, pytest-mock.
- **Configuração:** `pytest.ini` (testes em `tests/`, cobertura em `base`, `operations`, `utils`).
- **Como rodar:**

  ```bash
  pytest
  ```

  Com relatório de cobertura no terminal (e opcionalmente HTML/XML conforme `pytest.ini`):

  ```bash
  pytest --cov=base --cov=operations --cov=utils --cov-report=term-missing
  ```

- **Marcadores:** `unit`, `integration`, `slow` (definidos em `pytest.ini`).

---

## Uso rápido do cliente de API

Definir o endpoint em `utils/defaults_vars.py` (variável `API`) e usar o cliente assim:

```python
from base.api import APIRequest

# GET em um usuário
api_client = APIRequest(endpoint="core/user/1")
data = api_client.get_request()

# Listar usuários com face cadastrada (usado internamente no reconhecimento)
api_client = APIRequest(endpoint="core/user/")
users = api_client.get_users_with_faces()
```

Exemplos completos de fluxo: **registro** em `operations/f_registration.py`, **reconhecimento** (e carregamento de faces) em `operations/f_recognition.py` e `base/load_faces.py`.

---

## Observações / Próximos passos

- **dlib no Windows:** para Python 3.12 é necessário usar um wheel compatível (ex.: o indicado acima); instalação por `pip install dlib` pode falhar sem compilador.
- **Câmera:** em máquinas com várias câmeras, o índice pode ser alterado no construtor de `Video` (padrão `camera_index=0`).
- Manter `README.md` alinhado a mudanças de setup, stack e regras de negócio.
