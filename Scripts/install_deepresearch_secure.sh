#!/bin/bash
set -e

# --- Настройки ---
HF_TOKEN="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"
SERVICE_PORT=8443            # Порт веб-сервиса
SERVICE_USER="admin"         # Пользователь для Basic Auth
SERVICE_PASS="password123"   # Пароль для Basic Auth
MODEL_DIR="$HOME/models/Tongyi-DeepResearch-30B-A3B"
ENV_FILE="$HOME/DeepResearch/.env"
LOG_DIR="$HOME/DeepResearch/logs"
LOG_FILE="$LOG_DIR/deepresearch_server.log"
MAX_LOG_SIZE=10485760  # 10 MB
SSL_DIR="$HOME/DeepResearch/ssl"

echo "=== Обновляем систему и ставим утилиты ==="
sudo apt update && sudo apt upgrade -y
sudo apt install -y build-essential git curl wget unzip ca-certificates \
    libssl-dev libffi-dev python3-dev git-lfs tmux logrotate rsync cron openssl
git lfs install

# --- Miniconda ---
echo "=== Проверяем Miniconda ==="
if [ -d "$HOME/miniconda" ]; then
    echo ">>> Miniconda уже установлена."
else
    echo ">>> Устанавливаем Miniconda..."
    wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O ~/miniconda.sh
    bash ~/miniconda.sh -b -p $HOME/miniconda
fi
export PATH="$HOME/miniconda/bin:$PATH"
if ! grep -q "miniconda/bin" ~/.bashrc; then
  echo 'export PATH="$HOME/miniconda/bin:$PATH"' >> ~/.bashrc
fi
source ~/.bashrc

conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r

# --- Окружение ---
echo "=== Создаём окружение deepresearch ==="
if conda env list | grep -q "deepresearch"; then
  echo ">>> Окружение уже существует."
else
  conda create -n deepresearch python=3.10 -y
fi
source activate deepresearch

# --- PyTorch + vLLM ---
echo "=== Устанавливаем/обновляем PyTorch и vLLM ==="
if command -v nvidia-smi &> /dev/null; then
    pip install --upgrade torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
else
    pip install --upgrade torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
fi
pip install --upgrade vllm huggingface_hub fastapi uvicorn python-multipart python-dotenv

# --- Клонируем DeepResearch ---
echo "=== Клонируем/обновляем DeepResearch ==="
if [ ! -d "$HOME/DeepResearch" ]; then
    git clone https://github.com/Alibaba-NLP/DeepResearch.git ~/DeepResearch
else
    cd ~/DeepResearch
    git pull
fi
cd ~/DeepResearch

# --- Настройка .env ---
echo "=== Настройка HuggingFace API Token ==="
if [ ! -f ".env" ]; then cp .env.example .env; fi
grep -q "^HUGGINGFACE_TOKEN=" "$ENV_FILE" && \
    sed -i "s|^HUGGINGFACE_TOKEN=.*|HUGGINGFACE_TOKEN=$HF_TOKEN|" "$ENV_FILE" || \
    echo "HUGGINGFACE_TOKEN=$HF_TOKEN" >> "$ENV_FILE"

# --- HuggingFace login через Python API ---
python - <<EOF
from huggingface_hub import login
login(token="$HF_TOKEN")
EOF

# --- Модель Tongyi-DeepResearch-30B-A3B с резервным копированием ---
mkdir -p "$MODEL_DIR"
cd ~/models || mkdir -p ~/models && cd ~/models
if [ -d "Tongyi-DeepResearch-30B-A3B" ]; then
    rsync -a --delete Tongyi-DeepResearch-30B-A3B "$MODEL_DIR.backup_$(date +%F_%H-%M)"
    cd Tongyi-DeepResearch-30B-A3B
    git pull
    git lfs pull
else
    GIT_LFS_SKIP_SMUDGE=1 git clone https://huggingface.co/Alibaba-NLP/Tongyi-DeepResearch-30B-A3B
    cd Tongyi-DeepResearch-30B-A3B
    git lfs pull
fi

# --- Проверка GPU ---
python - <<'EOF'
import torch
print(">>> torch.cuda.is_available():", torch.cuda.is_available())
if torch.cuda.is_available():
    print(">>> CUDA device:", torch.cuda.get_device_name(0))
EOF

# --- Тестовый inference ---
cd ~/DeepResearch/inference
cat > test_input.txt <<EOF
Explain briefly: What is DeepResearch?
EOF
bash run_react_infer.sh test_input.txt > test_output.txt || true
echo ">>> Первые 20 строк результата:"
head -n 20 test_output.txt

# --- Логи с ротацией ---
mkdir -p "$LOG_DIR"
touch "$LOG_FILE"
cat > ~/deepresearch_logrotate.conf <<EOF
$LOG_FILE {
    size 10M
    rotate 5
    compress
    missingok
    notifempty
    copytruncate
}
EOF
logrotate -f ~/deepresearch_logrotate.conf

# --- SSL сертификат ---
mkdir -p "$SSL_DIR"
openssl req -x509 -nodes -days 365 -newkey rsa:2048 \
    -keyout "$SSL_DIR/server.key" -out "$SSL_DIR/server.crt" \
    -subj "/C=US/ST=CA/L=City/O=DeepResearch/OU=Dev/CN=localhost"

# --- Web-сервис с Basic Auth ---
cat > run_server_secure.py <<'PYCODE'
import os
import subprocess
import uvicorn
from fastapi import FastAPI, Depends, HTTPException, status
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from deepresearch import DeepResearch

MODEL_DIR = "./models/Tongyi-DeepResearch-30B-A3B"
if os.path.isdir(MODEL_DIR):
    os.chdir(MODEL_DIR)
    subprocess.run(["git", "pull"])
    subprocess.run(["git", "lfs", "pull"])
os.chdir(os.path.dirname(os.path.abspath(__file__)))

app = FastAPI()
security = HTTPBasic()
USER = os.getenv("SERVICE_USER", "admin")
PASSWD = os.getenv("SERVICE_PASS", "password123")
dr = DeepResearch(model_path=MODEL_DIR, hf_token=os.getenv("HUGGINGFACE_TOKEN"))

def auth(credentials: HTTPBasicCredentials = Depends(security)):
    if credentials.username != USER or credentials.password != PASSWD:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED)
    return credentials.username

@app.get("/")
async def root(user: str = Depends(auth)):
    return {"message": "DeepResearch API работает! Используй /infer"}

@app.get("/infer")
async def infer(query: str, user: str = Depends(auth)):
    result = dr.run(query)
    return {"query": query, "result": result}

if __name__ == "__main__":
    uvicorn.run("run_server_secure:app", host="0.0.0.0",
                port=int(os.getenv("SERVICE_PORT", 8443)),
                ssl_certfile="./ssl/server.crt",
                ssl_keyfile="./ssl/server.key")
PYCODE

export SERVICE_USER=$SERVICE_USER
export SERVICE_PASS=$SERVICE_PASS
export SERVICE_PORT=$SERVICE_PORT

# --- Автозапуск systemd/tmux ---
if pidof systemd &>/dev/null; then
    SERVICE_FILE=/etc/systemd/system/deepresearch_secure.service
    sudo bash -c "cat > $SERVICE_FILE" <<EOF
[Unit]
Description=DeepResearch Secure Web Service
After=network.target

[Service]
Type=simple
User=%u
WorkingDirectory=/home/%u/DeepResearch
Environment="PATH=/home/%u/miniconda/envs/deepresearch/bin:/usr/bin:/bin"
Environment="SERVICE_USER=$SERVICE_USER"
Environment="SERVICE_PASS=$SERVICE_PASS"
Environment="SERVICE_PORT=$SERVICE_PORT"
ExecStart=/home/%u/miniconda/envs/deepresearch/bin/python run_server_secure.py
Restart=always
StandardOutput=append:/home/%u/DeepResearch/logs/deepresearch_server.log
StandardError=append:/home/%u/DeepResearch/logs/deepresearch_server.log

[Install]
WantedBy=multi-user.target
EOF
    sudo systemctl daemon-reload
    sudo systemctl enable deepresearch_secure.service
    sudo systemctl start deepresearch_secure.service
else
    if ! command -v tmux &>/dev/null; then sudo apt install -y tmux; fi
    echo "tmux new-session -d -s deepresearch_secure 'cd ~/DeepResearch && source ~/miniconda/bin/activate deepresearch && python run_server_secure.py >> ~/DeepResearch/logs/deepresearch_server.log 2>&1'" >> ~/.bashrc
fi

# --- Запуск веб-сервиса сразу через nohup ---
nohup bash -c "source ~/miniconda/bin/activate deepresearch && python ~/DeepResearch/run_server_secure.py >> ~/DeepResearch/logs/deepresearch_server.log 2>&1" &

# --- Автоматическая проверка обновлений через cron ---
CRON_SCRIPT="$HOME/DeepResearch/update_model_repo.sh"
UPDATE_LOG="$HOME/DeepResearch/logs/update.log"
mkdir -p "$(dirname "$UPDATE_LOG")"
cat > $CRON_SCRIPT <<'EOF'
#!/bin/bash
set -e
MODEL_DIR="$HOME/models/Tongyi-DeepResearch-30B-A3B"
BACKUP_DIR="$HOME/models/Tongyi-DeepResearch-30B-A3B_backup_$(date +%F_%H-%M)"
REPO_DIR="$HOME/DeepResearch"
LOG_FILE="$HOME/DeepResearch/logs/update.log"

echo "=== Обновление DeepResearch и модели: $(date) ===" >> "$LOG_FILE"
if [ -d "$MODEL_DIR" ]; then
    rsync -a --delete "$MODEL_DIR" "$BACKUP_DIR" >> "$LOG_FILE" 2>&1
    cd "$MODEL_DIR"
    git pull >> "$LOG_FILE" 2>&1
    git lfs pull >> "$LOG_FILE" 2>&1
fi
if [ -d "$REPO_DIR" ]; then
    cd "$REPO_DIR"
    git pull >> "$LOG_FILE" 2>&1
fi
echo "=== Обновление завершено: $(date) ===" >> "$LOG_FILE"
EOF
chmod +x $CRON_SCRIPT
(crontab -l 2>/dev/null; echo "0 */6 * * * bash $CRON_SCRIPT") | crontab -
echo ">>> Автоматическая проверка обновлений каждые 6 часов настроена."

echo "=== Установка завершена! Web-сервис доступен: https://<IP_или_хост>:$SERVICE_PORT ==="
echo ">>> Логи сервиса: $LOG_FILE"
echo ">>> Пользователь/пароль для входа: $SERVICE_USER / $SERVICE_PASS"
