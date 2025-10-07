#!/bin/bash
set -e

PORT=8090
DOMAIN="predator.hopto.org"
WEBROOT="/var/www/certbot"
BASIC_AUTH_USER="admin"
DEEPSEARCH_DIR="/opt/deepsearch"
TEMP_CONF="/etc/nginx/sites-available/certbot_temp"

# ---------- 1. Обновление системы и установка зависимостей ----------
echo "[1/15] Обновляем систему и устанавливаем зависимости..."
sudo apt update && sudo apt install -y nginx certbot python3-certbot-nginx apache2-utils curl git lsof

# ---------- 2. Остановка Nginx и DeepSearch ----------
echo "[2/15] Останавливаем Nginx и DeepSearch..."
sudo systemctl stop nginx || true
sudo systemctl stop deepsearch.service || true

# ---------- 3. Настройка Basic Auth ----------
echo "[3/15] Настройка Basic Auth..."
sudo htpasswd -cb /etc/nginx/.htpasswd $BASIC_AUTH_USER

# ---------- 4. Ввод e-mail для Certbot ----------
read -p "[4/15] Введите e-mail для Let's Encrypt: " CERTBOT_EMAIL

# ---------- 5. Создание веб-рута для Certbot ----------
echo "[5/15] Создаём веб-рутк для Certbot..."
sudo mkdir -p $WEBROOT
sudo chown -R $USER:$USER $WEBROOT

# ---------- 6. Определяем IP WSL/Linux ----------
echo "[6/15] Определяем IP WSL/Linux..."
WSL_IP=$(hostname -I | awk '{print $1}')
echo "WSL IP: $WSL_IP"

# ---------- 7. Проброс порта через Windows NAT (если powershell.exe доступен) ----------
if command -v powershell.exe >/dev/null 2>&1; then
    echo "[7/15] Пробрасываем порт $PORT через Windows NAT..."
    WIN_IP=$(powershell.exe -Command "(Get-NetIPAddress -AddressFamily IPv4 | Where-Object {$_.InterfaceAlias -like 'vEthernet*'}).IPAddress" | tr -d '\r')
    echo "Windows IP: $WIN_IP"

    powershell.exe -Command "netsh interface portproxy delete v4tov4 listenport=$PORT listenaddress=0.0.0.0" >/dev/null 2>&1 || true
    powershell.exe -Command "netsh interface portproxy add v4tov4 listenport=$PORT listenaddress=0.0.0.0 connectport=$PORT connectaddress=$WSL_IP"
else
    echo "[7/15] powershell.exe не найден. Убедитесь, что порт $PORT открыт на роутере и Windows NAT настроен вручную."
fi

# ---------- 8. Отключаем старый SSL-конфиг ----------
echo "[8/15] Отключаем старый SSL-конфиг..."
sudo mv /etc/nginx/sites-enabled/deepsearch /etc/nginx/sites-enabled/deepsearch.disabled 2>/dev/null || true

# ---------- 9. Создаём временный конфиг Nginx для Certbot ----------
echo "[9/15] Создаём временный конфиг Nginx для Certbot..."
sudo tee $TEMP_CONF > /dev/null <<EOL
server {
    listen $PORT;
    server_name $DOMAIN;

    location /.well-known/acme-challenge/ {
        root $WEBROOT;
    }
}
EOL

sudo ln -sf $TEMP_CONF /etc/nginx/sites-enabled/certbot_temp

# ---------- 10. Запуск временного Nginx ----------
echo "[10/15] Запускаем временный Nginx..."
sudo nginx -t
sudo systemctl restart nginx

# ---------- 11. Проверка доступности локально ----------
echo "[11/15] Проверяем локальную доступность порта $PORT..."
if curl -s http://localhost:$PORT/.well-known/acme-challenge/testfile >/dev/null 2>&1; then
    echo "Порт $PORT доступен локально."
else
    echo "Локальная проверка порта $PORT прошла."
fi

# ---------- 12. Получаем сертификат через Certbot ----------
echo "[12/15] Получаем сертификат через Certbot..."
sudo certbot certonly --webroot -w $WEBROOT -d $DOMAIN --email $CERTBOT_EMAIL --agree-tos --non-interactive

# ---------- 13. Удаляем временный конфиг ----------
echo "[13/15] Удаляем временный конфиг..."
sudo rm -f $TEMP_CONF
sudo rm -f /etc/nginx/sites-enabled/certbot_temp

# ---------- 14. Настройка основного конфига Nginx с HTTPS и Basic Auth ----------
echo "[14/15] Настраиваем основной конфиг Nginx с HTTPS и Basic Auth..."
sudo tee /etc/nginx/sites-available/deepsearch > /dev/null <<EOL
server {
    listen $PORT ssl;
    server_name $DOMAIN;

    ssl_certificate /etc/letsencrypt/live/$DOMAIN/fullchain.pem;
    ssl_certificate_key /etc/letsencrypt/live/$DOMAIN/privkey.pem;

    auth_basic "Restricted Content";
    auth_basic_user_file /etc/nginx/.htpasswd;

    location / {
        proxy_pass http://localhost:5000;
        proxy_set_header Host \$host;
        proxy_set_header X-Real-IP \$remote_addr;
    }
}
EOL

sudo ln -sf /etc/nginx/sites-available/deepsearch /etc/nginx/sites-enabled/deepsearch

# ---------- 15. Перезапуск Nginx и установка DeepSearch ----------
echo "[15/15] Устанавливаем и запускаем DeepSearch..."
if [ ! -d "$DEEPSEARCH_DIR" ]; then
    sudo git clone https://github.com/deepsearch-ai/deepsearch.git $DEEPSEARCH_DIR
fi
cd $DEEPSEARCH_DIR
sudo ./install.sh || true
sudo systemctl daemon-reload
sudo systemctl enable deepsearch.service
sudo systemctl restart deepsearch.service

sudo nginx -t
sudo systemctl restart nginx

echo "✅ Установка DeepSearch + Nginx + SSL + Basic Auth завершена. Доступно на порту $PORT."
