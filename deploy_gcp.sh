#!/usr/bin/env bash
set -euo pipefail

REPO_URL="https://github.com/houliere31/ia-trading-bot.git"
TARGET_DIR="$HOME/ia-trading-bot"
TMP_ENV="/tmp/alpaca_bot_env_backup_$$"

echo "======================================================"
echo " Nettoyage Complet & Relance Propre sur Google Cloud"
echo "======================================================"

# 1. Sauvegarder le fichier .env existant (user ou root)
OLD_PID="$(pgrep -f 'bot_24_7.py' | head -n 1 || true)"
OLD_CWD=""
if [ -n "$OLD_PID" ]; then
    OLD_CWD="$(sudo readlink -f "/proc/$OLD_PID/cwd" 2>/dev/null || readlink -f "/proc/$OLD_PID/cwd" 2>/dev/null || true)"
fi

if [ -f "$TARGET_DIR/.env" ]; then
    cp "$TARGET_DIR/.env" "$TMP_ENV"
elif [ -n "$OLD_CWD" ] && sudo test -f "$OLD_CWD/.env" 2>/dev/null; then
    sudo cp "$OLD_CWD/.env" "$TMP_ENV"
    sudo chown "$USER:$USER" "$TMP_ENV"
else
    FOUND_ENV="$(sudo grep -rl 'ALPACA_API_KEY' /home /root --include='.env' 2>/dev/null | head -n 1 || true)"
    if [ -n "$FOUND_ENV" ]; then
        sudo cp "$FOUND_ENV" "$TMP_ENV"
        sudo chown "$USER:$USER" "$TMP_ENV"
    fi
fi

# 2. Arrêt et désactivation de TOUS les anciens services systemd, crontabs et processus root/user
echo "-> Arret de tous les anciens processus et services (user + root)..."
if sudo -n true 2>/dev/null; then
    sudo systemctl stop ia-trading-bot.service 2>/dev/null || true
    # Désactiver tout autre service systemd qui lançait bot_24_7.py ou bot_live_multi.py
    for unit_file in $(sudo grep -rlE 'bot_24_7\.py|bot_live_multi\.py|stop_loss_guard\.py' /etc/systemd/system/ 2>/dev/null || true); do
        svc_name="$(basename "$unit_file")"
        if [ "$svc_name" != "ia-trading-bot.service" ]; then
            echo "   Desactivation ancien service en conflit : $svc_name"
            sudo systemctl stop "$svc_name" 2>/dev/null || true
            sudo systemctl disable "$svc_name" 2>/dev/null || true
        fi
    done
    # Nettoyer d'éventuelles lignes cron qui lanceraient le bot chaque minute
    (crontab -l 2>/dev/null | grep -vE 'bot_24_7\.py|bot_live_multi\.py|stop_loss_guard\.py' || true) | crontab - 2>/dev/null || true
    (sudo crontab -l 2>/dev/null | grep -vE 'bot_24_7\.py|bot_live_multi\.py|stop_loss_guard\.py' || true) | sudo crontab - 2>/dev/null || true

    # Tuer avec sudo -9 tout ancien processus Python lancé en root ou user
    sudo pkill -9 -f "bot_24_7.py" 2>/dev/null || true
    sudo pkill -9 -f "bot_live_multi.py" 2>/dev/null || true
    sudo pkill -9 -f "stop_loss_guard.py" 2>/dev/null || true
else
    pkill -9 -f "bot_24_7.py" 2>/dev/null || true
    pkill -9 -f "bot_live_multi.py" 2>/dev/null || true
    pkill -9 -f "stop_loss_guard.py" 2>/dev/null || true
fi
sleep 2

# 3. Réparer les permissions si des fichiers appartenaient à root et synchroniser Git
if [ -d "$TARGET_DIR" ] && sudo -n true 2>/dev/null; then
    sudo chown -R "$USER:$USER" "$TARGET_DIR"
fi

if [ -d "$TARGET_DIR/.git" ]; then
    cd "$TARGET_DIR"
    git fetch origin main
    git reset --hard origin/main
elif [ -d "$TARGET_DIR" ]; then
    cd "$TARGET_DIR"
    git init
    git remote remove origin 2>/dev/null || true
    git remote add origin "$REPO_URL"
    git fetch origin main
    git checkout -f -B main origin/main
else
    git clone "$REPO_URL" "$TARGET_DIR"
    cd "$TARGET_DIR"
fi

if [ -f "$TMP_ENV" ]; then
    cp "$TMP_ENV" "$TARGET_DIR/.env"
    chmod 600 "$TARGET_DIR/.env"
    rm -f "$TMP_ENV"
    echo "-> Cles .env verifiees dans $TARGET_DIR/.env"
fi

if sudo -n true 2>/dev/null; then
    sudo chown -R "$USER:$USER" "$TARGET_DIR"
fi

# 4. Environnement virtuel Python
PY_BIN="$TARGET_DIR/venv/bin/python"
if [ ! -x "$PY_BIN" ]; then
    python3 -m venv "$TARGET_DIR/venv" || {
        sudo -n apt-get update -qq && sudo -n apt-get install -y -qq python3-venv python3-pip
        python3 -m venv "$TARGET_DIR/venv"
    }
fi
"$PY_BIN" -m pip install --quiet --upgrade pip
"$PY_BIN" -m pip install --quiet -r "$TARGET_DIR/requirements.txt"

# 5. Démarrage d'UNE SEULE instance propre via systemd
if sudo -n true 2>/dev/null; then
    sudo tee /etc/systemd/system/ia-trading-bot.service >/dev/null <<EOF
[Unit]
Description=IA Trading Bot 24/7 (Hybrid Multi-Timeframe 4h)
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
User=$USER
WorkingDirectory=$TARGET_DIR
Environment=PYTHONUNBUFFERED=1
ExecStart=$PY_BIN $TARGET_DIR/bot_24_7.py
Restart=always
RestartSec=15
StandardOutput=append:$TARGET_DIR/bot.log
StandardError=append:$TARGET_DIR/bot.log

[Install]
WantedBy=multi-user.target
EOF
    : > "$TARGET_DIR/bot.log"
    sudo systemctl daemon-reload
    sudo systemctl enable ia-trading-bot.service
    sudo systemctl restart ia-trading-bot.service
    sleep 4
else
    : > "$TARGET_DIR/bot.log"
    PYTHONUNBUFFERED=1 nohup "$PY_BIN" "$TARGET_DIR/bot_24_7.py" >> "$TARGET_DIR/bot.log" 2>&1 &
    sleep 4
fi

echo ""
echo "=== Verification des processus Python actifs (il ne doit y en avoir qu'UN SEUL) ==="
ps -ef | grep -E "bot_24_7|bot_live_multi" | grep -v grep || true
echo ""
echo "=== Dernieres lignes de $TARGET_DIR/bot.log ==="
tail -n 25 "$TARGET_DIR/bot.log" || true
