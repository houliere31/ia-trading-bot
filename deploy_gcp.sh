#!/usr/bin/env bash
set -euo pipefail

REPO_URL="https://github.com/houliere31/ia-trading-bot.git"
TARGET_DIR="$HOME/ia-trading-bot"
TMP_ENV="/tmp/alpaca_bot_env_backup_$$"

echo "======================================================"
echo " Mise a jour & Relance du Robot 24/7 sur Google Cloud"
echo "======================================================"

# 1. Repérer le dossier, le Python et le fichier .env de l'ancien processus avant de le couper
OLD_PID="$(pgrep -f 'bot_24_7.py' | head -n 1 || true)"
OLD_CWD=""
OLD_PY=""

if [ -n "$OLD_PID" ]; then
    OLD_CWD="$(readlink -f "/proc/$OLD_PID/cwd" 2>/dev/null || true)"
    OLD_PY="$(readlink -f "/proc/$OLD_PID/exe" 2>/dev/null || true)"
    echo "-> Ancien bot detecte (PID $OLD_PID, dossier: ${OLD_CWD:-inconnu})"
fi

if [ -n "$OLD_CWD" ] && [ -f "$OLD_CWD/.env" ]; then
    cp "$OLD_CWD/.env" "$TMP_ENV"
    echo "-> Fichier .env recupere depuis $OLD_CWD/.env"
else
    FOUND_ENV="$(grep -rl 'ALPACA_API_KEY' "$HOME" --include='.env' 2>/dev/null | head -n 1 || true)"
    if [ -n "$FOUND_ENV" ]; then
        cp "$FOUND_ENV" "$TMP_ENV"
        echo "-> Fichier .env recupere depuis $FOUND_ENV"
    fi
fi

# 2. Arrêt propre de toute ancienne instance (systemd ou processus manuel)
if sudo -n true 2>/dev/null; then
    for svc in $(systemctl list-units --type=service --state=running | awk '/bot|trading/ {print $1}'); do
        sudo systemctl stop "$svc" 2>/dev/null || true
    done
fi
pkill -f "bot_24_7.py" 2>/dev/null || true
sleep 2

# 3. Synchronisation du dépôt GitHub dans ~/ia-trading-bot
if [ -d "$TARGET_DIR/.git" ]; then
    echo "-> Mise a jour Git dans $TARGET_DIR..."
    cd "$TARGET_DIR"
    git fetch origin main
    git reset --hard origin/main
elif [ -d "$TARGET_DIR" ]; then
    echo "-> Conversion de $TARGET_DIR en depot Git synchronise..."
    cd "$TARGET_DIR"
    git init
    git remote remove origin 2>/dev/null || true
    git remote add origin "$REPO_URL"
    git fetch origin main
    git checkout -f -B main origin/main
else
    echo "-> Clonage du depot dans $TARGET_DIR..."
    git clone "$REPO_URL" "$TARGET_DIR"
    cd "$TARGET_DIR"
fi

# Restauration du fichier .env avec les clés Alpaca & Telegram
if [ -f "$TMP_ENV" ]; then
    cp "$TMP_ENV" "$TARGET_DIR/.env"
    chmod 600 "$TARGET_DIR/.env"
    rm -f "$TMP_ENV"
    echo "-> Cles .env restaurees dans $TARGET_DIR/.env"
elif [ ! -f "$TARGET_DIR/.env" ]; then
    echo "ATTENTION: Aucun fichier .env trouve ! Creez $TARGET_DIR/.env avec ALPACA_API_KEY, ALPACA_SECRET_KEY, TELEGRAM_TOKEN, TELEGRAM_CHAT_ID."
fi

# 4. Environnement Python léger et rapide
PY_BIN=""
if [ -x "$TARGET_DIR/venv/bin/python" ]; then
    PY_BIN="$TARGET_DIR/venv/bin/python"
elif [ -x "$TARGET_DIR/.venv/bin/python" ]; then
    PY_BIN="$TARGET_DIR/.venv/bin/python"
elif [ -n "$OLD_PY" ] && [ -x "$OLD_PY" ] && [[ "$OLD_PY" == *"env"* ]]; then
    PY_BIN="$OLD_PY"
else
    echo "-> Preparation de l'environnement virtuel Python..."
    python3 -m venv "$TARGET_DIR/venv" || {
        sudo -n apt-get update -qq && sudo -n apt-get install -y -qq python3-venv python3-pip
        python3 -m venv "$TARGET_DIR/venv"
    }
    PY_BIN="$TARGET_DIR/venv/bin/python"
fi

echo "-> Verification des dependances ($PY_BIN)..."
"$PY_BIN" -m pip install --quiet --upgrade pip
"$PY_BIN" -m pip install --quiet -r "$TARGET_DIR/requirements.txt"

# 5. Lancement 24/7 résistant aux déconnexions SSH et aux redémarrages de VM
if sudo -n true 2>/dev/null; then
    echo "-> Activation du service systemd 24/7 (redemarrage auto si reboot VM)..."
    sudo tee /etc/systemd/system/ia-trading-bot.service >/dev/null <<EOF
[Unit]
Description=IA Trading Bot 24/7 (Trend + Volatility Targeting)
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
    echo ""
    echo "✅ Service systemd 'ia-trading-bot' actif !"
    sudo systemctl status ia-trading-bot.service --no-pager -n 10 || true
else
    echo "-> Lancement en arriere-plan avec nohup..."
    : > "$TARGET_DIR/bot.log"
    PYTHONUNBUFFERED=1 nohup "$PY_BIN" "$TARGET_DIR/bot_24_7.py" >> "$TARGET_DIR/bot.log" 2>&1 &
    sleep 4
    echo "✅ Processus lance en arriere-plan (PID $!) !"
fi

echo ""
echo "--- Dernieres lignes de $TARGET_DIR/bot.log ---"
tail -n 25 "$TARGET_DIR/bot.log" || true
