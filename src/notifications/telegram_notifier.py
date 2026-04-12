import os
import requests


def send_telegram_message(message: str) -> bool:
    """
    Envía un mensaje al bot de Telegram configurado.
    Requiere TELEGRAM_BOT_TOKEN y TELEGRAM_CHAT_ID en variables de entorno.
    """
    token = os.environ.get("TELEGRAM_BOT_TOKEN")
    chat_id = os.environ.get("TELEGRAM_CHAT_ID")

    if not token or not chat_id:
        print("❌ Faltan variables de entorno: TELEGRAM_BOT_TOKEN y/o TELEGRAM_CHAT_ID")
        return False

    url = f"https://api.telegram.org/bot{token}/sendMessage"
    payload = {
        "chat_id": chat_id,
        "text": message,
        "parse_mode": "HTML",
    }

    try:
        response = requests.post(url, json=payload, timeout=10)
        response.raise_for_status()
        print("✅ Mensaje enviado por Telegram")
        return True
    except requests.exceptions.RequestException as e:
        print(f"❌ Error al enviar mensaje por Telegram: {e}")
        return False
