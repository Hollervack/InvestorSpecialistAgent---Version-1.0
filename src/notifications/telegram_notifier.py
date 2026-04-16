import os
import requests
from dotenv import load_dotenv

load_dotenv()

from src.utils.logger import get_logger

logger = get_logger(__name__)


def send_telegram_message(message: str) -> bool:
    """
    Envía un mensaje al bot de Telegram configurado.
    Requiere TELEGRAM_BOT_TOKEN y TELEGRAM_CHAT_ID en variables de entorno.
    """
    token = os.environ.get("TELEGRAM_BOT_TOKEN")
    chat_id = os.environ.get("TELEGRAM_CHAT_ID")

    if not token or not chat_id:
        logger.error(
            "Faltan variables de entorno: TELEGRAM_BOT_TOKEN y/o TELEGRAM_CHAT_ID"
        )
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
        logger.info("Mensaje enviado por Telegram (chat_id=%s)", chat_id)
        return True
    except requests.exceptions.Timeout:
        logger.error("Timeout al intentar enviar mensaje por Telegram")
        return False
    except requests.exceptions.HTTPError as e:
        logger.error(
            "Error HTTP al enviar mensaje por Telegram: %s | respuesta: %s",
            e, response.text,
        )
        return False
    except requests.exceptions.RequestException as e:
        logger.error("Error de red al enviar mensaje por Telegram: %s", e)
        return False
