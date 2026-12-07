"""Filtre IA Macro & Actualités Crypto via Gemini API (google-genai >= 3.5.0).

Utilise l'API Interactions avec Google Search en temps réel (`tools=[{"type": "google_search"}]`)
et une sortie JSON structurée stricte (`response_format`) sur le modèle `gemini-4-hydrogen`.

Rôle dans le bot :
- Si `GEMINI_API_KEY` n'est pas définie dans `.env`, le filtre reste inactif (multiplicateur 1.0)
  et n'interrompt jamais le bot.
- Si `GEMINI_API_KEY` est définie, Gemini analyse les actualités crypto & macro des dernières 24h
  (piratage d'exchange majeur, depeg de stablecoin, choc réglementaire SEC/Fed, cygne noir) :
    * NORMAL   -> multiplicateur 1.0 (la stratégie quantitative 4h décide normalement)
    * ELEVATED -> multiplicateur 0.5 (réduit l'exposition de moitié par prudence)
    * CRITICAL -> multiplicateur 0.0 (bloque tout achat et coupe l'exposition en Cash)
"""
import os
import json
import datetime

RISK_MULTIPLIERS = {
    "NORMAL": 1.0,
    "ELEVATED": 0.5,
    "CRITICAL": 0.0,
}

MACRO_RISK_SCHEMA = {
    "type": "object",
    "properties": {
        "risk_level": {
            "type": "string",
            "enum": ["NORMAL", "ELEVATED", "CRITICAL"],
            "description": (
                "NORMAL = pas de crise systémique ; "
                "ELEVATED = forte tension macro/crypto imminente (choc Fed, attaque majeure, faillite) ; "
                "CRITICAL = cygne noir avéré (hack exchange majeur, depeg USDT/USDC, krach systémique)."
            ),
        },
        "summary": {
            "type": "string",
            "description": "Résumé factuel en français (1 phrase courte max 160 caractères).",
        },
    },
    "required": ["risk_level", "summary"],
}


def evaluate_macro_risk(assets: list[str] | None = None) -> dict:
    """Interroge Gemini + Google Search sur les dernières 24h d'actus crypto/macro.
    Ne lève jamais d'exception bloquante (fail-safe vers multiplicateur 1.0).
    """
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        return {
            "enabled": False,
            "risk_level": "INACTIF",
            "exposure_multiplier": 1.0,
            "summary": "Clé GEMINI_API_KEY non configurée dans .env",
        }

    try:
        from google import genai
    except ImportError:
        return {
            "enabled": False,
            "risk_level": "INACTIF",
            "exposure_multiplier": 1.0,
            "summary": "SDK google-genai non installé",
        }

    assets_str = ", ".join(assets or ["BTC", "ETH", "SOL"])
    today_utc = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    prompt = (
        f"Nous sommes le {today_utc}. Tu es un gestionnaire de risque crypto institutionnel.\n"
        f"Recherche sur Google les actualités des dernières 24 heures concernant {assets_str}, "
        "les exchanges crypto majeurs, les stablecoins (USDT/USDC), la Fed et les chocs macroéconomiques.\n"
        "Évalue uniquement le risque d'événement extrême (cygnenoir / crise systémique) :\n"
        "- NORMAL : volatilité habituelle ou nouvelles normales (90% du temps).\n"
        "- ELEVATED : événement négatif sérieux en cours (choc de taux inattendu, faillite/gel de retraits, "
        "procédure réglementaire majeure).\n"
        "- CRITICAL : crise systémique avérée (piratage majeur d'un top exchange, depeg sévère d'un stablecoin, "
        "faillite majeure de type FTX).\n"
        "Réponds strictement en JSON selon le schéma demandé, avec un résumé en français très court."
    )

    try:
        client = genai.Client(api_key=api_key)
        interaction = client.interactions.create(
            model="gemini-4-hydrogen",
            input=prompt,
            tools=[{"type": "google_search"}],
            response_format={
                "type": "text",
                "mime_type": "application/json",
                "schema": MACRO_RISK_SCHEMA,
            },
            store=False,
        )
        raw_text = (interaction.output_text or "").strip()
        parsed = json.loads(raw_text)
        level = str(parsed.get("risk_level", "NORMAL")).upper()
        if level not in RISK_MULTIPLIERS:
            level = "NORMAL"
        summary = str(parsed.get("summary", "RAS")).strip()[:180]
        return {
            "enabled": True,
            "risk_level": level,
            "exposure_multiplier": RISK_MULTIPLIERS[level],
            "summary": summary,
        }
    except Exception as e:
        print(f"Avertissement Filtre IA Gemini (fail-safe 1.0) : {e}", flush=True)
        return {
            "enabled": True,
            "risk_level": "ERREUR",
            "exposure_multiplier": 1.0,
            "summary": f"Erreur API (repli 100% quant) : {str(e)[:80]}",
        }
