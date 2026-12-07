"""Filtre Macro Anti-Panique 100% Gratuit (Indice VIX Wall Street + Crypto Fear & Greed Index).

Zéro frais API, zéro carte bancaire, zéro quota :
- Indice VIX (^VIX, CBOE via yfinance) : mesure la panique institutionnelle sur Wall Street.
    * VIX < 28          -> NORMAL   (×1.0) : la stratégie quantitative décide normalement
    * 28 <= VIX < 35    -> ELEVATED (×0.5) : forte tension, exposition réduite de moitié
    * VIX >= 35         -> CRITICAL (×0.0) : krach systémique, achats bloqués (refuge Cash / SHY)
- Crypto Fear & Greed Index (API publique gratuite alternative.me) :
    * Si F&G <= 12 (panique extrême) avec VIX >= 24 -> passe en ELEVATED (×0.5) sur la crypto.
"""
import json
import urllib.request
import yfinance as yf


def _fetch_vix() -> float | None:
    try:
        df = yf.download("^VIX", period="7d", interval="1d", progress=False, auto_adjust=False)
        if hasattr(df.columns, "levels"):
            df.columns = df.columns.get_level_values(0)
        closes = df["Close"].dropna()
        if len(closes) > 0:
            return round(float(closes.iloc[-1]), 2)
    except Exception as e:
        print(f"Avertissement lecture VIX : {e}", flush=True)
    return None


def _fetch_crypto_fng() -> tuple[int | None, str]:
    try:
        req = urllib.request.Request(
            "https://api.alternative.me/fng/?limit=1",
            headers={"User-Agent": "IA-Trading-Bot/2.0", "Connection": "close"},
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        item = data.get("data", [{}])[0]
        val = int(item.get("value"))
        label = str(item.get("value_classification", ""))
        return val, label
    except Exception as e:
        print(f"Avertissement lecture Fear & Greed : {e}", flush=True)
    return None, ""


def evaluate_macro_risk(assets: list[str] | None = None) -> dict:
    """Évalue gratuitement le niveau de stress macro (VIX + Crypto Fear & Greed).
    Fail-safe : en cas de panne réseau des sources publiques, retourne multiplicateur 1.0.
    """
    vix = _fetch_vix()
    fng_val, fng_label = _fetch_crypto_fng()
    is_crypto_check = bool(assets) and any(a in ("BTC", "ETH", "SOL") for a in assets)

    level = "NORMAL"
    mult = 1.0

    if vix is not None:
        if vix >= 35.0:
            level = "CRITICAL"
            mult = 0.0
        elif vix >= 28.0:
            level = "ELEVATED"
            mult = 0.5
        elif is_crypto_check and fng_val is not None and fng_val <= 12 and vix >= 24.0:
            level = "ELEVATED"
            mult = 0.5

    parts = []
    if vix is not None:
        parts.append(f"VIX {vix:.1f}")
    if fng_val is not None:
        parts.append(f"Crypto F&G {fng_val}/100 ({fng_label})")
    summary = " | ".join(parts) if parts else "Sources indisponibles (repli quant ×1.0)"

    return {
        "enabled": True,
        "risk_level": level,
        "exposure_multiplier": mult,
        "vix": vix,
        "fng": fng_val,
        "summary": summary,
    }
