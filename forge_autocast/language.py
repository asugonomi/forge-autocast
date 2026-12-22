"""Only display strings are localized. PNG and API keys stay stable."""
import sys


def language():
    shared = sys.modules.get("modules.shared")
    opts = getattr(shared, "opts", None)
    return "en" if getattr(opts, "forge_autocast_language", None) == "English" else "ja"


def tr(ja, en):
    return en if language() == "en" else ja
