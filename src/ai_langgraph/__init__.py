"""Exemple en console partagé avec graph.py."""

from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAIError

from .agent import ConfigurationError, build_graph


def main(env_file: Path | None = None) -> None:
    """Interroge l’agent sans exposer les détails des erreurs du fournisseur."""
    load_dotenv(env_file or Path.cwd() / ".env", override=False)
    try:
        agent = build_graph()
        response = agent.invoke(
            {"messages": [("user", "Je veux connaitre le salaire de Said")]}
        )
    except ConfigurationError as exc:
        raise SystemExit(str(exc)) from None
    except OpenAIError as exc:
        raise SystemExit(
            f"Échec OpenAI ({type(exc).__name__}). Vérifiez la connexion, la clé et les modèles."
        ) from None
    print(response["messages"][-1].text)
