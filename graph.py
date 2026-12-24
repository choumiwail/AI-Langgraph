"""Point d’entrée de LangGraph Studio et de l’exemple en console."""

from pathlib import Path

from dotenv import load_dotenv

from ai_langgraph import main
from ai_langgraph.agent import build_graph

ENV_FILE = Path(__file__).with_name(".env")

if __name__ == "__main__":
    main(ENV_FILE)
else:
    load_dotenv(ENV_FILE, override=False)
    graph = build_graph()
