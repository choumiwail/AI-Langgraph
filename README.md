# AI-Langgraph

Ce projet pédagogique montre comment un agent LangChain exécuté avec LangGraph peut consulter un profil professionnel, récupérer un salaire fictif et préparer un courriel en français. Il combine la recherche sémantique dans Chroma avec des appels d’outils choisis par le modèle.

**Aucun courriel n’est envoyé.** L’outil `send_mail` renvoie un brouillon. Les données salariales sont simulées.

## Démarrage rapide

Utilisez Python 3.14, [uv](https://docs.astral.sh/uv/) et une clé API OpenAI. Exécutez les commandes depuis la racine du dépôt.

### 1. Installer les dépendances

```powershell
uv sync --locked
```

Cette commande prépare l’environnement `.venv` avec les versions de `uv.lock`. Les dépendances de développement incluent la CLI LangGraph et `colorama` pour la console Windows.

### 2. Configurer OpenAI

Créez ou complétez le fichier `.env` à la racine du projet. Remplacez la valeur d’exemple par votre clé.

```dotenv
OPENAI_API_KEY=votre_cle_openai
OPENAI_CHAT_MODEL=gpt-6-astra
OPENAI_EMBEDDING_MODEL=text-embedding-ada-002
```

Le fichier `.env` est ignoré par Git. Le script et le notebook conservent les valeurs déjà définies dans le terminal. Ne versionnez aucune clé.

Le code utilise `gpt-6-astra` pour la conversation et `text-embedding-ada-002` pour la recherche. Vérifiez que votre compte a accès aux deux modèles ou modifiez les deux variables de modèle facultatives et redémarrez le processus. Le modèle de conversation doit prendre en charge les appels d’outils et `reasoning_effort="low"`.

> Au premier appel de `kb_search` dans chaque processus, les textes du profil sont transmis à OpenAI pour calculer leurs représentations vectorielles. Les recherches suivantes réutilisent cet index et transmettent la requête au modèle d’embeddings. Le modèle conversationnel reçoit les messages et les résultats des outils, y compris les adresses éventuelles. Utilisez des données de démonstration.

### 3. Exécuter l’exemple en console

```powershell
uv run python graph.py
```

Le script demande le salaire de Said et affiche la dernière réponse de l’agent. Pour essayer une autre question, modifiez le message de `main` dans [le module console](src/ai_langgraph/__init__.py). La commande `uv run ai-langgraph` lance le même exemple.

### 4. Tester une conversation dans LangSmith Studio

```powershell
uv run langgraph dev
```

Ouvrez le lien Studio affiché dans le terminal, sélectionnez **rag_agent** et créez une nouvelle conversation. Essayez cette demande sans préciser de nom pour tester la recherche du profil par défaut.

> Retrouve le nom, le prénom, les diplômes et le salaire du profil. Prépare un récapitulatif et simule son envoi à demo@example.com.

Dans le détail de l’exécution, vérifiez que l’agent a consulté le profil de Karim Yamal, distingué les diplômes des certifications et indiqué que le salaire et l’envoi sont simulés. Pour arrêter le serveur, utilisez `Ctrl+C`.

## Fonctionnement de l’agent

À la première recherche, `Chroma.from_texts` indexe les passages de la liste `PROFILE` dans la collection en mémoire `Agentic_AI`. Lors d’une question, l’agent peut récupérer les passages pertinents et s’en servir pour rédiger sa réponse. Cette technique s’appelle la génération augmentée par récupération (RAG).

| Outil | Entrée | Résultat |
| --- | --- | --- |
| `kb_search` | Question en langage naturel | Jusqu’à cinq passages du profil sur l’identité, la formation ou le parcours |
| `get_employee_info` | Nom de la personne | Valeurs fixes pour tout nom fourni, avec un salaire de 12 000 et une ancienneté de 5 |
| `send_mail` | Adresse, objet et contenu | Brouillon accompagné d’une mention de simulation |

Le modèle choisit les outils à chaque étape. Le prompt lui demande de rechercher d’abord l’identité si le nom manque, puis de consulter séparément les diplômes lorsqu’ils sont demandés. L’ordre réel peut varier.

La base contient **un seul profil**. L’outil salarial accepte n’importe quel nom sans vérifier son existence. Il ne précise ni devise ni périodicité.

## Traçage LangSmith

Les traces peuvent contenir les conversations et les données du profil. Pour enregistrer les traces dans LangSmith, complétez le fichier `.env` avec les paramètres de votre espace de travail.

```dotenv
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=votre_cle_langsmith
LANGSMITH_PROJECT=AI-Langgraph
```

Si votre espace est hébergé sur `eu.smith.langchain.com`, ajoutez `LANGSMITH_ENDPOINT=https://eu.api.smith.langchain.com`. Si la clé couvre plusieurs espaces, renseignez aussi `LANGSMITH_WORKSPACE_ID`. Redémarrez le serveur après modification. Consultez le [guide de configuration LangSmith](https://docs.langchain.com/langsmith/create-account-api-key) pour les autres régions.

## Dépannage

| Symptôme | Vérification |
| --- | --- |
| `Missing credentials` | Vérifiez que `OPENAI_API_KEY` est renseignée dans le fichier `.env` à côté de `graph.py`. |
| `403 Forbidden` sur `/runs/multipart` | Vérifiez la région, les droits de traçage et l’espace associé à la clé LangSmith. Ce message concerne l’enregistrement des traces. |
| `Unable to configure formatter 'simple'` sous Windows | Si le journal mentionne `colorama`, relancez `uv sync --locked` puis `uv run langgraph dev`. |
| L’agent demande un nom | Testez dans une nouvelle conversation et inspectez les passages renvoyés par `kb_search` pour la question « Quel est mon nom complet ? ». |

## Repères dans le dépôt

| Fichier | Rôle |
| --- | --- |
| [graph.py](graph.py) | Point d’entrée Studio et console |
| [agent.py](src/ai_langgraph/agent.py) | Profil, index Chroma, outils, consignes et construction du graphe |
| [langgraph.json](langgraph.json) | Expose la variable `graph` de `graph.py` sous le nom `rag_agent` et charge `.env` |
| [langgraph.ipynb](langgraph.ipynb) | Exercices interactifs de construction de graphes avec `StateGraph` |
| [pyproject.toml](pyproject.toml) et [uv.lock](uv.lock) | Dépendances du projet et versions résolues |

## Vérification hors ligne après installation

```powershell
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked python -m unittest discover -v
```

Les tests utilisent des vecteurs locaux et des réponses simulées. Pour vérifier la pertinence des résultats avec les modèles OpenAI, exécutez le scénario décrit dans la section sur LangSmith Studio.
