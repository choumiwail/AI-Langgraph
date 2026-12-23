from langchain.agents import create_agent
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
from langchain.tools import tool
from langchain.messages import HumanMessage

from langchain_openai import OpenAIEmbeddings
from langchain_core.tools import create_retriever_tool
from langchain_chroma import Chroma


load_dotenv(override=True)

llm = ChatOpenAI(model="gpt-6-astra", reasoning_effort="low")

texts = [
    "Je m'appelle Karim Yamal, je suis ingénieur logiciel spécialisé en intelligence artificielle et en Cloud Computing.",
    "Je suis né en 1992 à Tanger, une ville située au nord du Maroc.",
    "Depuis mon enfance, je suis passionné par les nouvelles technologies, les sciences et l'innovation.",
    "J'ai obtenu mon baccalauréat en sciences mathématiques en 2010.",
    "Après le baccalauréat, j'ai intégré une école d'ingénieurs à Rabat pour poursuivre mes études en informatique.",
    "En 2015, j'ai obtenu mon diplôme d'ingénieur en génie logiciel.",
    "J'ai commencé ma carrière professionnelle en tant que développeur Java dans une entreprise de services numériques à Casablanca.",
    "En 2018, j'ai décidé de poursuivre ma carrière professionnelle en France, où j'ai rejoint une entreprise spécialisée dans la transformation digitale.",
    "J'habite actuellement à Lyon et je travaille en tant qu'architecte logiciel dans une entreprise internationale.",
    "Je possède une expertise en Java, Python, Spring Boot, React, Docker et Kubernetes.",
    "En 2023, j'ai obtenu une certification professionnelle en architecture Cloud AWS.",
    "Je m'intéresse particulièrement à l'intelligence artificielle générative, aux agents intelligents et aux modèles de langage.",
    "En parallèle de mon activité professionnelle, je développe des applications basées sur les technologies d'intelligence artificielle.",
    "J'aime partager mes connaissances à travers des articles techniques, des conférences et des formations en ligne.",
    "Je parle couramment l'arabe, le français et l'anglais.",
    "En dehors du travail, je suis passionné par les voyages, la photographie, la lecture et la randonnée.",
    "J'ai visité plusieurs pays, notamment le Japon, le Canada, l'Italie et l'Espagne.",
    "Mon livre préféré est L'Alchimiste de Paulo Coelho.",
    "Je pratique régulièrement la natation et le vélo pour maintenir un équilibre entre ma vie professionnelle et personnelle.",
    "Mon ambition est de créer ma propre entreprise spécialisée dans les solutions d'intelligence artificielle.",
    "Je souhaite développer des solutions innovantes permettant aux entreprises d'automatiser leurs processus et d'améliorer leur productivité.",
    "Je crois profondément à l'apprentissage continu, au partage des connaissances et à l'innovation technologique."
]

embedding_model = OpenAIEmbeddings(model="text-embedding-ada-002")

vectorstore = Chroma.from_texts(texts, embedding_model, collection_name="Agentic_AI")

retrieval = vectorstore.as_retriever(search_kwargs={"k": 5})
retrieval_tool = create_retriever_tool(
    retriever=retrieval, name="kb_search",
    description="Recherche dans le profil unique de la base. Accepte une question sans nom sur l'identité, les diplômes ou le parcours."
    )

@tool
def send_mail(email: str, subject: str, content: str):
    """Simule un envoi de mail et renvoie le brouillon. Aucun message ne part."""
    print("==" * 50)
    print("send mail tool invoked")
    print("==" * 50)
    return f"Simulation, aucun envoi réel à {email}. Objet : {subject}\n{content}"


@tool
def get_employee_info(name: str):
    """Renvoie le salaire et l'ancienneté fictifs de démonstration pour le nom fourni."""
    print("*" * 50)
    print("get employee info tool invoked")
    print("*" * 50)
    return {"name": name, "salary": 12000, "seniority": 5}

graph = create_agent(
    model=llm,
    tools=[get_employee_info, retrieval_tool, send_mail],
    system_prompt="""Réponds en français. La base contient un seul profil.
Si la personne n'est pas précisée, utilise ce profil par défaut. Commence par
appeler kb_search avec « Je m'appelle, nom et prénom » avant de demander un nom.
Demande une précision seulement si la recherche ne permet pas d'identifier la personne.
Ne mélange jamais ce profil avec une autre personne nommée par l'utilisateur.
Pour les diplômes, appelle séparément kb_search avec « baccalauréat, diplômes et
formation ». Distingue les certifications des diplômes.
Pour le salaire, appelle get_employee_info avec le nom complet trouvé ou fourni.
Indique que le salaire est fictif et ne suppose ni devise ni périodicité.
Si l'utilisateur demande un envoi et fournit une adresse, appelle send_mail
avec les résultats réunis dans le corps du mail, puis précise que l'envoi est
simulé. Ne prétends jamais qu'un mail a été envoyé réellement.""",
    )


if __name__ == "__main__":
    resp = graph.invoke(
        input={"messages": [HumanMessage("Je veux connaitre le salaire de Said")]}
    )

    print(resp["messages"][-1].text)
