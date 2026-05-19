import os
import pickle
from pathlib import Path
from typing import TypedDict, List
from dotenv import load_dotenv

load_dotenv()

from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.tools import DuckDuckGoSearchRun
from langchain.retrievers import EnsembleRetriever
from langgraph.graph import StateGraph, START, END

# BLOC 1 — CHARGEMENT DE LA BASE VECTORIELLE (FAISS)

FAISS_INDEX_PATH = Path("../faiss_fitassist")

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

if FAISS_INDEX_PATH.exists():
    vectorstore = FAISS.load_local(
        str(FAISS_INDEX_PATH), 
        embeddings, 
        allow_dangerous_deserialization=True
    )
    print("Index FAISS chargé.")
else:
    print("ATTENTION : Index FAISS non trouvé. Lancez indexer.py d'abord.")
    vectorstore = None

vector_retriever = vectorstore.as_retriever(search_kwargs={"k": 3}) if vectorstore else None

# Chargement du BM25 pour la recherche hybride
bm25_path = FAISS_INDEX_PATH / "bm25_retriever.pkl"
if bm25_path.exists():
    with open(bm25_path, "rb") as f:
        bm25_retriever = pickle.load(f)
    if vector_retriever:
        hybrid_retriever = EnsembleRetriever(
            retrievers=[bm25_retriever, vector_retriever],
            weights=[0.4, 0.6]
        )
        print("Recherche hybride activée (FAISS + BM25).")
    else:
        hybrid_retriever = bm25_retriever
else:
    hybrid_retriever = vector_retriever
    print("Recherche vectorielle uniquement.")

# BLOC 2 — LLM + PROMPT (STYLE CLASSE)


llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0
)

template = """
Tu es FitAssist, un assistant pédagogique spécialisé en sport et nutrition.
Tu dois répondre uniquement à partir du contexte fourni.

Consignes importantes :
- Réponds en français.
- Si l’information n’est pas présente dans le contexte, dis clairement :
  "Je ne trouve pas cette information dans les documents fournis."
- Donne une réponse claire, structurée et concise.
- Termine par une ligne "Sources :" avec les fichiers utilisés.
- Termine par un court conseil de motivation.

Historique de la conversation :
{chat_history}

Contexte :
{context}

Question :
{question}
"""

prompt = PromptTemplate.from_template(template)

def format_context(docs):
    parts = []
    for i, doc in enumerate(docs, start=1):
        source = doc.metadata.get("source", "source_inconnue")
        page = doc.metadata.get("page", "?")
        if isinstance(page, int):
            page += 1
        parts.append(
            f"[Extrait {i} | source={source} | page={page}]\n{doc.page_content}"
        )
    return "\n\n".join(parts)

def format_sources(docs):
    unique_sources = []
    for doc in docs:
        source = doc.metadata.get("source", "source_inconnue")
        page = doc.metadata.get("page", "?")
        if isinstance(page, int):
            page += 1
        item = f"{source} (page {page})"
        if item not in unique_sources:
            unique_sources.append(item)
    return ", ".join(unique_sources)

def format_chat_history(history) -> str:
    if not history:
        return "Aucun historique."
    formatted = []
    for item in history:
        if isinstance(item, dict):
            role = "Utilisateur" if item.get("role") == "user" else "FitAssist"
            content = item.get("content", "")
            formatted.append(f"{role}: {content}")
        elif isinstance(item, (list, tuple)) and len(item) >= 2:
            user_msg, bot_msg = item[0], item[1]
            if user_msg: formatted.append(f"Utilisateur: {user_msg}")
            if bot_msg: formatted.append(f"FitAssist: {bot_msg}")
    return "\n\n".join(formatted)

# BLOC 3 — AGENT FITASSIST

web_search = DuckDuckGoSearchRun()

class FitAssistAgent:
    def invoke(self, inputs: dict) -> dict:
        question = inputs.get("input", "")
        history = inputs.get("history", [])

        # 1. Récupération
        docs = hybrid_retriever.invoke(question) if hybrid_retriever else []
        contexte_local = format_context(docs)
        sources = format_sources(docs)

        # 2. Fallback web si nécessaire
        if len(docs) == 0 or len(contexte_local) < 200:
            print("Contexte local insuffisant — recherche web...")
            resultat_web = web_search.run(question + " fitness sport nutrition")
            contexte_final = (
                contexte_local + "\n\n[Source: Recherche Web DuckDuckGo]\n" + resultat_web
            )
            sources = sources + ", Web Search" if sources else "Web Search"
        else:
            contexte_final = contexte_local

        # 3. Génération
        prompt_text = prompt.format(
            chat_history=format_chat_history(history),
            context=contexte_final,
            question=question
        )
        
        response = llm.invoke(prompt_text).content

        if "Sources :" not in response:
            response = response.strip() + f"\n\nSources : {sources}"

        return {"output": response}

agent = FitAssistAgent()

# BLOC 4 — LANGGRAPH (Option 2 : Avec Web Fallback)

class FitAssistState(TypedDict):
    question: str
    chat_history: List[List[str]]
    context:  str
    sources:  str
    answer:   str

def retrieve_node(state: FitAssistState):
    docs = hybrid_retriever.invoke(state["question"]) if hybrid_retriever else []
    contexte_local = format_context(docs)
    sources = format_sources(docs)
    return {"context": contexte_local, "sources": sources}

def web_search_node(state: FitAssistState):
    print("Information introuvable dans les PDF — Recherche web en cours...")
    resultat_web = web_search.run(state["question"] + " fitness sport nutrition")
    
    ancien_contexte = state.get("context", "")
    nouveau_contexte = ancien_contexte + "\n\n[Source: Recherche Web DuckDuckGo]\n" + resultat_web
    
    anciennes_sources = state.get("sources", "")
    nouvelles_sources = anciennes_sources + ", Web Search" if anciennes_sources else "Web Search"
    
    return {"context": nouveau_contexte, "sources": nouvelles_sources}

def generate_node(state: FitAssistState):
    history_str = format_chat_history(state.get("chat_history", []))
    prompt_text = prompt.format(
        chat_history=history_str,
        context=state["context"],
        question=state["question"]
    )
    answer = llm.invoke(prompt_text).content
    
    sources = state.get("sources", "")
    if "Sources :" not in answer:
        answer = answer.strip() + f"\n\nSources : {sources}"
        
    return {"answer": answer}

def check_answer(state: FitAssistState):
    # Si le modèle répond qu'il ne trouve pas ET qu'on n'a pas encore cherché sur le web
    if "Je ne trouve pas" in state["answer"] and "Web Search" not in state.get("sources", ""):
        return "web_search"
    return "end"

graph = StateGraph(FitAssistState)
graph.add_node("retrieve", retrieve_node)
graph.add_node("web_search", web_search_node)
graph.add_node("generate", generate_node)

graph.add_edge(START, "retrieve")
graph.add_edge("retrieve", "generate")

# Si la génération échoue (pas d'info), on va vers web_search
graph.add_conditional_edges(
    "generate",
    check_answer,
    {
        "web_search": "web_search",
        "end": END
    }
)
graph.add_edge("web_search", "generate")

fitassist_graph = graph.compile()