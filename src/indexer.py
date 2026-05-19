import os
from pathlib import Path
from dotenv import load_dotenv
import pickle

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.retrievers import BM25Retriever

load_dotenv()

DATA_DIR = Path("../data")
FAISS_INDEX_PATH = Path("../faiss_fitassist")
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

CHUNK_SIZE = 400 #La taille de 400 correspond au nombre de caractères (environ 70 à 100 mots).
CHUNK_OVERLAP = 150 #Le chevauchement de 150 caractères (environ 1 à 2 phrases) est crucial pour ne pas perdre le contexte aux limites des coupures.

# Chargement des PDF

def load_pdf_documents(data_dir: Path):
    pdf_paths = sorted(data_dir.rglob("*.pdf"))

    if not pdf_paths:
        print(f"Aucun PDF trouvé dans {data_dir}. Ajoutez des documents.")
        return []

    documents = []
    for pdf_path in pdf_paths:
        loader = PyPDFLoader(str(pdf_path))
        pages = loader.load()
        for page in pages:
            page.metadata["source"] = pdf_path.name
        documents.extend(pages)

    return documents

# Nettoyage et Découpage

def split_documents(documents):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_documents(documents)

# Main Indexing

def main():
    print("Chargement des PDF...")
    documents = load_pdf_documents(DATA_DIR)
    if not documents:
        return

    print(f"{len(documents)} pages chargées.")

    print("Découpage en chunks...")
    chunks = split_documents(documents)
    # Filtrer les chunks trop petits
    chunks = [c for c in chunks if len(c.page_content.strip()) > 10]
    print(f"{len(chunks)} chunks valides créés.")

    print("Création des embeddings et de l’index FAISS...")
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    vectorstore = FAISS.from_documents(chunks, embeddings)
    
    # Sauvegarde FAISS
    vectorstore.save_local(str(FAISS_INDEX_PATH))
    print(f"Index FAISS sauvegardé dans {FAISS_INDEX_PATH}")

    # Indexation BM25 (Recherche Hybride)
    print("Création de l'index BM25...")
    bm25_retriever = BM25Retriever.from_documents(chunks)
    bm25_retriever.k = 3
    
    with open(FAISS_INDEX_PATH / "bm25_retriever.pkl", "wb") as f:
        pickle.dump(bm25_retriever, f)
    
    print("Indexation terminée avec succès !")

if __name__ == "__main__":
    main()