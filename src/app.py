import gradio as gr
from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from agent import fitassist_graph, vectorstore, FAISS_INDEX_PATH

def chat_fitassist(message: str, history: list) -> str:
    try:
        # On passe l'historique de la conversation au graphe LangGraph
        result = fitassist_graph.invoke({
            "question": message,
            "chat_history": history
        })
        return result["answer"]
    except Exception as e:
        return f"Erreur : {str(e)}"

def ajouter_document(fichier) -> str:
    if fichier is None:
        return "Aucun fichier reçu."
    try:
        loader = PyPDFLoader(fichier.name)
        docs = loader.load()
        
        # Synchronisé avec indexer.py
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=400, 
            chunk_overlap=150,
            separators=["\n\n", "\n", ". ", " ", ""]
        )
        chunks = splitter.split_documents(docs)
        for chunk in chunks:
            chunk.metadata["source"] = Path(fichier.name).name
            
        chunks = [c for c in chunks if len(c.page_content.strip()) > 10]
        
        if not chunks:
            return "Le PDF ne contient pas de texte lisible."
            
        if vectorstore:
            vectorstore.add_documents(chunks)
            vectorstore.save_local(str(FAISS_INDEX_PATH))
            return f"Document ajouté : {len(chunks)} chunks indexés et index FAISS mis à jour."
        else:
            return "Erreur : Index FAISS non chargé."
            
    except Exception as e:
        return f"Erreur : {str(e)}"

with gr.Blocks(
    title="FitAssist — Coach Sportif IA"
) as demo:

    gr.Markdown("""
    # FitAssist — Coach Sportif IA 
    Posez vos questions sur l'entraînement, la nutrition et la récupération.
    *(Le système conserve la mémoire de la conversation, cite ses sources et utilise une recherche hybride).*
    """)

    with gr.Row():
        with gr.Column(scale=3):
            gr.ChatInterface(
                fn=chat_fitassist,
                examples=[
                    "Crée-moi un programme full body 3 jours pour débutant",
                    "Combien de protéines par jour pour 75 kg en prise de masse ?",
                    "Comment éviter les courbatures après une séance jambes ?",
                    "Quelle est la différence entre HIIT et cardio modéré ?",
                    "Explique-moi la technique correcte du squat",
                ],
            )

        with gr.Column(scale=1):
            gr.Markdown("### Ajouter un document fitness")
            upload = gr.File(
                label="Upload PDF",
                file_types=[".pdf"]
            )
            statut = gr.Textbox(label="Statut", interactive=False)
            upload.change(fn=ajouter_document, inputs=upload, outputs=statut)

if __name__ == "__main__":
    demo.launch(show_error=True, theme=gr.themes.Soft(primary_hue="green"))