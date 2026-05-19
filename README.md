# FitAssist

FitAssist est un assistant intelligent de coaching sportif et nutritionnel utilisant le RAG (Retrieval-Augmented Generation) pour fournir des conseils basés sur des documents de référence.

## Structure du projet

- `data/` : Contient les PDFs (programmes, guides nutritionnels, fiches exercices).
- `db/` : Base de données vectorielle ChromaDB (indexation des documents).
- `src/` : Code source de l'application.
  - `indexer.py` : Script pour indexer les documents PDF dans ChromaDB.
  - `agent.py` : Définition de l'agent coach et de ses outils.
  - `app.py` : Interface utilisateur Gradio.
- `docs/` : Documentation technique.

## Installation

1. Cloner le dépôt.
2. Installer les dépendances :
   ```bash
   pip install -r requirements.txt
   ```
3. Ajouter vos PDFs dans le dossier `data/`.
4. Lancer l'indexation :
   ```bash
   python src/indexer.py
   ```
5. Lancer l'application :
   ```bash
   python src/app.py
   ```
