# Architecture Technique - FitAssist

## Flux de données (RAG)

1. **Indexation** :
   - Lecture des PDFs dans `data/`.
   - Découpage en fragments (chunks).
   - Embedding des fragments via OpenAI.
   - Stockage dans ChromaDB (`db/`).

2. **Agent Coach** :
   - Utilise un LLM (GPT-4o/GPT-4-turbo).
   - Outils (Tools) :
     - `search_fitness_info` : Recherche dans la base ChromaDB.
     - `calculate_macros` : Outil de calcul personnalisé pour la nutrition.

3. **Interface** :
   - Gradio pour une interaction fluide en chat.
