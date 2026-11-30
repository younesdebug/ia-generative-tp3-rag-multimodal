# TP3 · Interroger « Attention Is All You Need » avec du texte et des images

Younes Radouani · EMSI Casablanca · 5IA G2

Le moteur indexe les fragments de texte et les figures intégrées du PDF avec OpenCLIP ViT-B/32. Les vecteurs unitaires partagent un index FAISS. Chaque résultat garde le numéro de page, le type, un identifiant et le texte ou le chemin de l’image. Le SHA-256 du PDF et la version de l’encodeur déterminent le répertoire réutilisé au lancement suivant.

## Démarrer

Enregistrer le PDF du cours sous `article.pdf`. La version du cours comprend 11 pages. Une autre version de l’article peut avoir une pagination différente. [Article des auteurs](https://arxiv.org/abs/1706.03762)

```bash
uv sync --python 3.11
uv run python rag.py article.pdf
uv run python rag.py article.pdf --question "scaled dot product attention" -k 4
uv run streamlit run app.py
```

L’interface affiche les meilleurs extraits et les miniatures des figures. Sélectionner une image, saisir un texte ou fournir les deux. CLIP est plus adapté aux requêtes anglaises sur cet article. Le premier lancement télécharge les poids OpenCLIP.

## Agent et essais

Installer Ollama, puis télécharger un modèle compatible avec vision et sorties structurées. Le choix par défaut est `qwen3-vl:8b`. Le service local doit être démarré. Le paramètre `--model` permet de choisir un autre modèle compatible.

```bash
ollama pull qwen3-vl:8b
uv run python rag.py article.pdf --agent --question "Pourquoi diviser le produit scalaire par la racine de la dimension des clés ?"
```

Pour une recherche hybride, copier le chemin d’une figure affichée par l’interface ou utiliser la capture de tableau du cours. Exécuter la commande suivante avec ce fichier.

```bash
uv run python rag.py article.pdf --image tableau.jpg --agent --question "Retrouve la figure ou le tableau correspondant. Quelles informations du texte expliquent son rôle ?"
```

Le graphe LangGraph enchaîne trois nœuds. Le modèle planifie une requête structurée, le nœud de recherche invoque l’outil LangChain et la synthèse reçoit les preuves ainsi que la photo. Une première recherche dont le meilleur cosinus est inférieur à 0,30 déclenche une reformulation unique. La console expose les appels d’outils, les observations et les références de la réponse. Comparer le classement texte seul, image seule et hybride sur la même question. Contrôler que les pages citées soutiennent la réponse. Une forte similarité visuelle ne suffit pas à valider une valeur numérique dans un tableau.
