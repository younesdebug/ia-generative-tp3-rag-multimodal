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

Installer Ollama, puis télécharger un modèle compatible avec vision et sorties structurées. Le choix par défaut est `gemma3:4b`. Le service local doit être démarré. Le paramètre `--model` permet de choisir un autre modèle compatible.

```bash
ollama pull gemma3:4b
uv run python rag.py article.pdf --agent --question "Pourquoi diviser le produit scalaire par la racine de la dimension des clés ?"
```

Pour une recherche hybride, copier le chemin d’une figure affichée par l’interface ou utiliser la capture de tableau du cours. Exécuter la commande suivante avec ce fichier.

```bash
uv run python rag.py article.pdf --image tableau.jpg --agent --question "Retrouve la figure ou le tableau correspondant. Quelles informations du texte expliquent son rôle ?"
```

Le graphe LangGraph enchaîne trois nœuds. Le modèle planifie une requête structurée, le nœud de recherche invoque l’outil LangChain et la synthèse reçoit les preuves ainsi que la photo. Une première recherche dont le meilleur cosinus est inférieur à 0,30 déclenche une reformulation unique. La console expose les appels d’outils, les observations et les références de la réponse. Comparer le classement texte seul, image seule et hybride sur la même question. Contrôler que les pages citées soutiennent la réponse. Une forte similarité visuelle ne suffit pas à valider une valeur numérique dans un tableau.

## Analyse d’un essai sur la figure du Transformer

L’extraction du PDF distribué en cours fournit **180 fragments de texte et trois figures**, aux pages 3 et 4. Sur le PDF de la publication NeurIPS, la requête textuelle « scaled dot-product attention » place un passage de la page 3 en tête (cosinus 0,8669). Soumettre la figure de la page 3 comme image retrouve sa propre entrée avec un cosinus de 1,0000. Ajouter « Transformer model architecture » conserve la figure au premier rang (0,8006) et fait remonter des explications textuelles. La correspondance exacte de l’image est un contrôle de l’index. Elle ne mesure pas la généralisation à des photos inédites.

Dans l’essai de bout en bout, Gemma a demandé une recherche avec l’image. L’outil a renvoyé la figure page 3 en premier (0,7893), suivie de passages textuels. Le graphe a transmis ces preuves à la synthèse sans seconde recherche. Le modèle a identifié le schéma du Transformer, décrit l’attention multi-têtes et cité la page 3. [Trace de l’exécution](https://github.com/younesdebug/ia-generative-tp3-rag-multimodal/actions/runs/46449932632).
