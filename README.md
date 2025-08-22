# 📚 Système de Recommandation de Livres

Ce projet propose un système de recommandation de livres basé sur l'apprentissage profond, combinant filtrage collaboratif et analyse de contenu. L'interface web est réalisée avec Streamlit.

## Fonctionnalités

- Recommandations personnalisées pour chaque utilisateur
- Recherche de livres similaires
- Statistiques et visualisations interactives
- Modèle régularisé avec embeddings et features de contenu

## Installation

1. Clonez le dépôt et placez-vous dans le dossier du projet.
2. Installez les dépendances :
   ```
   pip install -r requirements.txt
   ```

## Utilisation

- **Entraînement du modèle** : Utilisez le notebook `recomodel.ipynb` pour préparer les données et entraîner le modèle.
- **Sauvegarde des artefacts** : Après l'entraînement, sauvegardez le modèle et les fichiers nécessaires (`best_model_regularized.keras`, `encoders.pkl`, `book_data.pkl`, `content_embeddings.npy`).
- **Lancement de l'application web** :
   ```
   streamlit run streamlit_app.py
   ```

## Fichiers importants

- `streamlit_app.py` : Interface web Streamlit
- `recomodel.ipynb` : Pipeline complet d'entraînement et d'évaluation du modèle
- `best_model_regularized.keras` : Modèle
- `requirements.txt` : Dépendances Python

## Technologies

- TensorFlow / Keras
- Scikit-learn
- Streamlit
- Plotly, Matplotlib, Seaborn
- Pandas, NumPy

## Dataset

Ce projet utilise le dataset [Book Recommendation Dataset](https://www.kaggle.com/datasets/arashnic/book-recommendation-dataset?resource=download).
