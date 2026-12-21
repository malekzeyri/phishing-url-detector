# Détecteur d'URL de phishing

Mini-projet d'Intelligence Artificielle (cybersécurité) : classification d'URL
en « phishing » ou « légitime » avec le machine learning, et interface Streamlit.

## Fichiers
- `features.py` : calcule les variables à partir d'une URL
- `train.py` : entraîne le modèle Random Forest
- `compare.py` : compare plusieurs algorithmes
- `app.py` : interface Streamlit

## Dataset
PhiUSIIL Phishing URL (UCI Machine Learning Repository).
Place le fichier dans `dataset/dataset.csv`.

## Lancer le projet
    pip install -r requirements.txt
    python train.py
    streamlit run app.py

## Limites
- L'analyse porte seulement sur la forme de l'URL, pas sur le contenu du site.
- Le résultat est une estimation, pas une vérification.