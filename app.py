from urllib.parse import urlparse

import joblib
import pandas as pd
import streamlit as st

from features import extract_features

NEEDS_SCALING = False   # Random Forest : pas de normalisation nécessaire

TRUSTED_DOMAINS = {
    "google.com", "youtube.com", "facebook.com", "instagram.com",
    "wikipedia.org", "github.com", "microsoft.com", "apple.com",
    "amazon.com", "linkedin.com", "twitter.com", "x.com",
    "whatsapp.com", "tiktok.com", "netflix.com", "paypal.com",
}

st.set_page_config(page_title="Détecteur de phishing", page_icon="🛡️")


@st.cache_resource
def load_artifacts():
    return (joblib.load("model.pkl"),
            joblib.load("scaler.pkl"),
            joblib.load("columns.pkl"))


model, scaler, columns = load_artifacts()


def is_trusted(url):
    host = (urlparse(url).hostname or "").lower()
    return any(host == d or host.endswith("." + d) for d in TRUSTED_DOMAINS)


def explain(f):
    flags = []
    if f["is_ip"]:
        flags.append("Adresse IP à la place d'un nom de domaine")
    if f["has_at"]:
        flags.append("Présence du caractère @ dans l'URL")
    if not f["is_https"]:
        flags.append("Connexion non sécurisée (pas de HTTPS)")
    if f["num_subdomains"] >= 3:
        flags.append(f"Beaucoup de sous-domaines ({f['num_subdomains']})")
    if f["url_length"] > 75:
        flags.append(f"URL très longue ({f['url_length']} caractères)")
    if f["num_hyphens"] >= 3:
        flags.append(f"Nombreux tirets ({f['num_hyphens']})")
    if f["num_suspicious_words"] >= 2:
        flags.append("Plusieurs mots sensibles (login, secure, bank...)")
    return flags


st.title("🛡️ Détecteur d'URL de phishing")
st.caption("L'analyse porte uniquement sur la forme de l'URL : "
           "le site n'est jamais ouvert.")

tab1, tab2 = st.tabs(["Analyser une URL", "Comparaison des modèles"])

with tab1:
    url = st.text_input("Colle une URL complète (avec https:// ou http://)")

    if st.button("Analyser") and url.strip():
        url = url.strip()
        if "://" not in url:
            url = "https://" + url
            st.info("Aucun schéma détecté : l'analyse est faite avec https://. "
                    "Pour tester une URL en http, écris-la en entier.")

        if is_trusted(url):
            st.success("✅ Domaine connu et fiable (liste blanche)")
            st.caption("Le modèle n'est pas utilisé : il analyse seulement la "
                       "forme de l'URL, pas la réputation du site.")
        else:
            feats = extract_features(url)
            X = pd.DataFrame([feats])[columns]
            X_in = scaler.transform(X) if NEEDS_SCALING else X

            proba = model.predict_proba(X_in)[0]
            p_phishing = proba[list(model.classes_).index(0)]

            if p_phishing >= 0.5:
                st.error(f"⚠️ URL suspecte : phishing probable ({p_phishing:.1%})")
            else:
                st.success(f"✅ URL probablement légitime "
                           f"({1 - p_phishing:.1%} de confiance)")

            st.progress(float(p_phishing), text="Probabilité de phishing")

            flags = explain(feats)
            st.subheader("Indices relevés dans l'URL")
            if flags:
                for f in flags:
                    st.write("• " + f)
            else:
                st.write("Aucun indice suspect évident.")

            with st.expander("Variables calculées"):
                st.dataframe(X.T.rename(columns={0: "valeur"}))

with tab2:
    st.write("Performances des modèles sur le jeu de test (20 %).")
    try:
        st.dataframe(pd.read_csv("results.csv"))
    except FileNotFoundError:
        st.warning("Le fichier results.csv est introuvable.")