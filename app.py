import streamlit as st
import nltk 
import spacy
import string
import pandas as pd
import matplotlib.pyplot as plt

from nltk.tokenize import sent_tokenize, word_tokenize
from nltk.stem import PorterStemmer, LancasterStemmer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer

#download nltk data
nltk.download('punkt_tab')
nltk.download('stopwords')

#load spacy model
nlp = spacy.load("en_core_web_sm")

#streamlit page config
st.set_page_config(
    page_title="NLP Preprocessing",
    layout="wide"
)

#app title
st.title("NLP Preprocessing App")
st.write("Tokenization, Text Cleaning, Stemming, Lemmatization, Bag of Words and TF-IDF")

#user input
text=st.text_area("Enter text for NLP Processing", height=150,
                  placeholder="Example: Aman is the HOD of HIT and loves NLP")

#sidebar options
option=st.sidebar.radio(
    "Select NLP Technique",
    [
        "Tokenization",
        "Text Cleaning",
        "Stemming",
        "Lemmatization", 
        "Bag of Words",
        "TF-IDF"
    ]
)

#process button
if st.button("Process Text"):
    if text.strip() == "":
        st.warning("Please enter some text ...")

    #tokenization
    elif option == "Tokenization":
        st.subheader("Tokenization output")
        col1, col2, col3 = st.columns(3)

        #sentence tokenization
        with col1:
            st.markdown("### Sentence Tokenization")
            sentences = sent_tokenize(text)
            st.write(sentences)

        #word tokenization 
        with col2:
            st.markdown("### Word Tokeinzation")
            words = word_tokenize(text)
            st.write(words)

        #character tokenization
        with col3:
            st.markdown("### Character Tokeinzation")
            characters = list(text)
            st.write(characters)

    #Text cleaning
    elif option == "Text Cleaning":
        st.subheader("Text Cleaning output")

        #convert text to lowercase
        text_lower = text.lower()

        #remove punctuation & numbers
        cleaned_text = "".join(
            ch for ch in text_lower
            if ch not in string.punctuation and not ch.isdigit()
        )

        #remove stopwords using spaCy
        doc = nlp(cleaned_text)
        final_words = [
            token.text for token in doc
            if not token.is_stop and token.text.strip() != ""
        ]

        st.markdown("### Original Text")
        st.write(text)

        st.markdown("### Cleaned Text")
        st.write(" ".join(final_words))

    #stemming
    elif option == "Stemming":
        st.subheader("Stemming output")

        words = word_tokenize(text)

        porter = PorterStemmer()
        lancaster = LancasterStemmer()

        #apply stemming
        porter_stem = [porter.stem(word) for word in words]
        lancaster_stem = [lancaster.stem(word) for word in words]

        df = pd.DataFrame({
            "Original Word": words,
            "Porter Stemmer": porter_stem,
            "Lancaster Stemmer": lancaster_stem
        })

        st.dataframe(df, use_container_width=True)

    # LEMMATIZATION
    elif option == "Lemmatization":
        st.subheader("Lemmatization using spaCy")

        doc = nlp(text)
        data = [(token.text, token.pos_, token.lemma_) for token in doc]

        df = pd.DataFrame(data, columns=["Word", "POS", "Lemma"])
        st.dataframe(df, use_container_width=True)

    # BAG OF WORDS
    elif option == "Bag of Words":
        st.subheader("Bag of Words Representation")

        vectorizer = CountVectorizer()
        X = vectorizer.fit_transform([text])

        vocab = vectorizer.get_feature_names_out()
        freq = X.toarray()[0]

        df = pd.DataFrame({
            "Word": vocab,
            "Frequency": freq
        }).sort_values(by="Frequency", ascending=False)

        st.markdown("### BoW Frequency Table")
        st.dataframe(df, use_container_width=True)

        # PIE CHART (TOP-N WORDS)
        st.markdown("### Word Frequency Distribution (Top 10)")

        top_n = 10
        df_top = df.head(top_n)

        fig, ax = plt.subplots()
        ax.pie(
            df_top["Frequency"],
            labels=df_top["Word"],
            autopct="%1.1f%%",
            startangle=90
        )
        ax.axis("equal")  # Makes pie circular

        st.pyplot(fig)

    #TF-IDF
    elif option == "TF-IDF":
        st.subheader("TF-IDF Representation")

        # Create TF-IDF vectorizer
        vectorizer = TfidfVectorizer()

        # Fit and transform the input text
        X = vectorizer.fit_transform([text])

        # Get words and their TF-IDF scores
        vocab = vectorizer.get_feature_names_out()
        scores = X.toarray()[0]

        # Create DataFrame
        df = pd.DataFrame({
             "Word": vocab,
             "TF-IDF Score": scores
        }).sort_values(by="TF-IDF Score", ascending=False)

        st.markdown("### TF-IDF Score Table")
        st.dataframe(df, use_container_width=True)
        #Bigger score -> more important word
        #Equal score -> same importance

#DONE