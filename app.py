import streamlit as st

from pipeline import run
from preprocessing import preprocess_text

st.title("Hashtag generator")
st.write("Paste an English text. Up to 500 words works best.")
text = st.text_area("Your text", height=280)
method = st.radio("Method", ["grammar", "tfidf"], horizontal=True,
                  format_func={"grammar": "Grammatical analysis", "tfidf": "TF-IDF"}.get)
limit = st.slider("Number of hashtags (0 = automatic, above 12 gives a warning)", 0, 30, 0)

if st.button("Generate hashtags", type="primary"):
    if not text.strip():
        st.info("Paste some text first.")
    else:
        try:
            result = run(text, method, limit or None)
        except ValueError as error:
            st.error(str(error))
            st.stop()
        if result["warning"]:
            st.warning(result["warning"])
        if result["notice"]:
            st.warning(result["notice"])
        if result["hashtags"]:
            st.code(" ".join(result["hashtags"]), language=None, wrap_lines=True)
            st.caption(f"{len(result['hashtags'])} hashtags from {result['words']} words")
        else:
            st.info("No hashtags found. Try a longer, more descriptive text.")
        with st.expander("Preprocessing result"):
            st.write(preprocess_text(text))
