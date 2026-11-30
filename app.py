from pathlib import Path
from tempfile import TemporaryDirectory
import streamlit as st
from rag import Retriever

st.title('Recherche dans Attention Is All You Need')
@st.cache_resource
def load(pdf, modified):
    return Retriever(Path(pdf), Path('index'))

pdf = Path('article.pdf')
if not pdf.is_file():
    st.info('Placer le PDF du cours sous article.pdf, à côté de app.py.')
    st.stop()
engine = load(str(pdf), pdf.stat().st_mtime_ns)
question = st.text_input('Question ou mots-clés')
image = st.file_uploader('Image de recherche', type=['png','jpg','jpeg'])
k = st.slider('Nombre de résultats', 1, 10, 5)
if st.button('Rechercher', disabled=not (question.strip() or image)):
    with TemporaryDirectory() as tmp:
        path = None
        if image:
            path = Path(tmp) / 'requete'
            path.write_bytes(image.getvalue())
        for result in engine.search(question, path, k):
            st.caption(f"Page {result['page']} · {result['kind']} · cosinus {result['score']} · {result['id']}")
            if result['kind']=='image':
                st.image(str(engine.directory/result['content']), width=320)
            else:
                st.write(result['content'])
