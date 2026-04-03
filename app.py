import streamlit as st

st.set_page_config(page_title="RL Platform", layout="wide", page_icon="🤖")

st.title("🤖 Reinforcement Learning İneraktif Öğrenme Platformu")
st.markdown("""
Hoş geldin! Bu platform, Reinforcement Learning (Pekiştirmeli Öğrenme) algoritmalarını 
ezberlemek yerine içselleştirmeni sağlamak için tasarlandı.

Sol taraftaki menüden çalışmak istediğin konuyu seçebilirsin. Her bölümde:
* 📚 **Teorik Altyapı:** Matematiksel denklemlerin adım adım açıklamaları.
* 🎮 **İnteraktif Simülasyon:** Hiperparametreleri değiştirerek algoritmaları yarıştırdığın ortamlar.
""")

st.info("👈 Başlamak için sol menüden 'Basic_Concepts' seçeneğine tıkla.")