import streamlit as st
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(page_title="Markov Decision Processes", layout="wide")
st.title("🗺️ Markov Karar Süreçleri ve Dinamik Programlama")

tab_theory, tab_sim = st.tabs(["📚 Teori: MDP ve Bellman", "🔥 İnteraktif DP: Isı Haritası"])

# ==========================================
# SEKME 1: TEORİ VE MATEMATİK
# ==========================================
with tab_theory:
    st.header("1. Finite Markov Decision Processes (MDP)")
    st.markdown("""
    Multi-Armed Bandit'te zaman kavramı ve durum (state) değişimi yoktu. Gerçek dünyada ise yaptığımız hamleler bizi yeni bir duruma sokar. Bunu **MDP (Markov Decision Process)** ile modelleriz.
    
    Bir problemin "Markov Özelliği" taşıması demek, **"Gelecek, sadece bugüne bağlıdır; geçmişin hiçbir önemi yoktur"** demektir. (Satranç tahtasına bakıp en iyi hamleyi bulmak için önceki hamleleri bilmene gerek olmaması gibi).
    """)
    
    st.subheader("Çevrenin Dinamikleri: $p(s', r \mid s, a)$")
    st.markdown("Bir $s$ durumunda, $a$ aksiyonunu alırsak, bir sonraki durumun $s'$ ve alınacak ödülün $r$ olma olasılığını ifade eder:")
    st.latex(r"p(s', r \mid s, a) \doteq \Pr\{S_{t} = s', R_{t} = r \mid S_{t-1} = s, A_{t-1} = a\}")

    st.markdown("---")
    
    st.header("2. Değer Fonksiyonları ve Bellman Denklemleri")
    st.markdown("""
    Pekiştirmeli öğrenmenin tüm kalbi **Bellman Denklemleri**'nde atar. Richard Bellman'ın bulduğu bu özyineli (recursive) yapı şunu söyler: 
    *Bir durumun değeri, o durumdan alacağın anlık ödül ile seni götüreceği bir sonraki durumun değerinin toplamına eşittir.*
    """)
    
    

    st.subheader("Durum-Değer Fonksiyonu ($v_\pi$) ve Anatomisi")
    st.markdown("Belirli bir $\pi$ politikası izlendiğinde, $s$ durumunda olmanın ne kadar iyi olduğunu gösterir. Formülü ezberlemek yerine parçalarına ayıralım:")
    st.latex(r"v_\pi(s) \doteq \sum_a \pi(a \mid s) \sum_{s', r} p(s', r \mid s, a) \left[ r + \gamma v_\pi(s') \right]")
    
    st.info("""
    💡 **Formülün İçselleştirilmesi:**
    * **$\sum_a \pi(a \mid s)$ (Ajanın Sorumluluğu):** Ajanın o durumda hangi aksiyonları hangi olasılıkla seçeceğinin toplamı. Ajanın kontrolündedir.
    * **$\sum_{s', r} p(s', r \mid s, a)$ (Çevrenin Sorumluluğu):** Aksiyon alındıktan sonra çevrenin (fiziğin/oyunun) bizi hangi yeni duruma ve ödüle sürükleyeceğinin olasılık toplamı.
    * **$[ r + \gamma v_\pi(s') ]$ (Gelecek Beklentisi):** Hemen alınacak ödül ($r$) + Gidilecek yeni durumun indirimli değeri ($\gamma v_\pi(s')$). Buna **Bootstrapping (kendi kendini besleme)** denir, çünkü bir tahmini ($v_\pi(s)$) başka bir tahmin ($v_\pi(s')$) üzerinden güncelleriz.
    """)

    st.subheader("Optimal Değer Fonksiyonu ($v_*$)")
    st.markdown("Ajan artık rastgele veya belirli bir kurala göre değil, **en yüksek getiriyi** sağlayacak aksiyonu seçtiğinde oluşan değerdir. Dikkat edersen ilk baştaki $\sum_a \pi(a|s)$ olasılık toplamı kalkmış, yerine doğrudan **$\max_a$** (açgözlü/greedy seçim) gelmiştir:")
    st.latex(r"v_*(s) \doteq \max_a \sum_{s', r} p(s', r \mid s, a) \left[ r + \gamma v_*(s') \right]")

    st.markdown("---")
    
    st.header("3. Dinamik Programlama (DP) Algoritmaları")
    st.markdown("Çevrenin dinamiklerini ($p(s', r | s, a)$) tam olarak bildiğimiz durumlarda (Model-Based), optimal politikayı bulmak için Sutton & Barto kitabının kalbi olan şu 3 adımı kullanırız:")

    # 3.1 Policy Evaluation
    st.subheader("3.1. Iterative Policy Evaluation (Politika Değerlendirmesi)")
    st.markdown("""
    **Soru:** "Elimde rastgele veya belirli kuralları olan bir $\pi$ politikası var. Eğer sonsuza kadar bu politikayı izlersem, her bir state'in değeri ($V(s)$) ne olur?"
    
    **Çözüm:** Bellman $v_\pi$ denklemini bir güncelleme kuralı haline getiririz. Her iterasyonda eski $V(s)$ değerlerini kullanarak yeni $V(s)$ değerlerini hesaplarız. Farklar çok küçülene kadar devam ederiz.
    """)
    st.markdown("""
    > **Algoritma (Sutton & Barto):**
    > 1. $V(s) = 0$ olarak başlat (tüm durumlar için).
    > 2. **Döngü (Değerler oturana kadar):**
    >    * $\Delta \leftarrow 0$
    >    * Her $s \in \mathcal{S}$ için:
    >      * $v \leftarrow V(s)$
    >      * $V(s) \leftarrow \sum_a \pi(a|s) \sum_{s',r} p(s',r|s,a)[r + \gamma V(s')]$
    >      * $\Delta \leftarrow \max(\Delta, |v - V(s)|)$
    > 3. Eğer $\Delta < \theta$ (çok küçük bir eşik değeri) ise dur.
    """)

    # 3.2 Policy Improvement
    st.subheader("3.2. Policy Improvement (Politika İyileştirmesi)")
    st.markdown("""
    **Soru:** "Elimdeki politikayı değerlendirdim ve $V(s)$ değerlerini buldum. Peki bu politikayı nasıl daha iyi hale getirebilirim?"
    
    **Çözüm:** Her bir durumda, mevcut politikanın söylediği aksiyonu yapmak yerine, bir sefere mahsus **tüm aksiyonları deneyip**, bizi en yüksek değere sahip komşu duruma götüren aksiyonu kalıcı olarak seçeriz (Greedy Action). Buna **Policy Improvement Theorem** denir.
    """)
    st.latex(r"\pi'(s) \doteq \underset{a}{\arg\max} \sum_{s', r} p(s', r \mid s, a) \left[ r + \gamma V(s') \right]")
    st.markdown("Eğer $\pi'$ yeni politikası, eski $\pi$ ile tamamen aynıysa, o zaman optimal ($\pi_*$) politikaya ulaşmışız demektir.")

    # 3.3 Value Iteration
    st.subheader("3.3. Value Iteration (Değer İterasyonu)")
    st.markdown("""
    **Soru:** "Policy Evaluation algoritmasının değerleri tam olarak oturtmasını (sonsuz döngü) beklemek zorunda mıyız? Bu çok yavaş!"
    
    **Çözüm:** Hayır! Değerlerin tam oturmasını beklemeden, **her iterasyonda (süpürmede) doğrudan en iyi aksiyonu (max) alarak** değerleri güncelleyebiliriz. Evaluation ve Improvement adımları tek bir satırda birleşir.
    """)
    st.markdown("""
    > **Algoritma (Sutton & Barto):**
    > 1. $V(s) = 0$ olarak başlat (tüm durumlar için).
    > 2. **Döngü (Değerler oturana kadar):**
    >    * $\Delta \leftarrow 0$
    >    * Her $s \in \mathcal{S}$ için:
    >      * $v \leftarrow V(s)$
    >      * **(Dikkat! Burada politika yok, doğrudan $\max_a$ var)**
    >      * $V(s) \leftarrow \max_a \sum_{s',r} p(s',r|s,a)[r + \gamma V(s')]$
    >      * $\Delta \leftarrow \max(\Delta, |v - V(s)|)$
    > 3. Eğer $\Delta < \theta$ ise dur.
    > 4. **Sonuç:** Çıkan $V(s)$ tablosuna bakarak her durum için en yüksek değeri veren yöne doğru giden optimal politikayı ($\pi_*$) çıkar.
    """)
# ==========================================
# SEKME 2: İNTERAKTİF SİMÜLASYON (HEATMAP)
# ==========================================
with tab_sim:
    st.header("🔥 Value Iteration (Değer İterasyonu) Simülatörü")
    st.markdown("""
    Matematiği gözlerinle gör! Ajanın 4x4'lük bir dünyada (Gridworld) bulunduğunu düşün. 
    Hedef (+1) sağ üstte, Tuzak (-1) ise hemen onun altında. Ajan her adımda Bellman denklemini kullanarak her bir karenin **"Değerini ($V$)"** geriye doğru güncelleyecek.
    """)

    # --- GRIDWORLD ORTAM TANIMLAMASI (OOP Mimarisinin Basitleştirilmiş Hali) ---
    GRID_W = 4
    GRID_H = 4
    GOAL = (0, 3)
    TRAP = (1, 3)
    ACTIONS = [(-1, 0), (1, 0), (0, -1), (0, 1)] # Yukarı, Aşağı, Sol, Sağ
    
    # Session State Başlatma
    if "V" not in st.session_state:
        st.session_state.V = np.zeros((GRID_H, GRID_W))
        st.session_state.iteration = 0

    c_ctrl, c_viz = st.columns([1, 2])

    with c_ctrl:
        st.subheader("DP Parametreleri")
        gamma = st.slider("İndirim Faktörü ($\gamma$ - Discount Factor)", 0.0, 1.0, 0.9, 0.05, 
                          help="Gelecekteki ödüllerin bugünkü değerini belirler. 1'e yaklaştıkça ajan uzun vadeli düşünür.")
        slip_prob = st.slider("Kayma Olasılığı (Stokastik Dinamik - $p$)", 0.0, 0.5, 0.0, 0.05,
                              help="Ajanın gitmek istediği yöne değil, rastgele başka bir yöne kayma olasılığı (Buzlu göl senaryosu).")
        step_penalty = st.number_input("Adım Cezası", value=-0.04, step=0.01, format="%.2f",
                                       help="Zaman kaybı cezası. Her hareket bu kadar puana mal olur.")
        
        st.markdown("---")
        st.write("**Algoritma Kontrolü**")
        
        if st.button("➡️ 1 Adım İterasyon Yap (Step)", use_container_width=True):
            # Bellman Optimizasyon Denklemi (Value Iteration)
            new_V = np.copy(st.session_state.V)
            
            for y in range(GRID_H):
                for x in range(GRID_W):
                    if (y, x) == GOAL or (y, x) == TRAP:
                        continue # Hedef ve Tuzak durumlarının değeri değişmez (Terminal state)
                        
                    action_values = []
                    for action in ACTIONS:
                        # Beklenen değer hesaplaması (Expected Value)
                        expected_v = 0
                        for actual_action in ACTIONS:
                            # Stokastik kayma ihtimalini hesapla
                            prob = (1.0 - slip_prob) if actual_action == action else (slip_prob / 3.0)
                            
                            ny, nx = y + actual_action[0], x + actual_action[1]
                            # Duvara çarpma kontrolü
                            if ny < 0 or ny >= GRID_H or nx < 0 or nx >= GRID_W:
                                ny, nx = y, x 
                            
                            # Ödül dinamikleri
                            reward = step_penalty
                            if (ny, nx) == GOAL: reward = 1.0
                            elif (ny, nx) == TRAP: reward = -1.0
                            
                            # Terminal durumların değeri sabittir ve 0 kabul edilir (kendi iç ödülleri hariç)
                            next_v = 0 if (ny, nx) == GOAL or (ny, nx) == TRAP else st.session_state.V[ny, nx]
                            
                            expected_v += prob * (reward + gamma * next_v)
                            
                        action_values.append(expected_v)
                    
                    # Optimal değer: Tüm eylemler içindeki en yüksek olanı seç (max)
                    new_V[y, x] = max(action_values)
            
            st.session_state.V = new_V
            st.session_state.iteration += 1

        if st.button("♻️ Sıfırla (Reset)", type="primary", use_container_width=True):
            st.session_state.V = np.zeros((GRID_H, GRID_W))
            st.session_state.iteration = 0

    with c_viz:
        st.subheader(f"📊 State-Value Tablosu $V(s)$ | İterasyon: {st.session_state.iteration}")
        
        # Plotly ile Isı Haritası (Heatmap) oluşturma
        v_display = np.copy(st.session_state.V)
        v_display[GOAL] = 1.0 # Hedefi yeşil göstermek için
        v_display[TRAP] = -1.0 # Tuzağı kırmızı göstermek için
        
        fig = px.imshow(v_display, 
                        text_auto=".2f", 
                        color_continuous_scale="RdYlGn",
                        zmin=-1, zmax=1,
                        aspect="auto",
                        labels=dict(color="Değer (Value)"))
        
        # Grid hücrelerine isim verme
        annotations = []
        for y in range(GRID_H):
            for x in range(GRID_W):
                label = ""
                if (y, x) == GOAL: label = "💎 HEDEF\n(Terminal)"
                elif (y, x) == TRAP: label = "🔥 TUZAK\n(Terminal)"
                
                if label:
                    annotations.append(dict(x=x, y=y, text=label, showarrow=False, 
                                            font=dict(color="black", size=12, weight="bold")))
        
        fig.update_layout(annotations=annotations, coloraxis_showscale=True)
        fig.update_xaxes(visible=False)
        fig.update_yaxes(visible=False)
        
        st.plotly_chart(fig, use_container_width=True)
        
        # Analiz / İçgörü Penceresi
        st.markdown("### 🧠 İçselleştirme Analizi")
        if st.session_state.iteration == 0:
            st.info("Tablo başlangıçta tamamen sıfır. Sağ üstteki hedefin varlığından ajan henüz haberdar değil. '1 Adım İterasyon Yap' butonuna basarak hedeften geriye doğru değerin nasıl yayıldığını izle.")
        elif st.session_state.iteration < 4:
            st.warning("Değer (Value) dalgası yayılmaya başladı! Bellman denklemi her adımda sadece 1 kare ötesine bakabildiği için, hedefteki bilgi haritaya tıpkı suya atılan bir taşın dalgaları gibi kare kare yayılıyor.")
        else:
            st.success("Tablo büyük ölçüde oturdu! Koyu yeşil hücreler hedefe giden en güvenli yolları gösteriyor. **Optimal Politika ($\pi_*$)**, her hücredeyken çevresindeki en yüksek değerli (en yeşil) hücreye gitmeyi seçmektir.")