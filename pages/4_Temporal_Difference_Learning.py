import streamlit as st
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import time

st.set_page_config(page_title="Temporal Difference Learning", layout="wide")
st.title("⏳ Temporal Difference (TD) Learning")

tab_theory, tab_sim = st.tabs(["📚 Teori ve Algoritmalar", "🧗‍♂️ İnteraktif Simülasyon: Cliff Walking"])

# ==========================================
# SEKME 1: TEORİ VE MATEMATİK
# ==========================================
with tab_theory:
    st.header("1. Neden Temporal Difference (TD)?")
    st.markdown(r"""
    Monte Carlo (MC) yöntemlerinde, bir hamlenin iyi mi kötü mü olduğunu anlamak için o oyunun (epizodun) sonlanmasını beklemek zorundaydık. Çünkü formüldeki hedefimiz o elin gerçek toplam getirisiydi ($G_t$).
    
    Ancak gerçek hayatta oyunlar çok uzun sürebilir veya hiç bitmeyebilir (Continuous tasks). Bir satranç hamlesinin iyi olduğunu anlamak için oyunun sonundaki matı beklemek yerine, **bir adım sonraki tahtanın durumuna bakarak** mevcut hamlemizi değerlendirebiliriz. İşte TD budur: **Tahminimizi, bir adım sonraki başka bir tahminimizle güncelleriz (Bootstrapping).**
    """)
    
    st.markdown("---")
    
    st.header("2. TD Prediction (TD(0))")
    st.markdown(r"""
    **Amaç:** Elimizdeki $\pi$ politikasının durum-değer fonksiyonunu ($V(s)$) hesaplamak.
    
    TD(0), MC'nin aksine tüm $G_t$'yi beklemez. Sadece bir adım atar, anlık ödülü ($R_{t+1}$) alır ve gittiği yeni durumun mevcut değerini ($V(S_{t+1})$) kullanarak bir hedef belirler.
    
    **TD Hedefi (Target):** $R_{t+1} + \gamma V(S_{t+1})$
    **TD Hatası (Error - $\delta_t$):** $\delta_t \doteq R_{t+1} + \gamma V(S_{t+1}) - V(S_t)$
    """)
    st.latex(r"V(S_t) \leftarrow V(S_t) + \alpha \left[ R_{t+1} + \gamma V(S_{t+1}) - V(S_t) \right]")
    
    st.info(r"""
    **Tabular TD(0) for estimating $v_\pi$:**
    
    1. **Girdi (Input):** Değerlendirilecek politika $\pi$
    2. **Parametre:** Adım boyu (step size) $\alpha \in (0, 1]$
    3. **Başlat:** Tüm $s \in \mathcal{S}^+$ için $V(s)$ rastgele ata. $V(terminal) = 0$ olmalı.
    4. **Döngü (Her epizod için):**
       * $S$'i başlat (Başlangıç durumu).
       * **İç Döngü (Epizodun her adımı için):**
         * $S$ durumunda $\pi$ politikasına göre $A$ aksiyonunu seç.
         * $A$'yı uygula, ödülü ($R$) ve yeni durumu ($S'$) gözlemle.
         * $V(S) \leftarrow V(S) + \alpha [R + \gamma V(S') - V(S)]$
         * $S \leftarrow S'$
       * $S$ terminal (bitiş) durumuna gelene kadar iç döngüye devam et.
    """)
    st.success(r"💡 **İçselleştirme (Biyolojik Bağlantı):** Bilim insanları, beynimizdeki Dopamin nöronlarının tam olarak **TD Hatası ($\delta_t$)** denklemiyle ateşlendiğini kanıtlamıştır! Beklediğinden iyi bir şey olursa dopamin artar (Pozitif hata), beklediğin ödül gelmezse dopamin düşer (Negatif hata). TD(0), makine öğrenmesindeki en 'biyolojik' algoritmadır.")

    st.markdown("---")
    
    st.header("3. On-policy TD Control: SARSA")
    st.markdown(r"""
    TD Prediction ile $V(s)$ bulmayı anladık. Şimdi MC'de yaptığımız gibi kontrol (optimizasyon) problemine geçip **Aksiyon-Değer ($Q(s, a)$)** tablosunu güncelleyeceğiz.
    
    SARSA algoritması adını kullandığı değişkenlerin diziliminden alır: **S**tate, **A**ction, **R**eward, **S**tate (S'), **A**ction (A'). SARSA bir **On-policy** algoritmadır. Yani hem çevreyi keşfeden ajan hem de değerlendirilen politika aynıdır (Örn: $\epsilon$-greedy).
    """)
    st.latex(r"Q(S, A) \leftarrow Q(S, A) + \alpha \left[ R + \gamma Q(S', A') - Q(S, A) \right]")
    
    st.warning(r"""
    **Sarsa (on-policy TD control) for estimating $Q \approx q_*$:**
    
    1. **Parametreler:** Adım boyu $\alpha \in (0, 1]$, küçük bir $\epsilon > 0$
    2. **Başlat:** Tüm $s \in \mathcal{S}^+, a \in \mathcal{A}(s)$ için $Q(s,a)$ rastgele ata. $Q(terminal, \cdot) = 0$.
    3. **Döngü (Her epizod için):**
       * $S$'i başlat.
       * $Q$ tablosundan türetilen politikayı (örn. $\epsilon$-greedy) kullanarak $S$ için bir $A$ seç.
       * **İç Döngü (Epizodun her adımı için):**
         * $A$ aksiyonunu al, ödülü ($R$) ve yeni durumu ($S'$) gözlemle.
         * Yeni durum $S'$ için de **aynı politikayı ($\epsilon$-greedy)** kullanarak yeni bir $A'$ seç! *(Kritik adım)*
         * $Q(S, A) \leftarrow Q(S, A) + \alpha [R + \gamma Q(S', A') - Q(S, A)]$
         * $S \leftarrow S'$ ve $A \leftarrow A'$
       * $S$ terminal duruma gelene kadar iç döngüye devam et.
    """)

    st.markdown("---")
    
    st.header("4. Off-policy TD Control: Q-Learning")
    st.markdown(r"""
    RL tarihindeki en büyük kırılma noktası (1989 - Watkins). Q-learning bir **Off-policy** yöntemdir. 
    Ajan ortamda deli gibi $\epsilon$-greedy (veya tamamen rastgele) takılarak veri toplayabilir (Behavior Policy). Ancak $Q$ tablosunu güncellerken, bir sonraki adımda **"gerçekte hangi rastgele aksiyonu aldığına" ($A'$) bakmaz.** Bir sonraki state'deki ($S'$) **"en iyi aksiyonun (max)"** potansiyelini hedef (target) olarak kabul eder.
    """)
    st.latex(r"Q(S_t, A_t) \leftarrow Q(S_t, A_t) + \alpha \left[ R_{t+1} + \gamma \max_a Q(S_{t+1}, a) - Q(S_t, A_t) \right]")
    
    st.error(r"""
    **Q-learning (off-policy TD control) for estimating $\pi \approx \pi_*$:**
    
    1. **Parametreler:** Adım boyu $\alpha \in (0, 1]$, küçük bir $\epsilon > 0$
    2. **Başlat:** Tüm $s \in \mathcal{S}^+, a \in \mathcal{A}(s)$ için $Q(s,a)$ rastgele ata. $Q(terminal, \cdot) = 0$.
    3. **Döngü (Her epizod için):**
       * $S$'i başlat.
       * **İç Döngü (Epizodun her adımı için):**
         * $Q$ tablosundan türetilen politikayı (örn. $\epsilon$-greedy) kullanarak $S$ için bir $A$ seç.
         * $A$ aksiyonunu al, ödülü ($R$) ve yeni durumu ($S'$) gözlemle.
         * $Q(S, A) \leftarrow Q(S, A) + \alpha [R + \gamma \max_a Q(S', a) - Q(S, A)]$ *(İşte sihir burada! $A'$ seçilmiyor, direkt max alınıyor)*
         * $S \leftarrow S'$
       * $S$ terminal duruma gelene kadar iç döngüye devam et.
    """)

    st.markdown("---")
    
    st.header("5. Gelişmiş TD Algoritmaları")
    
    col_exp, col_dbl = st.columns(2)
    with col_exp:
        st.subheader("Expected SARSA")
        st.markdown(r"""
        SARSA $S'$ durumunda fiilen aldığı $A'$ eyleminin değerini kullanır (Varyansı yüksektir). Q-Learning en yüksek (max) değeri kullanır. 
        **Expected SARSA** ise bu ikisinin ortasıdır: $S'$ durumundaki *tüm* olası eylemlerin değerini, o eylemlerin politikada seçilme olasılıklarıyla çarparak (Beklenen Değer - Expected Value) kullanır. Q-learning'den daha stabil öğrenir.
        """)
        st.latex(r"Q(S, A) \leftarrow Q(S, A) + \alpha \left[ R + \gamma \sum_a \pi(a|S') Q(S', a) - Q(S, A) \right]")

    with col_dbl:
        st.subheader("Double Q-Learning")
        st.markdown(r"""
        **Maximization Bias (Maksimizasyon Yanılgısı):** Q-learning her güncellemede $\max$ fonksiyonunu kullandığı için, başlangıçtaki rastgele şanslı (yüksek ama hatalı) değerleri gerçek değer sanıp "overestimation" (aşırı değerleme) yapar.
        Çözüm **Double Q-learning**'dir. İki ayrı tablo ($Q_1$ ve $Q_2$) tutar. Biri en iyi aksiyonu **seçer**, diğeri o aksiyonun **değerini biçer**.
        """)
        
    st.info(r"""
    **Double Q-learning, for estimating $Q_1 \approx Q_2 \approx q_*$:**
    
    1. **Başlat:** $Q_1(s,a)$ ve $Q_2(s,a)$ rastgele atanır.
    2. **Döngü (Her adımda):**
       * $A$ aksiyonunu, $(Q_1 + Q_2)$'ye göre $\epsilon$-greedy olarak seç.
       * $A$'yı uygula, $R$ ve $S'$ al.
       * **%50 Olasılıkla (Yazı gelirse):**
         * $Q_1(S,A) \leftarrow Q_1(S,A) + \alpha \left[ R + \gamma Q_2(S', \arg\max_a Q_1(S',a)) - Q_1(S,A) \right]$
       * **%50 Olasılıkla (Tura gelirse):**
         * $Q_2(S,A) \leftarrow Q_2(S,A) + \alpha \left[ R + \gamma Q_1(S', \arg\max_a Q_2(S',a)) - Q_2(S,A) \right]$
    """)

# ==========================================
# SEKME 2: İNTERAKTİF SİMÜLASYON (CLIFF WALKING)
# ==========================================
with tab_sim:
    st.header("🧗‍♂️ Cliff Walking (Uçurum Yürüyüşü)")
    st.markdown("Ajan (S) noktasından başlayıp (G) hedefine ulaşmaya çalışır. Uçuruma (Cliff) düşersen **-100 ödül** alır ve başa dönersin. Diğer her adım **-1 ödül** verir.")

    # Çevre (Environment) Dinamikleri
    ROWS, COLS = 4, 12
    START = (3, 0)
    GOAL = (3, 11)
    ACTIONS = ["⬆️ Yukarı", "➡️ Sağ", "⬇️ Aşağı", "⬅️ Sol"]
    
    def is_cliff(state):
        return state[0] == 3 and 1 <= state[1] <= 10

    def step_env(state, action_idx):
        r, c = state
        if action_idx == 0: r = max(0, r - 1)
        elif action_idx == 1: c = min(COLS - 1, c + 1)
        elif action_idx == 2: r = min(ROWS - 1, r + 1)
        elif action_idx == 3: c = max(0, c - 1)
        
        next_state = (r, c)
        
        if is_cliff(next_state):
            return START, -100, False # Uçuruma düşme (Başa döner)
        elif next_state == GOAL:
            return next_state, 0, True # Hedefe ulaşma (Ödül 0, Kitaptaki standart)
        else:
            return next_state, -1, False # Normal adım

    def get_eps_greedy(q_table, state, eps):
        if np.random.rand() < eps:
            return np.random.randint(4)
        values = q_table[state[0], state[1], :]
        return np.random.choice(np.flatnonzero(values == values.max()))

    tab_micro, tab_macro = st.tabs(["🔬 Adım Adım İzleyici (Mikroskop)", "🔭 Eğitim Sonrası Karşılaştırma (Makroskop)"])

    # --- ALT SEKME 1: ADIM ADIM İZLEYİCİ ---
    with tab_micro:
        st.subheader("Adım Adım Q-Tablosu Güncellemesi")
        
        # Session State Başlatma
        if "td_q_table" not in st.session_state:
            st.session_state.td_q_table = np.zeros((ROWS, COLS, 4))
            st.session_state.td_state = START
            st.session_state.td_action = None
            st.session_state.td_history = []
            st.session_state.td_step_count = 0
            
        c1, c2, c3 = st.columns([1, 1, 1])
        with c1:
            alg_choice = st.selectbox("Algoritma Seç", ["Q-Learning (Off-policy)", "SARSA (On-policy)"])
        with c2:
            eps_val = st.slider("Keşif Oranı ($\epsilon$)", 0.0, 1.0, 0.1, 0.05)
        with c3:
            alpha_val = st.slider("Öğrenme Oranı ($\alpha$)", 0.01, 1.0, 0.5, 0.05)
            
        col_ctrl1, col_ctrl2 = st.columns(2)
        if col_ctrl1.button("♻️ Sıfırla", use_container_width=True):
            st.session_state.td_q_table = np.zeros((ROWS, COLS, 4))
            st.session_state.td_state = START
            st.session_state.td_action = None
            st.session_state.td_history = []
            st.session_state.td_step_count = 0
            st.rerun()
            
        # Adım Atma Mantığı
        if col_ctrl2.button("➡️ 1 Adım İlerle", type="primary", use_container_width=True):
            state = st.session_state.td_state
            q_table = st.session_state.td_q_table
            
            if state == GOAL:
                st.session_state.td_state = START # Hedefe ulaşıldıysa başa dön
                st.session_state.td_action = None
                st.rerun()
                
            # SARSA için aksiyon önceden seçilmiş olmalı (veya ilk adımsa şimdi seç)
            if alg_choice == "SARSA (On-policy)" and st.session_state.td_action is not None:
                action = st.session_state.td_action
            else:
                action = get_eps_greedy(q_table, state, eps_val)
                
            next_state, reward, done = step_env(state, action)
            
            # TD Target Hesaplama
            if alg_choice == "Q-Learning (Off-policy)":
                # Q-Learning: Next State'teki MAX değeri alır
                best_next_val = np.max(q_table[next_state[0], next_state[1], :])
                td_target = reward + 1.0 * best_next_val # gamma = 1.0
                next_action_str = f"max(Q) = {best_next_val:.2f}"
                st.session_state.td_action = None # Bir sonraki adım kendi seçecek
            else:
                # SARSA: Next State için politikaya göre fiili aksiyon seçer
                next_action = get_eps_greedy(q_table, next_state, eps_val)
                next_val = q_table[next_state[0], next_state[1], next_action]
                td_target = reward + 1.0 * next_val
                next_action_str = f"Q(A'={ACTIONS[next_action]}) = {next_val:.2f}"
                st.session_state.td_action = next_action # Sonraki adımda bunu KULLANMAK ZORUNDA
            
            # Güncelleme
            old_q = q_table[state[0], state[1], action]
            td_error = td_target - old_q
            q_table[state[0], state[1], action] += alpha_val * td_error
            
            # Kayıt tutma
            st.session_state.td_history.insert(0, {
                "Adım": st.session_state.td_step_count,
                "Durum": state,
                "Aksiyon": ACTIONS[action],
                "Ödül": reward,
                "TD Hatası": round(td_error, 2)
            })
            
            st.session_state.td_state = next_state
            st.session_state.td_q_table = q_table
            st.session_state.td_step_count += 1
            
            # Formülü ekrana basmak için geçici değişkenlere atıyoruz
            st.session_state.last_update = f"Q({state}, {ACTIONS[action]}) \leftarrow {old_q:.2f} + {alpha_val} \cdot [ {reward} + 1.0 \cdot ({next_action_str}) - {old_q:.2f} ] \Rightarrow \mathbf{{{q_table[state[0], state[1], action]:.2f}}}"

        # Görselleştirme
        col_viz1, col_viz2 = st.columns([2, 1])
        
        with col_viz1:
            st.markdown("**Grid Dünyası (Her hücredeki Maksimum Q Değeri)**")
            # State-Value (V) haritasını Q tablosundaki max eylemlerle çizelim
            v_map = np.max(st.session_state.td_q_table, axis=2)
            v_map[3, 1:11] = -100 # Uçurum görseli
            
            # Isı haritası metinleri (Ajanın konumu)
            text_map = np.full((ROWS, COLS), "", dtype=object)
            text_map[st.session_state.td_state] = "🤖"
            text_map[GOAL] = "🎯"
            
            fig = px.imshow(v_map, text_auto=".1f", color_continuous_scale="RdBu", 
                            zmin=-50, zmax=0, aspect="auto")
            
            for y in range(ROWS):
                for x in range(COLS):
                    if is_cliff((y,x)): text_map[y,x] = "🔥"
                    fig.add_annotation(x=x, y=y, text=text_map[y,x], showarrow=False, font=dict(size=24))
            
            fig.update_xaxes(visible=False)
            fig.update_yaxes(visible=False)
            st.plotly_chart(fig, use_container_width=True)
            
            if "last_update" in st.session_state:
                st.info("🧠 **Son Adımın Denklemi:**")
                st.latex(st.session_state.last_update)

        with col_viz2:
            st.markdown("**Son 5 Adım Geçmişi**")
            if st.session_state.td_history:
                st.dataframe(pd.DataFrame(st.session_state.td_history[:5]), hide_index=True)
                
            st.markdown("---")
            st.markdown("**Mevcut Hücredeki Q-Değerleri:**")
            curr_s = st.session_state.td_state
            q_vals = st.session_state.td_q_table[curr_s[0], curr_s[1], :]
            df_q = pd.DataFrame({"Yön": ACTIONS, "Q-Değeri": q_vals})
            st.bar_chart(df_q.set_index("Yön"))

    # --- ALT SEKME 2: MAKROSKOP ---
    with tab_macro:
        st.subheader("500 Epizod Sonrası Rota Karşılaştırması")
        st.markdown("Burada Q-Learning ve SARSA'nın eğitim bittikten sonra seçtikleri nihai politikalar yer alır. Renkler düzeltilmiştir: Siyah=Uçurum, Yeşil=Hedef, Beyaz=Güvenli Yol.")
        
        if st.button("🚀 Modelleri Eğit ve Karşılaştır", use_container_width=True):
            status = st.empty()
            status.info("Modeller 500 epizod boyunca eğitiliyor...")
            
            q_sarsa = np.zeros((ROWS, COLS, 4))
            q_qlearn = np.zeros((ROWS, COLS, 4))
            eps, alpha, gamma = 0.1, 0.5, 1.0
            
            for ep in range(500):
                # SARSA
                s_s = START
                a_s = get_eps_greedy(q_sarsa, s_s, eps)
                while s_s != GOAL:
                    ns_s, r_s, _ = step_env(s_s, a_s)
                    na_s = get_eps_greedy(q_sarsa, ns_s, eps)
                    q_sarsa[s_s[0], s_s[1], a_s] += alpha * (r_s + gamma * q_sarsa[ns_s[0], ns_s[1], na_s] - q_sarsa[s_s[0], s_s[1], a_s])
                    s_s, a_s = ns_s, na_s
                    
                # Q-Learning
                s_q = START
                while s_q != GOAL:
                    a_q = get_eps_greedy(q_qlearn, s_q, eps)
                    ns_q, r_q, _ = step_env(s_q, a_q)
                    best_next = np.max(q_qlearn[ns_q[0], ns_q[1], :])
                    q_qlearn[s_q[0], s_q[1], a_q] += alpha * (r_q + gamma * best_next - q_qlearn[s_q[0], s_q[1], a_q])
                    s_q = ns_q

            status.empty()
            
            # Yolları Bulma
            def get_greedy_path(q_table):
                path, state = [START], START
                for _ in range(30):
                    if state == GOAL: break
                    action = np.argmax(q_table[state[0], state[1], :])
                    state, _, _ = step_env(state, action)
                    path.append(state)
                return path
                
            path_sarsa = get_greedy_path(q_sarsa)
            path_qlearn = get_greedy_path(q_qlearn)
            
            # Yeni ve Temiz Görselleştirme
            grid_viz = np.zeros((ROWS, COLS)) # 0: Normal (Beyaz)
            for c in range(1, 11): grid_viz[3, c] = -1 # -1: Uçurum (Siyah)
            grid_viz[START] = 0.5 # 0.5: Başlangıç (Gri)
            grid_viz[GOAL] = 1 # 1: Hedef (Yeşil)
            
            custom_colors = [[0.0, "#2c3e50"], [0.4, "#ecf0f1"], [0.6, "#bdc3c7"], [1.0, "#27ae60"]]
            
            fig2 = go.Figure(data=go.Heatmap(z=grid_viz, colorscale=custom_colors, showscale=False, xgap=2, ygap=2))
            
            # SARSA Yolu (Kalın, Açık Mavi)
            fig2.add_trace(go.Scatter(x=[p[1] for p in path_sarsa], y=[p[0] for p in path_sarsa], 
                                     mode='lines+markers', name='SARSA (Güvenli)', 
                                     line=dict(color='#3498db', width=6), marker=dict(size=12)))
            # Q-Learning Yolu (Kesik çizgili, Kırmızı)
            fig2.add_trace(go.Scatter(x=[p[1] for p in path_qlearn], y=[p[0] for p in path_qlearn], 
                                     mode='lines+markers', name='Q-Learning (Tehlikeli)', 
                                     line=dict(color='#e74c3c', width=6, dash='dash'), marker=dict(size=12)))
                                     
            for r in range(ROWS):
                for c in range(COLS):
                    txt = "S" if (r,c)==START else ("G" if (r,c)==GOAL else ("Cliff" if is_cliff((r,c)) else ""))
                    if txt: fig2.add_annotation(x=c, y=r, text=f"<b>{txt}</b>", showarrow=False, font=dict(color="white" if txt=="Cliff" else "black"))
                        
            fig2.update_layout(yaxis=dict(autorange="reversed"))
            st.plotly_chart(fig2, use_container_width=True)
            
            c_sarsa, c_q = st.columns(2)
            c_sarsa.info("**SARSA:** Gelecekte kendi dikkatsizliğinden ($\epsilon$) uçuruma düşebileceğini hesaplar ve uçurumdan uzak durur.")
            c_q.error("**Q-Learning:** Max(Q) aldığı için gelecekte hiç hata yapmayacağını varsayar. Uçurumun dibinden tehlikeli ama kısa yolu çizer.")