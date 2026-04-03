import streamlit as st
import numpy as np
import pandas as pd
import plotly.express as px

# Modülleri içe aktarıyoruz
from src.environments.k_armed_bandit import KArmedBanditEnv
from src.algorithms.bandits.epsilon_greedy import EpsilonGreedyAgent
from src.algorithms.bandits.ucb import UCBAgent
from src.algorithms.bandits.gradient import GradientBanditAgent

st.set_page_config(page_title="Multi-Armed Bandit", layout="wide")
st.title("🎰 Multi-Armed Bandit (Çok Kollu Canavar)")

# Üç sekme (Tab) oluşturuyoruz
tab_theory, tab_sim, tab_step = st.tabs(["📚 Teori ve Matematik", "📊 Toplu Simülasyon", "🔬 Adım Adım Analiz"])

# ==========================================
# SEKME 1: TEORİ VE MATEMATİK
# ==========================================
with tab_theory:
    st.header("🎰 Multi-Armed Bandit (MAB) Problemi Nedir?")
    st.markdown("""
    Bir kumarhanede olduğunu ve karşında **$k$ adet kollu makine (slot makinesi)** olduğunu hayal et. 
    Her bir kolu çektiğinde sana belirli bir ihtimalle ve belirli bir dağılımdan rastgele bir ödül veriyor. 
    Ancak sorun şu: **Hangi makinenin ortalama olarak en çok kazandırdığını (gerçek değerini) bilmiyorsun.**
    
    Amacın, sınırlı sayıdaki deneme hakkınla **toplam ödülü maksimize etmek**. 
    
    Bunu yapmak için her kolun "Beklenen Değerini" (Expected Value) tahmin etmen gerekir. Bir aksiyonun ($a$) gerçek değerine $q_*(a)$ dersek:
    """)
    st.latex(r"q_*(a) \doteq \mathbb{E}[R_t \mid A_t = a]")
    st.markdown("""
    Ajan (Agent) bu gerçek değeri bilmediği için, zaman $t$'deki kendi tahminlerini $Q_t(a)$ olarak tutar ve her denemede bu tahminleri günceller.
    """)

    st.markdown("---")
    
    st.header("⚖️ Keşif ve Sömürü İkilemi (Exploration vs. Exploitation)")
    
    st.markdown("""
    RL'in kalbindeki en temel problem budur. Ajan her adımda bir karar vermek zorundadır:
    * **Sömürü (Exploitation):** O ana kadar elde ettiğin bilgilere dayanarak **en iyi olduğunu düşündüğün** kolu çekmek. Bu, kısa vadede en yüksek ödülü garanti eder.
    * **Keşif (Exploration):** Belki de henüz yeterince denemediğin için kötü zannettiğin ama aslında çok kazandıran başka bir makine vardır. Bunu bulmak için **bildiğin en iyi kol yerine başka kolları** denemek. Bu, kısa vadede zarar ettirse de uzun vadede daha iyi bir strateji bulmanı sağlar.

    Aşağıdaki algoritmalar, bu ikilemi çözmek için farklı matematiksel felsefeler kullanır.
    """)

    st.markdown("---")

    st.header("🧠 Çözüm Yaklaşımları ve Algoritmalar")
    
    st.subheader("1. Epsilon-Greedy ($\epsilon$-Greedy): 'Basit ve Etkili'")
    st.markdown("""
    **Felsefesi:** "Çoğunlukla bildiğim en iyi yoldan gideyim, ama arada sırada (çok küçük bir ihtimalle) delilik yapıp tamamen rastgele bir şey deneyeyim."
    
    Ajan, her adımda $1 - \epsilon$ ihtimalle o anki Q-tablosundaki en yüksek değere sahip kolu (greedy/açgözlü) seçer. Ancak $\epsilon$ ihtimalle (örneğin %10) tamamen rastgele bir kol çeker.
    
    *Tahminlerin Güncellenmesi (Incremental Implementation):* Ajan, eski tahminini gelen yeni ödüle göre "hata payı" kadar günceller.
    """)
    st.latex(r"Q_{n+1} = Q_n + \alpha \left[ R_n - Q_n \right]")
    st.markdown("""
    **İçselleştirme Notu:** Formüldeki $[R_n - Q_n]$ kısmı **Hatadır (Error)**. Gerçekte aldığın ödül ile beklediğin ödül arasındaki farktır. Ajan, bu hatayı $\alpha$ (adım boyu) ile çarparak eski beklentisini düzeltir.
    """)
    
    st.subheader("2. Upper Confidence Bound (UCB): 'Belirsizlikte İyimserlik'")
    st.markdown("""
    **Felsefesi:** "Rastgele keşfetmek aptalcadır. Bir kolu ne kadar az denediysem, onun hakkında o kadar az şey biliyorum demektir. Belirsiz olan şey potansiyel barındırır. Öyleyse seçimi yaparken sadece tahmini ödülü değil, **belirsizliği (potansiyeli) de hesaba katmalıyım.**"
    
    UCB, sadece sömürü (Q değeri) üzerinden değil, formüle bir **keşif bonusu** ekleyerek seçim yapar:
    """)
    st.latex(r"A_t \doteq \underset{a}{\arg\max} \left[ Q_t(a) + c \sqrt{\frac{\ln t}{N_t(a)}} \right]")
    st.markdown("""
    **Matematiğin Şiiri (Karekök içindeki terim):**
    * $t$ (Toplam geçen zaman): Sen oyunu oynadıkça pay kısmındaki $\ln t$ sürekli büyür. Yani zaman geçtikçe tüm kolların keşif bonusu yavaş yavaş artar.
    * $N_t(a)$ (O kolun seçilme sayısı): Bir kolu seçtiğinde payda büyür. Payda büyüdüğü için o koldaki **belirsizlik azalır** ve keşif bonusu düşer.
    * $c$ (Güven derecesi): Bu bonusa ne kadar ağırlık vereceğini belirleyen hiperparametredir.
    """)

    st.subheader("3. Gradient Bandit: 'Değer Biçme, Tercih Et'")
    st.markdown("""
    **Felsefesi:** "Kolların bana tam olarak kaç puan vereceğini ($Q(a)$) hesaplamak zorunda değilim. Sadece kolların birbirine göre **ne kadar tercih edilebilir** ($H(a)$) olduğunu bilmem yeterli."
    
    Gradient Bandit, kolların tahmin edilen değerlerini tutmaz. Bunun yerine her kol için bir tercih skoru ($H_t(a)$) tutar. Bu skorları **Softmax** fonksiyonundan geçirerek olasılıklara ($\pi_t(a)$) dönüştürür:
    """)
    st.latex(r"Pr\{A_t = a\} \doteq \frac{e^{H_t(a)}}{\sum_{b=1}^k e^{H_t(b)}} \doteq \pi_t(a)")
    st.markdown("""
    Ajan bir kolu seçer, ödül alır ve bu ödülü **Ortalama Ödül (Baseline)** ile kıyaslar.
    * Eğer aldığı ödül, ortalamadan **büyükse**: O kolun tercih skorunu ($H$) artırır.
    * Eğer aldığı ödül, ortalamadan **küçükse**: O kolun tercih skorunu ($H$) düşürür.
    
    Bu sayede ajan, mutlak değerleri öğrenmek yerine "neyin neyden daha iyi olduğunu" göreceli olarak (Gradient Ascent kullanarak) öğrenir.
    """)
    
# ==========================================
# SEKME 2: TOPLU SİMÜLASYON
# ==========================================
with tab_sim:
    st.sidebar.header("Genel Ayarlar")
    k_arms = st.sidebar.slider("Kol Sayısı (k)", 2, 20, 10)
    steps = st.sidebar.number_input("Adım Sayısı (Steps)", 100, 5000, 1000, 100)
    runs = st.sidebar.slider("Bağımsız Simülasyon Sayısı (Ortalama için)", 1, 500, 50)
    
    st.sidebar.header("Algoritma Parametreleri")
    eps = st.sidebar.slider("Epsilon-Greedy ($\epsilon$)", 0.0, 1.0, 0.1, 0.01)
    c_val = st.sidebar.slider("UCB (c parametresi)", 0.0, 5.0, 2.0, 0.1)
    alpha = st.sidebar.slider("Gradient Bandit ($\alpha$)", 0.01, 1.0, 0.1, 0.01)
    
    if st.button("🚀 Karşılaştırmalı Simülasyonu Başlat", use_container_width=True):
        
        rewards_eps = np.zeros(steps)
        rewards_ucb = np.zeros(steps)
        rewards_grad = np.zeros(steps)
        
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        for run in range(runs):
            env = KArmedBanditEnv(k=k_arms)
            optimal_reward = env.get_optimal_reward()
            
            agent_eps = EpsilonGreedyAgent(k=k_arms, epsilon=eps)
            agent_ucb = UCBAgent(k=k_arms, c=c_val)
            agent_grad = GradientBanditAgent(k=k_arms, alpha=alpha)
            
            for step in range(steps):
                # Epsilon-Greedy
                action_eps = agent_eps.select_action()
                reward_eps, _ = env.step(action_eps)
                agent_eps.update(action_eps, reward_eps)
                rewards_eps[step] += reward_eps
                
                # UCB
                action_ucb = agent_ucb.select_action()
                reward_ucb, _ = env.step(action_ucb)
                agent_ucb.update(action_ucb, reward_ucb)
                rewards_ucb[step] += reward_ucb
                
                # Gradient Bandit
                action_grad = agent_grad.select_action()
                reward_grad, _ = env.step(action_grad)
                agent_grad.update(action_grad, reward_grad)
                rewards_grad[step] += reward_grad
            
            if run % (runs // 10 + 1) == 0:
                progress_bar.progress((run + 1) / runs)
                status_text.text(f"Simülasyon hesaplanıyor... ({run+1}/{runs})")
        
        progress_bar.empty()
        status_text.empty()
        
        rewards_eps /= runs
        rewards_ucb /= runs
        rewards_grad /= runs
        
        df = pd.DataFrame({
            "Adım": np.arange(steps) + 1,
            f"Epsilon-Greedy (eps={eps})": rewards_eps,
            f"UCB (c={c_val})": rewards_ucb,
            f"Gradient (alpha={alpha})": rewards_grad
        })
        
        df_melted = df.melt(id_vars=["Adım"], var_name="Algoritma", value_name="Ortalama Ödül")
        
        fig = px.line(df_melted, x="Adım", y="Ortalama Ödül", color="Algoritma", 
                      title=f"{runs} Bağımsız Simülasyonun Ortalaması")
        
        st.plotly_chart(fig, use_container_width=True)
        st.success("Tüm algoritmaların öğrenme eğrileri çıkarıldı. UCB'nin başlangıçtaki dalgalanmasına (aşırı keşif) ve sonrasındaki hızlı yükselişine dikkat et!")

# ==========================================
# SEKME 3: ADIM ADIM İZLEYİCİ
# ==========================================
with tab_step:
    st.header("🔬 Algoritma Mikroskobu")
    st.markdown("Burada seçtiğin algoritmanın her adımda nasıl karar verdiğini ve hafızasını nasıl güncellediğini görebilirsin.")

    # Algoritma Seçimi
    step_alg = st.selectbox("İzlenecek Algoritma", ["Epsilon-Greedy", "UCB", "Gradient Bandit"])

    # --- SESSION STATE BAŞLATMA VE GÜNCELLEME ---
    # Eğer ortam henüz kurulmadıysa VEYA sidebar'dan kol sayısı (k_arms) değiştirildiyse sıfırla
    if 'step_env' not in st.session_state or st.session_state.step_env.k != k_arms:
        st.session_state.step_env = KArmedBanditEnv(k=k_arms)
        st.session_state.step_agent = None
        st.session_state.current_step = 0
        st.session_state.history = []

    col_ctrl1, col_ctrl2, col_ctrl3 = st.columns(3)
    
    # --- SIFIRLAMA BUTONU ---
    if col_ctrl1.button("♻️ Ortamı & Ajanı Sıfırla", use_container_width=True):
        st.session_state.step_env.reset()
        st.session_state.current_step = 0
        st.session_state.history = []
        
        # Seçilen algoritmaya ve sidebar'daki hiperparametrelerine göre ajanı oluştur
        if step_alg == "Epsilon-Greedy":
            st.session_state.step_agent = EpsilonGreedyAgent(k=k_arms, epsilon=eps)
        elif step_alg == "UCB":
            st.session_state.step_agent = UCBAgent(k=k_arms, c=c_val)
        else:
            st.session_state.step_agent = GradientBanditAgent(k=k_arms, alpha=alpha)
        st.rerun()

    # Eğer henüz ajan oluşturulmadıysa (ilk açılış veya k_arms değişimi sonrası)
    if st.session_state.step_agent is None:
        if step_alg == "Epsilon-Greedy":
            st.session_state.step_agent = EpsilonGreedyAgent(k=k_arms, epsilon=eps)
        elif step_alg == "UCB":
            st.session_state.step_agent = UCBAgent(k=k_arms, c=c_val)
        else:
            st.session_state.step_agent = GradientBanditAgent(k=k_arms, alpha=alpha)

    # --- ADIM ATMA BUTONU ---
    if col_ctrl2.button("➡️ Sonraki Adım", type="primary", use_container_width=True):
        agent = st.session_state.step_agent
        env = st.session_state.step_env
        
        # 1. Action Seç
        action = agent.select_action()
        # 2. Reward Al
        reward, is_optimal = env.step(action)
        # 3. Update Et
        agent.update(action, reward)
        
        st.session_state.current_step += 1
        st.session_state.history.append({
            "Adım": st.session_state.current_step,
            "Seçilen Kol": action,
            "Alınan Ödül": round(reward, 2),
            "Optimal mi?": "✅ Evet" if is_optimal else "❌ Hayır"
        })

    # --- GÖRSELLEŞTİRME ---
    st.write(f"**Mevcut Adım:** {st.session_state.current_step}")
    
    c1, c2 = st.columns([2, 1])
    
    with c1:
        st.subheader("Ajanın Tahminleri vs Gerçeklik")
        
        # Hangi ajanın devrede olduğuna göre Q tablosunu veya H tablosunu alıyoruz
        if isinstance(st.session_state.step_agent, GradientBanditAgent):
            agent_estimates = st.session_state.step_agent.h_values
            y_label = "Ajanın Tercihi (H)"
        else:
            agent_estimates = st.session_state.step_agent.q_estimates
            y_label = "Ajanın Tahmini (Q)"

        # Grafik Verisi Hazırlama (k_arms dinamik olarak kullanılıyor)
        plot_df = pd.DataFrame({
            "Kol": [f"Kol {i}" for i in range(k_arms)],
            "Gerçek Değer (q*)": st.session_state.step_env.q_true,
            y_label: agent_estimates
        })
        
        fig_compare = px.bar(plot_df, x="Kol", y=["Gerçek Değer (q*)", y_label],
                             barmode="group", color_discrete_sequence=['#2ecc71', '#3498db'])
        st.plotly_chart(fig_compare, use_container_width=True)
        st.caption("Yeşil çubuklar sabit gerçekliktir. Mavi çubuklar ajanın her adımda güncellediği hafızasıdır.")

    with c2:
        st.subheader("Son 5 İşlem Geçmişi")
        if st.session_state.history:
            # Sadece son 5 işlemi ters sırada göster (en yeni en üstte)
            history_df = pd.DataFrame(st.session_state.history).tail(5).iloc[::-1]
            st.dataframe(history_df, hide_index=True, use_container_width=True)
        else:
            st.info("Henüz bir adım atılmadı. 'Sonraki Adım' butonuna tıklayarak simülasyonu başlat.")

    # --- MATEMATİKSEL İÇGÖRÜ ---
    st.markdown("---")
    st.subheader("🧠 Algoritmaya Özel İçgörü")
    
    if step_alg == "UCB" and isinstance(st.session_state.step_agent, UCBAgent):
        agent = st.session_state.step_agent
        if agent.t > 0:
            # 1e-5 sıfıra bölme hatasını önlemek içindir
            uncert = agent.c * np.sqrt(np.log(agent.t) / (agent.action_counts + 1e-5))
            st.write("**UCB Belirsizlik Payı (Exploration Bonus):**")
            
            uncert_df = pd.DataFrame({"Kol": [f"Kol {i}" for i in range(k_arms)], "Belirsizlik Skoru": uncert})
            fig_uncert = px.bar(uncert_df, x="Kol", y="Belirsizlik Skoru", color_discrete_sequence=['#e74c3c'])
            st.plotly_chart(fig_uncert, use_container_width=True)
            
            st.info("Ajanın az denediği kollarda bu 'bonus' yüksek çıkar, böylece ajan o kolu denemeye teşvik edilir. Kol denendikçe bu skor düşer.")
            
    elif step_alg == "Epsilon-Greedy" and isinstance(st.session_state.step_agent, EpsilonGreedyAgent):
        agent = st.session_state.step_agent
        st.write(f"Ajan şu an **%{ (1 - agent.epsilon) * 100:.0f}** ihtimalle en iyi tahmine sahip kolu seçme (Sömürü/Exploitation), **%{ agent.epsilon * 100:.0f}** ihtimalle ise tamamen rastgele bir kol seçme (Keşif/Exploration) modunda çalışıyor.")
        
    elif step_alg == "Gradient Bandit" and isinstance(st.session_state.step_agent, GradientBanditAgent):
        agent = st.session_state.step_agent
        if agent.t > 0:
            st.write(f"**Ortalama Ödül (Baseline):** {agent.average_reward:.3f}")
            st.write("Ajan, kolların olasılık dağılımını Softmax fonksiyonu ile hesapladı:")
            
            probs_df = pd.DataFrame({"Kol": [f"Kol {i}" for i in range(k_arms)], "Seçilme Olasılığı (%)": agent.action_probs * 100})
            fig_probs = px.pie(probs_df, values="Seçilme Olasılığı (%)", names="Kol", title="Aksiyon Seçim Olasılıkları")
            st.plotly_chart(fig_probs, use_container_width=True)