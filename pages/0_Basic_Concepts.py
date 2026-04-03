import streamlit as st
import numpy as np
import pandas as pd

st.set_page_config(page_title="RL Temel Kavramlar", layout="wide")
st.title("🌱 Reinforcement Learning'e Giriş ve Temel Kavramlar")

tab_theory, tab_sim, tab_design = st.tabs(["📚 Teori ve Kavramlar", "🕹️ İnteraktif Simülasyon", "🛠️ Çevre Mühendisliği (Tasarım)"])

# ==========================================
# SEKME 1: TEORİ VE KAVRAMLAR
# ==========================================
with tab_theory:
    st.header("RL Döngüsü (Agent-Environment Loop)")
    st.markdown("""
    Pekiştirmeli Öğrenme (RL), bir ajanın (agent) içinde bulunduğu durumu gözlemleyerek bir amaca ulaşmak için nasıl kararlar alması gerektiğini öğrenme sürecidir. Bu süreç sürekli bir etkileşim döngüsü şeklindedir.
    """)
    
    

    st.markdown("---")
    st.header("📖 Temel Sözlük")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("1. Agent ve Environment")
        st.markdown("""
        * **Agent (Ajan):** Öğrenen ve karar veren birimdir (Örn: Bir robot, bir satranç programı, otonom araç).
        * **Environment (Çevre/Ortam):** Ajanın dışında kalan, etkileşime girdiği her şeydir. Ajanın kararlarına tepki verir ve ona yeni durumlar/ödüller sunar.
        """)
        
        st.subheader("2. State, Action ve Reward")
        st.markdown("""
        * **State ($S_t$ - Durum):** Çevrenin $t$ anındaki durumudur. Ajanın karar vermek için kullandığı tüm bilgidir (Örn: Satranç tahtasındaki taşların konumu).
        * **Action ($A_t$ - Eylem/Aksiyon):** Ajanın $S_t$ durumundayken yapabileceği hamlelerden biridir.
        * **Reward ($R_{t+1}$ - Ödül):** Çevrenin ajana eyleminin ne kadar iyi veya kötü olduğuna dair verdiği anlık skordur (skaler bir sayıdır). RL'de tek amaç toplam ödülü maksimize etmektir.
        """)

    with col2:
        st.subheader("3. Hedef: Total Return")
        st.markdown("""
        * **Total Return ($G_t$ - Toplam Getiri):** Ajan sadece anlık ödülü değil, gelecekte alacağı tüm ödüllerin toplamını maksimize etmeye çalışır.
        """)
        st.latex(r"G_t \doteq R_{t+1} + \gamma R_{t+2} + \gamma^2 R_{t+3} + \dots = \sum_{k=0}^{\infty} \gamma^k R_{t+k+1}")
        st.markdown("""
        Buradaki $\gamma$ (Discount Factor / İndirim Faktörü), gelecekteki ödülleri ne kadar önemsediğimizi belirler ($0 \le \gamma \le 1$).
        """)
        
        st.subheader("4. Çözüm: Policy ve Value")
        st.markdown("""
        * **Policy ($\pi$ - Politika):** Ajanın davranış kuralıdır. Hangi durumda ($s$), hangi eylemi ($a$) seçeceğini söyler. $\pi(a|s)$ olarak gösterilir.
        * **Value Function ($V(s)$ - Değer Fonksiyonu):** Bir state'in "ne kadar iyi" olduğunu söyler. O state'ten başlarsak gelecekte ne kadar toplam ödül ($G_t$) bekleyebileceğimizin tahminidir.
        * **Action-Value Function ($Q(s,a)$):** Bir state'te belirli bir aksiyonu yapmanın ne kadar iyi olduğunu söyler.
        """)

# ==========================================
# SEKME 2: İNTERAKTİF SİMÜLASYON (KULLANICI AJAN OLUYOR)
# ==========================================
with tab_sim:
    st.header("🕹️ Ajan Sen Ol: Gridworld Simülasyonu")
    st.markdown("""
    Pekiştirmeli öğrenmeyi içselleştirmek için şimdi **Ajan (Agent) sen olacaksın**. 
    Aşağıdaki 5x5 Gridworld'de (Izgara Dünyası) dolaşarak ödüle ulaşmaya çalış. Her hareketin (Action) yeni bir Duruma (State) ve Ödüle (Reward) nasıl yol açtığını sağdaki panelden takip et.
    
    * 🤖 **Sen (Ajan)**: Başlangıç noktası (0,0)
    * 💎 **Hazine (+10 Ödül)**: Hedefin
    * 🔥 **Ateş Çukuru (-5 Ödül)**: Uzak dur!
    * ⬜ **Boş Kare (-1 Ödül)**: Çevre sana zaman kaybettikçe ceza verir, bu yüzden hedefe **en kısa yoldan** gitmelisin!
    """)

    # --- SESSION STATE BAŞLATMA ---
    GRID_SIZE = 5
    GOAL_POS = (4, 4)
    TRAP_POS = (2, 2)
    
    if 'agent_pos' not in st.session_state:
        st.session_state.agent_pos = [0, 0]
        st.session_state.total_return = 0
        st.session_state.step_count = 0
        st.session_state.last_action = "Yok"
        st.session_state.last_reward = 0
        st.session_state.is_done = False

    def reset_env():
        st.session_state.agent_pos = [0, 0]
        st.session_state.total_return = 0
        st.session_state.step_count = 0
        st.session_state.last_action = "Yok"
        st.session_state.last_reward = 0
        st.session_state.is_done = False

    def step(action_str, dy, dx):
        if st.session_state.is_done:
            return
            
        new_y = st.session_state.agent_pos[0] + dy
        new_x = st.session_state.agent_pos[1] + dx
        
        # Duvara çarpma kontrolü (State değişmez, ceza alınır)
        if new_y < 0 or new_y >= GRID_SIZE or new_x < 0 or new_x >= GRID_SIZE:
            reward = -1
            st.session_state.last_action = f"{action_str} (Duvara Çarptı!)"
        else:
            st.session_state.agent_pos = [new_y, new_x]
            st.session_state.last_action = action_str
            
            # Ödül hesaplama (Environment Dynamics)
            current_pos = tuple(st.session_state.agent_pos)
            if current_pos == GOAL_POS:
                reward = 10
                st.session_state.is_done = True
            elif current_pos == TRAP_POS:
                reward = -5
            else:
                reward = -1 # Yaşama cezası (Step penalty)
                
        st.session_state.last_reward = reward
        st.session_state.total_return += reward
        st.session_state.step_count += 1

    col_game, col_info = st.columns([1, 1])

    # --- OYUN TAHTASI ÇİZİMİ ---
    with col_game:
        # Görsel Grid oluşturma
        grid = np.full((GRID_SIZE, GRID_SIZE), "⬜", dtype=object)
        grid[GOAL_POS] = "💎"
        grid[TRAP_POS] = "🔥"
        
        # Eğer ajan hazineye veya tuzağa geldiyse ikisini üst üste gösterme mantığı
        agent_y, agent_x = st.session_state.agent_pos
        if tuple(st.session_state.agent_pos) == GOAL_POS:
            grid[agent_y, agent_x] = "🎉"
        elif tuple(st.session_state.agent_pos) == TRAP_POS:
            grid[agent_y, agent_x] = "💀"
        else:
            grid[agent_y, agent_x] = "🤖"

        # Grid'i DataFrame olarak göster (Temiz görünüm)
        df_grid = pd.DataFrame(grid)
        # DataFrame görünümünü stilize et (İndeksleri ve sütun isimlerini gizle)
        st.dataframe(df_grid, use_container_width=True)

        # --- KONTROLCÜLER (ACTION SEÇİMİ) ---
        st.write("**Eylem Seç ($A_t$):**")
        c1, c2, c3 = st.columns([1,1,1])
        with c2:
            st.button("⬆️ Yukarı", on_click=step, args=("Yukarı", -1, 0), disabled=st.session_state.is_done, use_container_width=True)
        c4, c5, c6 = st.columns([1,1,1])
        with c4:
            st.button("⬅️ Sol", on_click=step, args=("Sol", 0, -1), disabled=st.session_state.is_done, use_container_width=True)
        with c5:
            st.button("⬇️ Aşağı", on_click=step, args=("Aşağı", 1, 0), disabled=st.session_state.is_done, use_container_width=True)
        with c6:
            st.button("➡️ Sağ", on_click=step, args=("Sağ", 0, 1), disabled=st.session_state.is_done, use_container_width=True)
            
        st.button("♻️ Yeniden Başla", on_click=reset_env, type="primary")

    # --- ANLIK DURUM VE ÖDÜL TAKİBİ ---
    with col_info:
        st.subheader("📊 Zaman Adımı (Timestep): $t=" + str(st.session_state.step_count) + "$")
        
        # Metrikleri büyük ve güzel göstermek için st.metric kullanıyoruz
        mc1, mc2 = st.columns(2)
        mc1.metric("Mevcut Durum ($S_t$)", f"({st.session_state.agent_pos[0]}, {st.session_state.agent_pos[1]})")
        mc2.metric("Son Eylem ($A_{t-1}$)", st.session_state.last_action)
        
        mc3, mc4 = st.columns(2)
        mc3.metric("Alınan Ödül ($R_t$)", st.session_state.last_reward)
        mc4.metric("Toplam Getiri ($G_0$)", st.session_state.total_return)
        
        st.markdown("---")
        st.write("### 🧠 Çevrenin (Environment) Matematiği")
        st.markdown(f"""
        Şu an **$S_{st.session_state.step_count} = ({st.session_state.agent_pos[0]}, {st.session_state.agent_pos[1]})$** durumundasın. 
        """)
        
        if st.session_state.is_done:
            st.success(f"Oyun Bitti! {st.session_state.step_count} adımda hedefe ulaştın. Toplam Getirin (Return): {st.session_state.total_return}")
            st.info("Pekiştirmeli öğrenmedeki asıl amaç olan **Politikayı (Policy) Optimize Etmek**, işte tam olarak bu oyunu en az eksi puan alarak (en kısa yoldan ve tuzaklara düşmeden) bitirecek kuralları matematiksel olarak keşfetmektir.")
        else:
            st.info("💡 Her adımında -1 ödül (ceza) alıyorsun. Bu, sistemin seni hedefe **en kısa sürede** ulaşmaya teşvik etme yöntemidir. Eğer bu -1 cezası olmasaydı, ajan sonsuza kadar boş karelerde gezinebilirdi.")

# ==========================================
# SEKME 3: ÇEVRE MÜHENDİSLİĞİ (STATE & REWARD TASARIMI)
# ==========================================
with tab_design:
    st.header("🛠️ RL Mühendisliği: State Vektörü ve Matematiksel Ödül Tasarımı")
    st.markdown("""
    Gerçek dünya RL projelerinde hazır ortamlar bulunmaz. Ajanın gözlemlerini (State) boyutluluk lanetine (Curse of Dimensionality) düşmeden seçmeli ve hedefi, sömürüye (Reward Hacking) izin vermeyecek matematiksel bir Ödül Fonksiyonu (Reward Function) ile modellemelisin.
    """)

    # --- İNTERAKTİF TASARIM ATÖLYELERİ ---
    st.subheader("⚙️ Gelişmiş Matematiksel Tasarım Atölyeleri")
    st.markdown("Aşağıdaki zorlu mühendislik problemlerinden birini seç. Çeldiricilere dikkat et; bazı terimler sadece modeli bozmak veya ajanı tembelleştirmek için oradadır!")
    
    workshop = st.selectbox("🧪 Atölye Senaryosu Seçiniz:", [
        "1. Yüksek Enerjili Lazer (HEL) Dinamik Hedef Takibi",
        "2. Çift Kollu Robotik Manipülasyon (MARL - MuJoCo)",
        "3. Çoklu Ajan Pursuit-Evasion (Kaçan Hedefi Kıstırma)"
    ])

    st.markdown("---")
    
    # ==========================================
    # ATÖLYE 1: YÜKSEK ENERJİLİ LAZER (HEL)
    # ==========================================
    if workshop.startswith("1"):
        st.info("**Senaryo:** Yüksek hızla manevra yapan bir tehdidi takip eden, yönlendirilmiş lazer sisteminin PPO ajanı. Ajan gimbal motorlarına tork komutları üretir. Hedefi imha etmek için lazerin belirli bir süre tam hedefin merkezinde kalması (ısıl birikim) gerekmektedir.")
        
        c1, c2 = st.columns([1, 1.5])
        
        with c1:
            st.write("🔍 **State Vektörü Seçimleri**")
            s_kin = st.checkbox(r"Hedefin Bağıl Konumu ve Hızı ($p_{rel}, v_{rel}$)", value=True)
            s_gimbal = st.checkbox(r"Gimbal Açıları ($\theta, \phi$)", value=False)
            s_accel = st.checkbox(r"Hedefin Anlık İvmesi ($a_{target}$)", value=True) # Çeldirici
            s_rgb = st.checkbox("Optik Sensör RGB Matrisi (64x64x3)", value=False) # Çeldirici
            
        with c2:
            st.write("🧮 **Ödül Fonksiyonu Denklemi ($R_t$)**")
            st.latex(r"R_t = C_{kill} \cdot \mathbb{I}_{kill} + C_{step} + C_{track} \cdot e^{-d_{error}} + C_{jitter} \cdot \|\Delta \tau\|^2 + C_{heat} \cdot \max(0, T - T_{max})")
            st.markdown("*Burada $d_{error}$ hedefe olan açısal hata, $\|\Delta \tau\|^2$ ardışık tork komutları arasındaki fark (sarsıntı), $\mathbb{I}_{kill}$ ise hedefin imha edilme durumudur (0 veya 1).*")
            
            c2_1, c2_2 = st.columns(2)
            c_kill = c2_1.number_input("C_kill (İmha Ödülü)", value=0.0, step=10.0)
            c_step = c2_1.number_input("C_step (Zaman Adımı)", value=0.0, step=0.1)
            c_track = c2_1.number_input("C_track (Yoğun Takip Ödülü)", value=0.0, step=1.0)
            c_jitter = c2_2.number_input("C_jitter (Sarsıntı Çarpanı)", value=0.0, step=0.1)
            c_heat = c2_2.number_input("C_heat (Aşırı Isınma Çarpanı)", value=0.0, step=1.0)

        st.markdown("---")
        st.write("📊 **Tasarım Analizi**")
        
        errors = []
        warnings = []
        success = False
        
        # State Değerlendirmesi
        if not s_kin:
            errors.append("Bağıl konum ve hız olmadan ajan hedefi takip edemez (POMDP problemi).")
        if not s_gimbal:
            errors.append("Gimbal açılarını vermedin. Ajan mekanik sınırlara yaklaştığını (gimbal lock) bilemez.")
        if s_accel:
            warnings.append("İvme verisi sensörlerde genellikle çok gürültülüdür ve PPO/DQN ajanlarında 'policy jitter' yaratır. Hız verisi üzerinden ağın kendi içsel ivme çıkarımını yapması daha stabildir.")
        if s_rgb:
            errors.append("Koordinat bazlı bir MLP ağını RGB piksel matrisi ile beslemek 'Curse of Dimensionality' yaratır. Görsel veri işlenecekse CNN tabanlı ayrı bir encoder gereklidir, doğrudan state vektörüne ham piksel konmaz.")
            
        # Reward Değerlendirmesi
        if c_kill <= 0:
            errors.append("Hedefi imha etmenin pozitif bir getirisi (C_kill > 0) yok! Ajan asıl amacını öğrenemez.")
        if c_jitter >= 0:
            errors.append("Ardışık komut farkına (Sarsıntı) negatif bir ceza (C_jitter < 0) vermedin. Ajan yüksek frekanslı sinyaller üreterek gimbal motorlarını fiziksel olarak yakacaktır.")
        if c_heat >= 0:
            errors.append("Aşırı ısınmaya ceza (C_heat < 0) vermedin. Sistemin termal limitleri aşılacaktır.")
        
        # Kritik Reward Hacking Kontrolü
        if c_track > 0 and c_kill > 0 and (c_track * 100 > c_kill):
             warnings.append("Kritik Reward Hacking Riski: Yoğun takip ödülü (C_track), imha ödülüne (C_kill) göre çok yüksek. Ajan, hedefi hızlıca imha edip episodun bitmesini istemeyecek. Bunun yerine hedefi 'ısıtıp' yokedilme sınırında tutarak sonsuz C_track puanı kasmayı seçecektir!")
        if c_step > 0:
             errors.append("Her zaman adımında (C_step) pozitif ödül verdin. Ajan hedefi asla vurmaz, sadece hayatta kalıp zaman geçirerek puan toplar.")
             
        if not errors and not warnings:
            if c_kill > 50 and c_track > 0 and c_track < c_kill/10 and c_jitter < -0.1 and c_step <= 0 and c_heat < -10:
                success = True
                st.success("✅ Mükemmel Tasarım! İstikrarlı motor komutları üreten, ısıl sınırları koruyan ve hedefi 'sömürmeden' en kısa sürede imha etmeye odaklı, gerçek dünya standartlarında bir HEL RL mimarisi kurdun.")
            else:
                st.info("Katsayılar mantıksal olarak doğru yönde (artı/eksi), ancak oransal dengeleri henüz tam optimize edilmemiş. (Örn: İmha ödülünü artır, sarsıntı cezasını hafif negatif yap).")

        for err in errors:
            st.error(f"🚨 HATA: {err}")
        for warn in warnings:
            st.warning(f"⚠️ UYARI: {warn}")

    # ==========================================
    # ATÖLYE 2: ÇİFT KOLLU MANİPÜLASYON (ALOHA/MuJoCo)
    # ==========================================
    elif workshop.startswith("2"):
        st.info("**Senaryo:** İki ayrı robotik kolun (Multi-Agent) tek bir uzun/ağır nesneyi her iki ucundan tutarak havaya kaldırması. Koordinasyon şarttır, kollar ters yöne çekerse nesne düşer veya simülasyonda nesneye aşırı tork uygulanır.")
        
        c1, c2 = st.columns([1, 1.5])
        
        with c1:
            st.write("🔍 **State Vektörü Seçimleri**")
            s_joint = st.checkbox(r"Kendi Eklem Açıları ve Hızları ($q, \dot{q}$)", value=True)
            s_obj = st.checkbox(r"Nesnenin 6D Pozu ($x, y, z, \text{quaternion}$)", value=True)
            s_other_act = st.checkbox(r"Diğer Kolun Bir Önceki Aksiyonu ($a_{t-1}^{other}$)", value=False)
            s_force = st.checkbox(r"End-Effector Kuvvet Sensörü Verisi", value=False)
            
        with c2:
            st.write("🧮 **Ödül Fonksiyonu Denklemi ($R_t$)**")
            st.latex(r"R_t = C_{lift} \cdot \Delta z_{obj} + C_{drop} \cdot \mathbb{I}_{drop} + C_{async} \cdot \|F_1 - F_2\| + C_{work} \cdot \sum \tau^2")
            st.markdown("*Burada $\Delta z_{obj}$ nesnenin yerden yüksekliği, $\|F_1 - F_2\|$ iki kolun nesneye uyguladığı zıt yönlü kuvvetlerin farkı, $\sum \tau^2$ ise harcanan toplam eklem torkudur.*")
            
            c2_1, c2_2 = st.columns(2)
            c_lift = c2_1.number_input("C_lift (Kaldırma Çarpanı)", value=0.0, step=10.0)
            c_drop = c2_1.number_input("C_drop (Düşürme Cezası)", value=0.0, step=10.0)
            c_async = c2_2.number_input("C_async (Asenkron Kuvvet Çarpanı)", value=0.0, step=1.0)
            c_work = c2_2.number_input("C_work (Tork/İş Çarpanı)", value=0.0, step=0.1)

        st.markdown("---")
        st.write("📊 **Tasarım Analizi**")
        
        errors = []
        success = False
        
        if not s_joint or not s_obj:
            errors.append("Ajanın kendi eklemleri veya nesnenin pozu state'te yok. Kontrol imkansız.")
        if not s_force and c_async != 0:
             errors.append("Ödül fonksiyonunda kuvvet farkını (C_async) kullanıyorsun ama state vektöründe kuvvet sensörü (Force Sensor) verisi yok! Ajan nasıl senkronize olacağını göremez.")
        if not s_other_act:
             st.warning("⚠️ MAPPO gibi Multi-Agent sistemlerde merkezi bir critic (CTDE) kullanılmıyorsa, diğer ajanın bir önceki aksiyonunu bilmek koordinasyonu ciddi şekilde hızlandırır.")
             
        if c_lift <= 0:
            errors.append("Kaldırma çarpanı (C_lift) pozitif olmalı, aksi takdirde kollar nesneyi kaldırmaz.")
        if c_drop >= 0:
            errors.append("Nesneyi düşürmenin şiddetli bir negatif cezası (C_drop) olmalıdır.")
        if c_async >= 0:
            errors.append("Asenkron kuvvete (C_async) ceza vermezsen, kollar nesneyi zıt yönlere çekiştirerek simülasyonu patlatır.")
        if c_work >= 0:
            errors.append("Harcanan torka (C_work) negatif küçük bir ceza (Energy Penalty) vermezsen, kollar görev yaparken gereksiz yere maksimum güçte kasılarak mekanik aşınmaya yol açar.")

        if not errors:
            if c_lift > 10 and c_drop < -50 and c_async < -5 and c_work < -0.1:
                st.success("✅ Mükemmel Tasarım! CTDE (Centralized Training Decentralized Execution) mimarilerine çok uygun, tork-verimli ve asenkron çekişmeleri engelleyen gerçekçi bir manipülasyon formülasyonu.")
            else:
                st.info("Katsayıların işaretleri doğru ancak dengeleri kurulmalı. Düşürme cezası, kaldırma ödülünden çok daha büyük (dominant) olmalıdır.")
                
        for err in errors:
            st.error(f"🚨 HATA: {err}")

    # ==========================================
    # ATÖLYE 3: ÇOKLU AJAN PURSUIT-EVASION
    # ==========================================
    elif workshop.startswith("3"):
        st.info("**Senaryo:** 3 Avcı (Pursuer) ajanın, 1 hızlı Kaçak (Evader) ajanı çevrelerek yakalaması. Tek avcı kaçağa yetişemez, geometrik olarak köşeye sıkıştırmaları gerekir.")
        
        c1, c2 = st.columns([1, 1.5])
        
        with c1:
            st.write("🔍 **State Vektörü Seçimleri**")
            s_own = st.checkbox(r"Kendi Konumu ve Hızı ($p_i, v_i$)", value=True)
            s_evader = st.checkbox(r"Kaçağın Konumu ($p_e$)", value=True)
            s_allies = st.checkbox(r"Diğer Avcıların Konumları ($p_{j \neq i}$)", value=False)
            s_lidar = st.checkbox("Sürekli 360 Lidar Taraması (1024 Işın)", value=False) # Çeldirici
            
        with c2:
            st.write("🧮 **Ödül Fonksiyonu Denklemi ($R_i$)**")
            st.latex(r"R_i = C_{catch} \cdot \mathbb{I}_{catch} + C_{dist} \cdot \Delta \|p_i - p_e\| + C_{collab} \cdot \text{Area}(\Delta_{123})")
            st.markdown("*Burada $\Delta \|p_i - p_e\|$ kaçağa yaklaşma/uzaklaşma miktarı (Potansiyel Farkı), $\text{Area}(\Delta_{123})$ ise 3 avcının oluşturduğu üçgenin (veya çokgenin) alanıdır.*")
            
            c2_1, c2_2 = st.columns(2)
            c_catch = c2_1.number_input("C_catch (Yakalama Ortak Ödülü)", value=0.0, step=10.0)
            c_dist = c2_1.number_input("C_dist (Bireysel Yaklaşma Ödülü)", value=0.0, step=1.0)
            c_collab = c2_2.number_input("C_collab (Kuşatma/Alan Çarpanı)", value=0.0, step=1.0)

        st.markdown("---")
        st.write("📊 **Tasarım Analizi**")
        
        errors = []
        warnings = []
        
        if not s_allies and c_collab != 0:
            errors.append("Diğer avcıların konumu state'te yokken (s_allies), avcıların oluşturduğu alanı (C_collab) optimize etmelerini bekleyemezsin.")
        if s_lidar:
            warnings.append("Saf konumsal (x,y) pursuit-evasion problemlerinde 1024 ışınlı Lidar verisi modeli inanılmaz yavaşlatır. Engelli/duvarlı karmaşık bir labirent değilse, sadece bağıl vektörler kullanılmalıdır.")
            
        if c_catch <= 0:
            errors.append("Yakalama (Terminal) ödülü olmak zorundadır.")
        if c_dist > 0 and c_collab <= 0:
            warnings.append("🚨 Tipik MARL Başarısızlığı: Sadece bireysel mesafeyi (C_dist) ödüllendirirsen avcılar kaçağın arkasında tek sıra (kuyruk) halinde dizilir. Asla kuşatamazlar. Alan çarpanına (C_collab) pozitif ödül vererek genişleyip çevreyi sarmalarını sağlamalısın.")
        if c_dist < 0:
            errors.append("Bireysel yaklaşma çarpanı (C_dist) negatif olamaz, aksi halde ajanlar hedeften kaçar.")
            
        if not errors and not warnings:
            if c_catch > 50 and c_dist > 0 and c_collab > 0:
                st.success("✅ Mükemmel! Bireysel çıkarlar (C_dist) ile takım/kuşatma çıkarlarını (C_collab) harmanlayan gerçekçi bir Multi-Agent (MAPPO/MADDPG) ödül tasarımı.")
            else:
                st.info("Değerleri uygun şekilde ayarla. Yakalama > Kuşatma > Bireysel Yaklaşma sıralaması genellikle en iyi stabiliteyi sağlar.")

        for err in errors:
            st.error(f"🚨 HATA: {err}")
        for warn in warnings:
            st.warning(f"⚠️ UYARI: {warn}")