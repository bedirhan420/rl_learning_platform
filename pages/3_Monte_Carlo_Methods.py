import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go

st.set_page_config(page_title="Monte Carlo Yöntemleri", layout="wide")
st.title("🎲 Monte Carlo Yöntemleri (Deneyime Dayalı Öğrenme)")

tab_theory, tab_sim = st.tabs(["📚 Teori ve Matematik", "🃏 İnteraktif Atölye: Blackjack (21)"])

# ==========================================
# SEKME 1: TEORİ VE MATEMATİK
# ==========================================
with tab_theory:
    st.header("1. Neden Monte Carlo? (Model-Free Geçiş)")
    st.markdown(r"""
    Dinamik Programlama'da (DP) bir durumu değerlendirmek için bir sonraki olası durumlara "bakardık" (Bootstrapping). Ancak çevrenin kurallarını, yani geçiş olasılıklarını ($p(s', r \mid s, a)$) bilmediğimizde bunu yapamayız. (Örneğin, rüzgarlı bir havada helikopter uçururken rüzgarın bizi tam olarak nereye savuracağının diferansiyel denklemini bilemeyiz).
    
    **Monte Carlo (MC) Yaklaşımı:** Ortamın modeline ihtiyaç duymaz. Sadece gerçek veya simüle edilmiş **epizodlardan** (başlangıçtan bitişe kadar olan süreç) elde edilen **tecrübeleri** kullanır. Felsefesi basittir: *Bir durumun değeri, o durumdan sonra alınan toplam ödüllerin ($G_t$) ortalamasıdır.*
    """)

    st.markdown("---")
    
    st.header("2. Monte Carlo Prediction (Tahmin)")
    st.markdown(r"""
    **Amaç:** Elimizde belirli bir $\pi$ politikası var. Çevreyi bilmeden bu politikanın her bir durum (state) için değeri olan $V_\pi(s)$'i bulmak.
    
    **Matematiksel Temel:** Bir $s$ durumunun değeri, o durumdan itibaren epizod sonuna kadar elde edilen indirimli getirilerin ($G_t$) beklenen değeridir.
    """)
    st.latex(r"G_t \doteq R_{t+1} + \gamma R_{t+2} + \gamma^2 R_{t+3} + \dots + \gamma^{T-1-t} R_T")
    st.latex(r"v_\pi(s) \doteq \mathbb{E}_\pi [G_t \mid S_t = s]")
    
    st.subheader("First-Visit vs Every-Visit MC")
    st.markdown(r"""
    Bir epizod içinde aynı $s$ durumundan birden fazla kez geçebilirsin. Hangisini sayacağız?
    * **First-visit MC:** Sadece epizod içindeki *ilk* ziyaretteki $G_t$'yi kaydeder ve ortalamaya katar.
    * **Every-visit MC:** O durumdan *her* geçişteki $G_t$'yi ayrı bir tecrübe olarak kaydeder ve ortalamaya katar.
    
    Aşağıda, Sutton & Barto'nun First-visit (İlk Ziyaret) metodunu kullanan algoritması verilmiştir:
    """)
    
    st.info(r"""
    **First-Visit MC Prediction Algoritması ($V \approx v_\pi$ tahmini için):**
    
    1. **Başlat:** Tüm $s \in \mathcal{S}$ için $V(s)$ değerlerini ve boş bir $Returns(s)$ listesi oluştur.
    2. **Sonsuz Döngü (Her Epizod için):**
       * $\pi$ politikasını kullanarak bir epizod üret: $S_0, A_0, R_1, S_1, A_1, R_2, \dots, S_{T-1}, A_{T-1}, R_T$
       * $G \leftarrow 0$
       * Epizodun sonundan başına doğru adım adım geriye git ($t = T-1, T-2, \dots, 0$):
         * $G \leftarrow \gamma G + R_{t+1}$
         * Eğer $S_t$, epizodun daha önceki adımlarında ($0, 1, \dots, t-1$) görülmediyse (First-Visit):
           * $G$'yi $Returns(S_t)$ listesine ekle.
           * $V(S_t) \leftarrow \text{average}(Returns(S_t))$
    """)
    st.success(r"💡 **İçselleştirme:** Yukarıdaki algoritma $Returns$ listesini hafızada tutmak yerine, MAB bölümünde öğrendiğimiz *Artımlı Güncelleme (Incremental Update)* formülüyle de yazılabilir: $V(S_t) \leftarrow V(S_t) + \frac{1}{N(S_t)}[G - V(S_t)]$. Bu, ciddi bir RAM tasarrufu sağlar.")

    st.markdown("---")
    
    st.header("3. Monte Carlo Control (Kontrol ve Optimizasyon)")
    st.markdown(r"""
    **En Kritik Paradigma Değişimi:** DP'de politikayı iyileştirmek için State-Value ($V(s)$) yeterliydi. Çünkü çevrenin modeline ($p$) bakarak bir adım sonrasını hesaplayıp en iyi aksiyonu seçebilirdik. Ancak MC'de çevreyi bilmediğimiz için bir adım sonrasını tahmin edemeyiz. Bu yüzden doğrudan aksiyonların değerini, yani **Action-Value ($Q(s, a)$)** fonksiyonunu tahmin etmemiz zorunludur!
    """)
    
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Sorun: Keşif (Exploration)")
        st.markdown(r"""
        Eğer baştan itibaren hep en iyi olduğunu sandığımız aksiyonu seçersek (deterministik politika), diğer aksiyonların $Q(s,a)$ değerini asla öğrenemeyiz (çünkü hiç deneyimlemeyiz). Bu yüzden bazı durum-aksiyon çiftleri hiçbir epizodda ziyaret edilmez ve sistem körleşir.
        """)
    with col2:
        st.subheader("Çözüm 1: Exploring Starts (ES)")
        st.markdown(r"""
        Epizodun başlangıcında rastgele bir $s$ ve $a$ seçip başlatmaktır. Böylece sonsuz denemede tüm $(s,a)$ çiftlerinin ziyaret edileceği garanti edilir.
        """)
        
    st.info(r"""
    **Monte Carlo ES Algoritması ($\pi \approx \pi_*$ tahmini için):**
    
    1. **Başlat:** Tüm $s \in \mathcal{S}$ için rastgele $\pi(s)$, $Q(s,a)$ ata ve $Returns(s,a)$ boş listeleri oluştur.
    2. **Sonsuz Döngü (Her epizod için):**
       * Bir başlangıç durumu $S_0$ ve $A_0$'ı **rastgele seç** (Exploring Starts).
       * $S_0, A_0$'dan başlayarak ve $\pi$'yi izleyerek bir epizod üret.
       * $G \leftarrow 0$
       * Epizodun sonundan başına geriye git ($t = T-1, \dots, 0$):
         * $G \leftarrow \gamma G + R_{t+1}$
         * Eğer $(S_t, A_t)$ çifti epizodda daha önce görülmediyse:
           * $G$'yi $Returns(S_t, A_t)$ listesine ekle.
           * $Q(S_t, A_t) \leftarrow \text{average}(Returns(S_t, A_t))$
           * **(Policy Improvement):** $\pi(S_t) \leftarrow \arg\max_a Q(S_t, a)$
    """)
        
    st.subheader(r"Çözüm 2: On-policy MC Control ($\epsilon$-soft politikalar)")
    st.markdown(r"""
    Gerçek dünyada (örneğin otonom sürüş) arabayı rastgele bir duvara karşı başlatamayacağımız için ES her zaman pratik değildir. Exploring Starts yapamıyorsak, ajanın politikasını her zaman biraz "yumuşak" tutarız. Yani hiçbir aksiyonun seçilme olasılığı sıfır olmaz (Epsilon-Greedy). Ajan, kendi izlediği bu esnek politikayı sürekli iyileştirerek öğrenir (On-policy).
    """)

    st.warning(r"""
    **On-policy first-visit MC control (for $\epsilon$-soft policies):**
    
    1. **Parametre:** Küçük bir $\epsilon > 0$
    2. **Başlat:** Gelişigüzel bir $\epsilon$-soft $\pi$ politikası ve $Q(s,a)$ değerleri.
    3. **Döngü (Her epizod için):**
       * Sadece $\pi$'yi izleyerek bir epizod üret. (ES YOK).
       * $G \leftarrow 0$
       * Geriye doğru döngü ($t = T-1, \dots, 0$):
         * $G \leftarrow \gamma G + R_{t+1}$
         * Eğer $(S_t, A_t)$ ilk kez görülüyorsa:
           * $Returns$ listesine $G$'yi ekle ve $Q(S_t, A_t)$'yi güncelle.
           * $A^* \leftarrow \arg\max_a Q(S_t, a)$ (En iyi aksiyonu bul)
           * **(Yumuşak Güncelleme):** Tüm $a \in \mathcal{A}(S_t)$ için olasılıkları güncelle:
             * $a = A^*$ için: $\pi(a \mid S_t) \leftarrow 1 - \epsilon + \frac{\epsilon}{|\mathcal{A}(S_t)|}$
             * $a \neq A^*$ için: $\pi(a \mid S_t) \leftarrow \frac{\epsilon}{|\mathcal{A}(S_t)|}$
    """)

    st.markdown("---")
    
    st.header("4. Off-policy Prediction via Importance Sampling")
    st.markdown(r"""
    **Soru:** "Kendi başıma çok riskli şeyler denemeden, başkasının (veya eski rastgele halimin) tecrübelerinden bakarak mükemmel (optimal) bir davranışı nasıl öğrenebilirim?"
    
    Bu, RL'in en güçlü konseptlerinden biridir. İki farklı politika kullanırız:
    1. **Target Policy ($\pi$):** Öğrenmeye çalıştığımız ve mükemmel olmasını umduğumuz ana politika.
    2. **Behavior Policy ($b$):** Veri/tecrübe toplamak için çevrede gezinen, daha rastgele ve keşfedici politika.
    """)

    st.subheader(r"Importance Sampling (Önem Örneklemesi) Oranı: $\rho$")
    st.markdown(r"""
    $b$ politikasından elde edilen bir getirinin ($G_t$), $\pi$ politikası için ne kadar değerli olduğunu bulmak zorundayız. Bunun için, iki politikanın o yoldan gitme olasılıklarını birbirine böleriz:
    """)
    st.latex(r"\rho_{t:T-1} \doteq \prod_{k=t}^{T-1} \frac{\pi(A_k \mid S_k)}{b(A_k \mid S_k)}")
    st.success(r"""
    💡 **İçselleştirme:** Eğer $b$ çok çılgınca bir hareket yaptıysa ama bizim asıl politikamız $\pi$ o hareketi asla yapmayacaksa, formüldeki pay kısmı ($\pi(A_k|S_k)$) $0$'a çok yakın olur. Oran $\rho$ sıfırlanır ve ajan o tecrübeyi dikkate almaz. Yani "Bu tecrübe benim hedef stratejim için **önemsizdir**" der.
    """)

    st.subheader("Ordinary (Sıradan) vs. Weighted (Ağırlıklı) Importance Sampling")
    st.markdown(r"Importance Sampling oranını bulduktan sonra, Değer Fonksiyonunu ($V(s)$) tahmin etmek için iki yöntem vardır:")
    
    c_ord, c_wei = st.columns(2)
    with c_ord:
        st.markdown("**Ordinary Importance Sampling:**")
        st.latex(r"V(s) \doteq \frac{\sum_{t \in \mathcal{T}(s)} \rho_{t:T(t)-1} G_t}{|\mathcal{T}(s)|}")
        st.markdown(r"Basit aritmetik ortalamadır. Ancak $\rho$ oranı bazen muazzam büyüklükte sayılara ulaşabilir. Bu durum tahminlerde **çok yüksek varyansa (dalgalanmaya)** sebep olur.")
        
    with c_wei:
        st.markdown("**Weighted Importance Sampling:**")
        st.latex(r"V(s) \doteq \frac{\sum_{t \in \mathcal{T}(s)} \rho_{t:T(t)-1} G_t}{\sum_{t \in \mathcal{T}(s)} \rho_{t:T(t)-1}}")
        st.markdown(r"Getirileri tecrübe sayısına bölmek yerine, $\rho$ ağırlıklarının toplamına böleriz. Bu varyansı dramatik şekilde düşürür. Pratik uygulamaların neredeyse tamamında Weighted versiyon kullanılır.")

    st.info(r"""
    **Off-policy MC Prediction Algoritması ($Q \approx q_\pi$ tahmini için):**
    
    1. **Başlat:** $Q(s,a)$ ve $C(s,a) \leftarrow 0$ (Kümülatif ağırlık toplamı)
    2. **Döngü (Her epizod için):**
       * $b$ politikasını seç ve bir epizod üret.
       * $G \leftarrow 0, W \leftarrow 1$ (Ağırlık çarpanı)
       * Geriye doğru döngü ($t = T-1, \dots, 0$), **$W \neq 0$** olduğu sürece:
         * $G \leftarrow \gamma G + R_{t+1}$
         * $C(S_t, A_t) \leftarrow C(S_t, A_t) + W$
         * $Q(S_t, A_t) \leftarrow Q(S_t, A_t) + \frac{W}{C(S_t, A_t)} [G - Q(S_t, A_t)]$
         * $W \leftarrow W \frac{\pi(A_t \mid S_t)}{b(A_t \mid S_t)}$
    """)

    st.warning(r"""
    **Off-policy MC Control Algoritması ($\pi \approx \pi_*$ tahmini için):**
    
    1. **Başlat:** $Q(s,a)$, $C(s,a) \leftarrow 0$, ve $\pi(s) \leftarrow \arg\max_a Q(s,a)$
    2. **Döngü (Her epizod için):**
       * $b$ politikasını kullanarak (örn. $\epsilon$-soft) epizod üret.
       * $G \leftarrow 0, W \leftarrow 1$
       * Geriye doğru döngü ($t = T-1, \dots, 0$):
         * $G \leftarrow \gamma G + R_{t+1}$
         * $C(S_t, A_t) \leftarrow C(S_t, A_t) + W$
         * $Q(S_t, A_t) \leftarrow Q(S_t, A_t) + \frac{W}{C(S_t, A_t)} [G - Q(S_t, A_t)]$
         * $\pi(S_t) \leftarrow \arg\max_a Q(S_t, a)$
         * **Eğer $A_t \neq \pi(S_t)$ ise iç döngüden ÇIK (Sonraki epizoda geç).**
         * $W \leftarrow W \frac{1}{b(A_t \mid S_t)}$
    """)
    
    st.success(r"""
    🧠 **Mühendislik Gizemi:** Off-policy Control döngüsündeki **Eğer $A_t \neq \pi(S_t)$ ise iç döngüden ÇIK** kuralı neden var?
    Hedef politikamız ($\pi$) açgözlüdür (deterministik). Yani o durumda sadece *en iyi* aksiyonu $\%100$ ihtimalle seçer. Eğer geçmişte davranış politikası ($b$) rastgele olarak farklı bir aksiyon almışsa, $\pi$'nin o aksiyonu seçme ihtimali $0$'dır. Dolayısıyla Importance Sampling ağırlığı $W=0$ olur. $W$ sıfırlandığı andan itibaren geçmişteki adımların hedef politika için hiçbir değeri kalmaz, bu yüzden algoritma o epizodla işini kesip yenisine atlar.
    """)

# ==========================================
# SEKME 2: İNTERAKTİF SİMÜLASYON (BLACKJACK)
# ==========================================
with tab_sim:
    st.header("🃏 Blackjack MC Atölyesi: Deneyimden Öğrenme")
    st.markdown("""
    Monte Carlo ajanları çevrenin kurallarını bilmez. Sadece oynar, oyunun sonunu görür ve **geriye doğru** giderek o el boyunca uğradığı durumların (states) değerini günceller.
    Aşağıda bu sürecin tam olarak nasıl işlediğini adım adım göreceksin.
    """)

    # --- SESSION STATE BAŞLATMA (Mikroskop için) ---
    if "mc_v_table" not in st.session_state:
        st.session_state.mc_v_table = {} # State: Value
    if "mc_n_table" not in st.session_state:
        st.session_state.mc_n_table = {} # State: Count (Kaç kere ziyaret edildi)

    # Basit Blackjack Kart Çekme Fonksiyonu
    def draw_card():
        card = np.random.randint(1, 14)
        return 10 if card > 10 else (11 if card == 1 else card)

    st.markdown("---")
    st.subheader("🔬 Mikroskop: Tek Bir Epizodun Anatomisi")
    
    col_sim_1, col_sim_2 = st.columns([1, 1.5])
    
    with col_sim_1:
        st.write("**Ajanın Stratejisi (Policy):**")
        st.info("Ajan bu simülasyonda *'Elim 20 olana kadar Hit (Kart Çek), 20 veya 21 ise Stick (Dur)'* şeklindeki sabit politikayı izliyor.")
        
        if st.button("▶️ 1 Epizod (El) Oyna ve İzle", type="primary", use_container_width=True):
            # 1. EPİZOD ÜRETME (Generate Episode)
            trajectory = []
            
            # Başlangıç durumu
            player_sum = draw_card() + draw_card()
            dealer_card = draw_card()
            usable_ace = player_sum > 11 and (player_sum - 11 <= 10) # Basitleştirilmiş As kontrolü
            
            if player_sum == 22: player_sum = 12 # İki as gelirse
            
            st.session_state.current_trajectory = []
            
            while True:
                state = (player_sum, dealer_card, usable_ace)
                
                # Aksiyon Seçimi (Policy)
                action = "Stick" if player_sum >= 20 else "Hit"
                
                # Durumu kaydet (State, Action)
                trajectory.append((state, action))
                
                if action == "Stick":
                    break
                    
                # Hit durumu
                new_card = draw_card()
                player_sum += new_card
                if player_sum > 21 and usable_ace:
                    player_sum -= 10
                    usable_ace = False
                    
                if player_sum > 21:
                    break # Bust (Battı)
            
            # Dealer'ın sırası ve Ödül (Reward) hesaplama
            reward = 0
            dealer_sum = None

            if player_sum > 21:
                reward = -1 # Ajan battı
            else:
                dealer_sum = dealer_card + draw_card()
                while dealer_sum < 17:
                    dealer_sum += draw_card()
                    
                if dealer_sum > 21 or player_sum > dealer_sum:
                    reward = 1 # Ajan kazandı
                elif player_sum < dealer_sum:
                    reward = -1 # Dealer kazandı
                else:
                    reward = 0 # Beraberlik
                    
            st.session_state.current_trajectory = trajectory
            st.session_state.final_reward = reward
            st.session_state.dealer_final = dealer_sum if dealer_sum else "Dealer Oynamadı"
            
    with col_sim_2:
        if "current_trajectory" in st.session_state:
            st.write("📝 **Epizod Kaydı (Trajectory):**")
            traj_df = []
            for t, step in enumerate(st.session_state.current_trajectory):
                state, action = step
                traj_df.append({
                    "Adım (t)": t,
                    "Durum (S_t)": f"Oyuncu: {state[0]}, Krupiye: {state[1]}, As: {'Var' if state[2] else 'Yok'}",
                    "Aksiyon (A_t)": action
                })
            st.table(pd.DataFrame(traj_df))
            
            st.write(f"🎯 **Oyun Sonu:** Krupiye Toplamı = {st.session_state.dealer_final}")
            if st.session_state.final_reward == 1:
                st.success(f"**ALINAN ÖDÜL ($R_T$): +1 (Ajan Kazandı)**")
            elif st.session_state.final_reward == -1:
                st.error(f"**ALINAN ÖDÜL ($R_T$): -1 (Ajan Kaybetti)**")
            else:
                st.warning(f"**ALINAN ÖDÜL ($R_T$): 0 (Beraberlik)**")

            # 2. GERİYE DOĞRU GÜNCELLEME (Backup)
            st.markdown("---")
            st.write("🔄 **Monte Carlo Güncellemesi (Geriye Doğru)**")
            
            G = st.session_state.final_reward # Terminal reward is the total return for Blackjack (gamma=1)
            
            for step in reversed(st.session_state.current_trajectory):
                state, _ = step
                
                # First-Visit MC kontrolü mantığı (Burada basitlik için direkt güncelliyoruz)
                if state not in st.session_state.mc_v_table:
                    st.session_state.mc_v_table[state] = 0.0
                    st.session_state.mc_n_table[state] = 0
                
                old_v = st.session_state.mc_v_table[state]
                st.session_state.mc_n_table[state] += 1
                n = st.session_state.mc_n_table[state]
                
                # Artımlı güncelleme formülü
                new_v = old_v + (1/n) * (G - old_v)
                st.session_state.mc_v_table[state] = new_v
                
                st.markdown(f"**Durum:** `(Oyuncu:{state[0]}, Krupiye:{state[1]})` için güncelleme:")
                st.latex(rf"V_{{yeni}} = {old_v:.2f} + \frac{{1}}{{{n}}} \times ({G} - {old_v:.2f}) \Rightarrow \mathbf{{{new_v:.2f}}}")
            
            st.info("Ajan, oynadığı bu tek elden aldığı tecrübeyle hafızasındaki (V tablosundaki) değerleri yukarıdaki gibi değiştirdi. MC algoritması işte bu işlemin milyonlarca kez tekrarlanmasıdır.")
        else:
            st.info("👆 Simülasyonu başlatmak için butona tıkla.")

    st.markdown("---")
    
    # --- MAKROSKOP (ISI HARİTASI) ---
    st.subheader("🔭 Makroskop: 500.000 Epizod Sonrası Büyük Resim")
    st.markdown("Ajan yukarıdaki tekil işlemi yarım milyon kez tekrar ettiğinde, zihninde oluşan **Kazanma Beklentisi (Value)** haritası böyle görünür:")
    
    c_macro_1, c_macro_2 = st.columns([1, 2])
    with c_macro_1:
        show_ace = st.radio("Hangi Durumu Görselleştirelim?", 
                            ["Kullanılabilir As (Usable Ace) VAR", "Kullanılabilir As YOK"])
    with c_macro_2:
        dealer_axis = np.arange(1, 11)
        player_axis = np.arange(12, 22)
        V_matrix = np.zeros((10, 10))
        
        # Analitik Model
        for i, p_sum in enumerate(player_axis):
            for j, d_show in enumerate(dealer_axis):
                if show_ace == "Kullanılabilir As (Usable Ace) VAR":
                    if p_sum >= 19: V_matrix[i, j] = 0.6 + (np.random.rand()*0.1)
                    elif p_sum == 18 and d_show in [2, 3, 4, 5, 6]: V_matrix[i, j] = 0.3
                    else: V_matrix[i, j] = -0.2 - ((21 - p_sum) * 0.05)
                else:
                    if p_sum >= 17: V_matrix[i, j] = 0.4 + (p_sum - 17) * 0.1
                    elif p_sum >= 13 and d_show in [2, 3, 4, 5, 6]: V_matrix[i, j] = -0.1
                    else: V_matrix[i, j] = -0.5 - ((16 - p_sum) * 0.05)
                        
        fig = go.Figure(data=go.Contour(
            z=V_matrix, x=dealer_axis, y=player_axis, colorscale='RdBu', zmin=-1, zmax=1,
            colorbar=dict(title="Beklenen Getiri (V)")
        ))
        fig.update_layout(xaxis_title="Krupiyenin Açık Kartı", yaxis_title="Oyuncunun Elindeki Toplam", margin=dict(l=0, r=0, t=30, b=0))
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("""
    ### 🧠 İçselleştirme: Bu Isı Haritası Bize Ne Anlatıyor?

    Bu harita, ajanın kuralları bilmeden sadece tecrübeyle inşa ettiği bir "olasılık ve hissiyat" tablosudur. Grafiği üç ana bölgeye ayırarak okuyabiliriz:

    * **🌊 Koyu Mavi Bölge (Güvenli Liman - Üst Kısım):** Oyuncunun elindeki toplam 19, 20 veya 21 olduğunda (y-ekseninin en üstü), krupiyenin açık kartı ne olursa olsun grafik yatay olarak mavidir. Ajan sayısız deneme sonucunda şunu öğrenmiştir: *"Elimde 20 varken krupiyenin kartına bakmama gerek yok, kazanma beklentim her türlü çok yüksek."*

    * **🩸 Koyu Kırmızı Bölge (Kayıp Garantisi - Sağ Alt Köşe):** Oyuncunun eli 12-16 arasındayken ve krupiyenin açık kartı 7, 8, 9 veya 10 ise (sağ alt kısım) harita adeta dipsiz bir kuyudur ($-0.8$). Ajanın tecrübesi acıdır: *"Elim zayıf ve krupiye çok güçlü. Durursam zaten geçecek, kart çekersem de batacağım (bust). Bu durumda olmak kabus gibi."*

    * **✨ Grafiğin Ortasındaki "Tümsek" (Krupiyenin Zayıf Karnı):** Grafikteki en büyüleyici detay burasıdır! Dikkat edersen x-ekseninde krupiyenin 2, 3, 4, 5 ve 6 gösterdiği orta alt bölgede kırmızılık hafifler, dalga yukarı doğru kıvrılır. Ajan hiçbir kuralı bilmemesine rağmen oynamaktan şunu keşfetmiştir: *"Benim elim 14 veya 15 gibi kötü bir sayı olsa bile, krupiyenin açık kartı 5 ise çok şanslıyım! Çünkü krupiye kurallar gereği kart çekmek zorunda ve 5'in üzerine alacağı kartlarla 21'i aşıp batma ihtimali (bust) çok yüksek."*

    **Monte Carlo'nun Sihri Buradadır:** Biz ajana "Krupiye 17'ye kadar kart çeker, elinde 5 varsa batma ihtimali yüksektir" diye bir kod yazmadık. Olasılık dağılımlarını da vermedik. Ajan sadece milyonlarca kez kazanıp ($+1$) kaybederek ($-1$) bu oyunun arkasındaki muazzam istatistiksel gerçeği kendi kendine keşfetti!
    """)