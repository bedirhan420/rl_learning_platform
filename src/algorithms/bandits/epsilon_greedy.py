import numpy as np
from src.core.base_agent import BaseAgent

class EpsilonGreedyAgent(BaseAgent):
    def __init__(self, k: int, epsilon: float):
        self.k = k
        self.epsilon = epsilon
        
        # Q-tablosu: Her aksiyon için tahmini değerler (Başlangıçta hepsi 0)
        self.q_estimates = np.zeros(k)
        
        # N-tablosu: Her aksiyonun kaç kere seçildiğini tutar (Ortalama hesabı için)
        self.action_counts = np.zeros(k)
        
    def select_action(self) -> int:
        """Keşif (Exploration) vs Sömürü (Exploitation) dengesi."""
        
        # 0 ile 1 arasında rastgele bir sayı üret
        if np.random.rand() < self.epsilon:
            # EXPLORATION: Rastgele bir kol seç (Keşif yap)
            return np.random.randint(self.k)
        else:
            # EXPLOITATION: Şu anki en iyi tahmine (max Q) sahip kolu seç (Sömür)
            # Eğer birden fazla max değer varsa (örneğin başlangıçta hepsi 0 iken), rastgele birini seç
            max_q = np.max(self.q_estimates)
            best_actions = np.where(self.q_estimates == max_q)[0]
            return np.random.choice(best_actions)
            
    def update(self, action: int, reward: float):
        """Tahmini değerleri (Q_t) artımlı formül ile güncelle."""
        self.action_counts[action] += 1
        
        # Hata terimi (Error) = Gelen Ödül - Eski Tahmin
        error = reward - self.q_estimates[action]
        
        # Adım boyu = 1 / N(a) (Böylece basit aritmetik ortalama almış oluyoruz)
        step_size = 1.0 / self.action_counts[action]
        
        # Yeni Tahmin = Eski Tahmin + (Adım Boyu * Hata)
        self.q_estimates[action] += step_size * error