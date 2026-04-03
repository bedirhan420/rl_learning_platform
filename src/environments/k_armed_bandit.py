import numpy as np
from src.core.base_env import BaseEnvironment

class KArmedBanditEnv(BaseEnvironment):
    def __init__(self, k: int = 10):
        self.k = k
        self.q_true = None
        self.optimal_action = None
        self.reset()
        
    def reset(self):
        # Her kol için gerçek (ama ajandan gizli) q*(a) değerlerini belirle
        # N(0, 1) dağılımından k adet değer çekiyoruz
        self.q_true = np.random.randn(self.k)
        
        # En yüksek q_true değerine sahip indeks, optimal aksiyondur
        self.optimal_action = np.argmax(self.q_true)
        
    def step(self, action: int):
        # Seçilen kolun gerçek q değerini mean (ortalama) kabul eden, 
        # standart sapması 1 olan bir normal dağılımdan ödül üret
        reward = np.random.randn() + self.q_true[action]
        
        is_optimal = (action == self.optimal_action)
        return reward, is_optimal

    def get_optimal_reward(self) -> float:
        """Görselleştirme grafiğine 'Tavan Çizgisi' çekmek için kullanılır."""
        return np.max(self.q_true)