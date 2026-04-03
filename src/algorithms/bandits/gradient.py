import numpy as np
from src.core.base_agent import BaseAgent

class GradientBanditAgent(BaseAgent):
    def __init__(self, k: int, alpha: float):
        self.k = k
        self.alpha = alpha  # Öğrenme oranı (Step-size)
        self.h_values = np.zeros(k)  # Tercihler (Preferences)
        self.action_probs = np.ones(k) / k  # Başlangıçta hepsi eşit olasılıklı
        self.average_reward = 0.0  # Baseline (Kıyaslama noktası)
        self.t = 0
        
    def select_action(self) -> int:
        # Softmax hesaplaması (Sayısal stabilite için max değeri çıkarıyoruz)
        exp_h = np.exp(self.h_values - np.max(self.h_values))
        self.action_probs = exp_h / np.sum(exp_h)
        
        # Olasılıklara göre rastgele seçim yap
        return np.random.choice(self.k, p=self.action_probs)
        
    def update(self, action: int, reward: float):
        self.t += 1
        
        # Baseline (Ortalama Ödül) Güncellemesi
        self.average_reward += (reward - self.average_reward) / self.t
        
        # Gradient Ascent Güncellemesi
        baseline_diff = reward - self.average_reward
        
        for a in range(self.k):
            if a == action:
                self.h_values[a] += self.alpha * baseline_diff * (1 - self.action_probs[a])
            else:
                self.h_values[a] -= self.alpha * baseline_diff * self.action_probs[a]