import numpy as np
from src.core.base_agent import BaseAgent

class UCBAgent(BaseAgent):
    def __init__(self, k: int, c: float):
        self.k = k
        self.c = c  # Keşif derecesi (Exploration parameter)
        self.q_estimates = np.zeros(k)
        self.action_counts = np.zeros(k)
        self.t = 0  # Toplam adım sayısı
        
    def select_action(self) -> int:
        self.t += 1
        
        # Eğer hiç denenmemiş kollar varsa, önce onları dene (Sıfıra bölme hatasını önler)
        unexplored = np.where(self.action_counts == 0)[0]
        if len(unexplored) > 0:
            return np.random.choice(unexplored)
        
        # UCB Formülü: Q(a) + c * sqrt(ln(t) / N(a))
        exploration_term = self.c * np.sqrt(np.log(self.t) / self.action_counts)
        ucb_values = self.q_estimates + exploration_term
        
        # En yüksek UCB değerine sahip kolu seç
        return int(np.argmax(ucb_values))
        
    def update(self, action: int, reward: float):
        self.action_counts[action] += 1
        error = reward - self.q_estimates[action]
        self.q_estimates[action] += (1.0 / self.action_counts[action]) * error