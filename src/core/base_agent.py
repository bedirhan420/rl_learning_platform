from abc import ABC, abstractmethod

class BaseAgent(ABC):
    """Tüm RL ajanları için temel sınıf."""
    
    @abstractmethod
    def select_action(self) -> int:
        """Mevcut politikaya (policy) göre bir eylem seçer."""
        pass
    
    @abstractmethod
    def update(self, action: int, reward: float):
        """Çevreden alınan ödüle göre ajanın içsel değerlerini günceller."""
        pass