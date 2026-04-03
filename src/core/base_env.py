from abc import ABC, abstractmethod

class BaseEnvironment(ABC):
    """Tüm RL ortamları için temel sınıf."""
    
    @abstractmethod
    def reset(self):
        """Ortamı başlangıç durumuna döndürür."""
        pass
    
    @abstractmethod
    def step(self, action: int):
        """
        Ajanın eylemini alır ve çevreyi bir adım ilerletir.
        Return: reward (float), is_optimal (bool)
        """
        pass