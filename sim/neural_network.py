import numpy as np


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -500, 500)))


class RedeNeuralCarrinho:
    """8 entradas (7 sensores + velocidade) -> 14 ocultos -> 2 saídas (volante, acelerador).

    Não há treino por gradiente: os pesos só mudam por cópia, crossover e mutação.
    """

    def __init__(self):
        self.W1 = np.random.randn(8, 14) * 0.5
        self.b1 = np.zeros(14)
        self.W2 = np.random.randn(14, 2) * 0.5
        self.b2 = np.zeros(2)

    def ativacoes(self, sensores):
        """Camada oculta e saída cruas, usadas pelo painel que desenha a rede."""
        oculta = _sigmoid(sensores @ self.W1 + self.b1)
        saida = _sigmoid(oculta @ self.W2 + self.b2)
        return oculta, saida

    @staticmethod
    def forward_batch(redes, sensores):
        """Decide a ação de N carros de uma vez. sensores: (N, 8). Retorna (N, 2)."""
        W1 = np.stack([r.W1 for r in redes])
        b1 = np.stack([r.b1 for r in redes])
        W2 = np.stack([r.W2 for r in redes])
        b2 = np.stack([r.b2 for r in redes])

        oculta = _sigmoid(np.einsum('ni,nij->nj', sensores, W1) + b1)
        saida = _sigmoid(np.einsum('ni,nij->nj', oculta, W2) + b2)

        acoes = np.empty((len(redes), 2), dtype=np.float64)
        acoes[:, 0] = (saida[:, 0] - 0.5) * 2.0  # volante: -1 esquerda, +1 direita
        acoes[:, 1] = saida[:, 1]  # acelerador: acima de 0,5 acelera, abaixo freia
        return acoes

    def mutar(self, taxa=0.1):
        for attr in ('W1', 'b1', 'W2', 'b2'):
            mat = getattr(self, attr)
            setattr(self, attr, mat + np.random.randn(*mat.shape) * taxa)

    def crossover(self, outro):
        """Crossover uniforme: cada peso vem de um dos dois pais, sorteado."""
        for attr in ('W1', 'b1', 'W2', 'b2'):
            a = getattr(self, attr)
            b = getattr(outro, attr)
            mask = np.random.rand(*a.shape) > 0.5
            setattr(self, attr, np.where(mask, a, b))

    def para_vetor(self):
        """Todos os 156 pesos num vetor só, na ordem W1, b1, W2, b2."""
        return np.concatenate([self.W1.ravel(), self.b1, self.W2.ravel(), self.b2])

    @classmethod
    def de_vetor(cls, v):
        rede = cls.__new__(cls)
        rede.W1 = v[:112].reshape(8, 14).copy()
        rede.b1 = v[112:126].copy()
        rede.W2 = v[126:154].reshape(14, 2).copy()
        rede.b2 = v[154:156].copy()
        return rede

    def copiar_de(self, outra_rede):
        self.W1 = outra_rede.W1.copy()
        self.b1 = outra_rede.b1.copy()
        self.W2 = outra_rede.W2.copy()
        self.b2 = outra_rede.b2.copy()
