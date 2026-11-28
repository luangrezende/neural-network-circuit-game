"""Quatro maneiras de escolher a próxima geração de redes. Todas usam a mesma pista, o mesmo carro e a
mesma nota; só muda como as notas de uma geração viram os pesos da seguinte.

Em ordem do mais ingênuo ao mais elaborado:

  aleatorio  Busca aleatória: sorteia redes novas toda geração e guarda a melhor já vista. Não aprende
             nada; serve de régua para os outros.
  subida     Subida de encosta: um campeão e 79 cópias dele com ruído. A melhor vira o novo campeão.
  genetico   Algoritmo genético: os 10 melhores sobrevivem e geram filhos por cruzamento e mutação.
  es         Estratégia evolutiva: uma rede central e 79 variações dela com ruído. O novo centro é a
             média ponderada das 10 melhores, então anda na direção que melhorou a nota (uma
             estimativa do gradiente, sem backpropagation).

Cada algoritmo devolve, para cada rede, uma origem (tipo, índices dos pais) que a interface usa para
colorir os carros, e um dicionário curto descrevendo o que fez, para o painel e o resumo da geração.
"""

import numpy as np

from .neural_network import RedeNeuralCarrinho

# Tipos de origem. A interface tem uma cor para cada um (cores_origem no config.json).
SOBREVIVENTE = 'sobrevivente'
MUTADO = 'mutado'
CRUZADO = 'cruzado'
ALEATORIO = 'aleatorio'
CAMPEAO = 'campeao'
CENTRO = 'centro'
RUIDO = 'ruido'


def _copia(rede):
    nova = RedeNeuralCarrinho()
    nova.copiar_de(rede)
    return nova


class BuscaAleatoria:
    chave = 'aleatorio'
    titulo = 'Random search'
    resumo = ['Every generation is brand new random networks.',
              'Only the best one ever found is kept.',
              'No learning: this is the baseline.']
    legenda = [(CAMPEAO, 'best so far'), (ALEATORIO, 'new random')]

    def __init__(self):
        self.recorde = None
        self.recorde_nota = -np.inf

    def populacao_inicial(self, n):
        return [RedeNeuralCarrinho() for _ in range(n)], [(ALEATORIO, ())] * n

    def proxima_geracao(self, sim, fitness):
        i = int(np.argmax(fitness))
        if fitness[i] > self.recorde_nota:
            self.recorde_nota = float(fitness[i])
            self.recorde = _copia(sim.cerebros[i])
        n = sim.populacao_size
        redes = [_copia(self.recorde)] + [RedeNeuralCarrinho() for _ in range(n - 1)]
        origens = [(CAMPEAO, (i,))] + [(ALEATORIO, ())] * (n - 1)
        return redes, origens, {'modo': 'random', 'detalhe': 'kept 1 record, drew 79 new'}


class SubidaEncosta:
    chave = 'subida'
    titulo = 'Hill climbing'
    resumo = ['One champion. Everyone else is a copy of it',
              'with random noise on the weights.',
              'The best car becomes the next champion.']
    legenda = [(CAMPEAO, 'champion'), (MUTADO, 'noisy copy')]

    SIGMA = 0.25
    SIGMA_EMPACADO = 0.5

    def populacao_inicial(self, n):
        return [RedeNeuralCarrinho() for _ in range(n)], [(ALEATORIO, ())] * n

    def proxima_geracao(self, sim, fitness):
        i = int(np.argmax(fitness))
        campeao = sim.cerebros[i]
        sigma = self.SIGMA_EMPACADO if sim.gens_sem_melhora >= 15 else self.SIGMA
        redes = [_copia(campeao)]
        for _ in range(sim.populacao_size - 1):
            filho = _copia(campeao)
            filho.mutar(sigma)
            redes.append(filho)
        origens = [(CAMPEAO, (i,))] + [(MUTADO, (i,))] * (sim.populacao_size - 1)
        modo = 'shake' if sigma == self.SIGMA_EMPACADO else 'climb'
        return redes, origens, {'taxa': sigma, 'modo': modo, 'detalhe': f'champion = car #{i + 1}'}


class AlgoritmoGenetico:
    chave = 'genetico'
    titulo = 'Genetic algorithm'
    resumo = ['The 10 best survive unchanged. 60 children',
              'copy or mix two of them, with mutation.',
              '10 random newcomers keep diversity.']
    legenda = [(SOBREVIVENTE, 'survivor'), (MUTADO, 'mutated child'),
               (CRUZADO, 'crossover child'), (ALEATORIO, 'random newcomer')]

    def populacao_inicial(self, n):
        return [RedeNeuralCarrinho() for _ in range(n)], [(ALEATORIO, ())] * n

    @staticmethod
    def parametros(sim):
        """(taxa, n_aleatorios, top_n, modo): explora no começo, refina depois e sacode se empacar."""
        from .track import CONFIG
        stag = sim.gens_sem_melhora
        cfg = CONFIG['simulacao']
        top_n = cfg['top_sobreviventes']
        n_pad = cfg['novos_aleatorios_por_geracao']

        if stag >= 60:
            return 0.50, 15, 8, 'CRITICAL'
        if stag >= 30:
            return 0.38, min(12, sim.populacao_size // 4), 6, 'plateau'
        if stag >= 15:
            return 0.28, n_pad, top_n, 'shake'
        if sim.geracao < 10:
            return 0.40, n_pad, top_n, 'explore'
        if sim.geracao < 30:
            return 0.28, n_pad, top_n, 'normal'
        return 0.18, n_pad, top_n, 'fine'

    def proxima_geracao(self, sim, fitness):
        taxa, n_rand, top_n, modo = self.parametros(sim)
        melhores = np.argsort(fitness)[::-1][:top_n]
        redes, origens = self._montar(sim.cerebros, melhores, taxa, n_rand, sim.populacao_size)
        return redes, origens, {'taxa': taxa, 'modo': modo,
                                'detalhe': f'top {len(melhores)} kept, {n_rand} random'}

    @staticmethod
    def _montar(cerebros, melhores, taxa, n_rand, total):
        # O construtor da rede sorteia pesos mesmo quando eles vão ser sobrescritos em seguida. Fica
        # assim para que a mesma semente produza exatamente o mesmo treino da v1.
        novos, origens = [], []
        n_pais = max(2, len(melhores))

        for idx in melhores:
            novos.append(_copia(cerebros[idx]))
            origens.append((SOBREVIVENTE, (int(idx),)))

        for _ in range(n_rand):
            novos.append(RedeNeuralCarrinho())
            origens.append((ALEATORIO, ()))

        while len(novos) < total:
            pai = melhores[np.random.randint(0, min(n_pais, len(melhores)))]
            filho = _copia(cerebros[pai])
            origem = (MUTADO, (int(pai),))

            if np.random.rand() < 0.5 and len(melhores) >= 2:
                outro = melhores[np.random.randint(0, min(n_pais, len(melhores)))]
                while outro == pai and len(melhores) > 1:
                    outro = melhores[np.random.randint(0, min(n_pais, len(melhores)))]
                filho.crossover(cerebros[outro])
                origem = (CRUZADO, (int(pai), int(outro)))

            filho.mutar(taxa)
            novos.append(filho)
            origens.append(origem)

        return novos, origens


class EstrategiaEvolutiva:
    chave = 'es'
    titulo = 'Evolution strategy'
    resumo = ['One center network; the others are the center',
              'plus random noise. The new center is the',
              'weighted average of the 10 best.']
    legenda = [(CENTRO, 'center'), (RUIDO, 'center + noise')]

    SIGMA = 0.3  # tamanho do ruído
    SIGMA_EMPACADO = 0.6
    MU = 10  # quantos dos melhores entram na média

    def __init__(self):
        self.centro = None
        # Pesos da média: o 1º colocado pesa mais, o último quase nada (como no CMA-ES)
        w = np.log(self.MU + 0.5) - np.log(np.arange(1, self.MU + 1))
        self.pesos = w / w.sum()

    def populacao_inicial(self, n):
        # Uma rede central sorteada costuma só frear: os 80 carros ficam parados com a mesma nota e
        # não há para onde andar. Por isso a 1ª geração é aleatória e o centro parte da melhor.
        return [RedeNeuralCarrinho() for _ in range(n)], [(ALEATORIO, ())] * n

    def proxima_geracao(self, sim, fitness):
        vetores = np.array([r.para_vetor() for r in sim.cerebros])
        if self.centro is None:
            i = int(np.argmax(fitness))
            self.centro = vetores[i]
            detalhe = f'center = car #{i + 1}'
        else:
            melhores = np.argsort(fitness, kind='stable')[::-1][:self.MU]
            novo = self.pesos @ vetores[melhores]
            detalhe = f'center = average of top {self.MU}, moved {np.linalg.norm(novo - self.centro):.2f}'
            self.centro = novo

        sigma = self.SIGMA_EMPACADO if sim.gens_sem_melhora >= 15 else self.SIGMA
        n = sim.populacao_size
        redes = [RedeNeuralCarrinho.de_vetor(self.centro)]
        redes += [RedeNeuralCarrinho.de_vetor(self.centro + sigma * np.random.randn(len(self.centro)))
                  for _ in range(n - 1)]
        origens = [(CENTRO, ())] + [(RUIDO, (0,))] * (n - 1)
        return redes, origens, {'taxa': sigma, 'modo': 'shake' if sigma == self.SIGMA_EMPACADO else 'step',
                                'detalhe': detalhe}


ALGORITMOS = {a.chave: a for a in (BuscaAleatoria, SubidaEncosta, AlgoritmoGenetico, EstrategiaEvolutiva)}
ORDEM = ['aleatorio', 'subida', 'genetico', 'es']  # teclas 1 a 4
