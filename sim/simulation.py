"""Loop de treino, sem nenhuma dependência de interface.

Cada geração: os 80 carros dirigem ao mesmo tempo até todos morrerem (ou um completar as voltas do objetivo),
cada um recebe uma nota e o algoritmo escolhido (sim/algorithms.py) monta a geração seguinte.
"""

import json
import os
from collections import Counter, deque

import numpy as np

from .track import (
    CONFIG, _COR, _CENTERLINE,
    CarrinhoIA, calcular_tangente_pista,
)
from .algorithms import ALGORITMOS
from .neural_network import RedeNeuralCarrinho

# O alvo de tempo de volta muda durante o treino (vira o recorde atual). Guardado aqui para
# que cada simulador novo no mesmo processo comece do valor do config.json.
_TARGET_FRAMES_INICIAL = CONFIG['recompensas']['target_frames_volta']



class SimuladorBase:

    def __init__(self, algoritmo='genetico'):
        CONFIG['recompensas']['target_frames_volta'] = _TARGET_FRAMES_INICIAL
        self.algoritmo = ALGORITMOS[algoritmo]()
        self.populacao_size = CONFIG['simulacao']['populacao']
        self.carrinhos = [CarrinhoIA(i, self.populacao_size)
                       for i in range(self.populacao_size)]
        # origens: (tipo, índices dos pais na geração anterior) de cada rede, para colorir os carros
        self.cerebros, self.origens = self.algoritmo.populacao_inicial(self.populacao_size)

        self.geracao = 0
        self.frame_atual = 0
        self.historico_melhor = []
        self.historico_media = []
        self.melhor_fitness_geral = 0
        self.record_global_volta = None
        self.record_global_volta_geracao = None
        self.vencedor = None
        self.gens_sem_melhora = 0
        self._melhor_fitness_ultimo = 0
        self._record_cl_index = 0
        self.taxa_mutacao_atual = None
        self.modo_mutacao = 'start'
        self.avg_laps_gen = 0.0
        self.parar_animacao = False

        # Distância percorrida em voltas (1.0 = uma volta) pelo melhor carro e na média
        self.historico_dist_melhor = []
        self.historico_dist_media = []
        self.primeira_volta_geracao = None
        # Caminho do melhor carro das últimas gerações e onde os carros saíram da pista
        self.trilhas = deque(maxlen=8)
        self.batidas = deque(maxlen=6000)
        self.resumo_geracao = None

    def iniciar_tentativa(self):
        for c in self.carrinhos:
            c.reset()
        self.frame_atual = 0

    def rodar_tentativa(self, max_frames=6000):
        """Roda uma geração inteira sem desenhar nada."""
        self.iniciar_tentativa()
        for _ in range(max_frames):
            if self.simular_frame():
                return

    def simular_frame(self) -> bool:
        """Avança um passo. Retorna True quando a tentativa termina."""
        cfg_sim = CONFIG['simulacao']
        rec = CONFIG['recompensas']
        pen_cfg = CONFIG['penalidades']
        cl_total = len(_CENTERLINE)
        vivos = 0

        sobreviventes_idx = []
        sobreviventes_sens = []

        for i, carrinho in enumerate(self.carrinhos):
            if not carrinho.vivo:
                continue
            if carrinho.voltas_completas >= cfg_sim['voltas_objetivo']:
                self.vencedor = i
                return True

            vivos += 1
            sensores = carrinho.get_sensores()
            carrinho._cached_sensores = sensores
            carrinho.estado_frame = {}
            carrinho._pts_frame_inicio = carrinho.pontos_acumulados

            self._checar_contramao(carrinho, pen_cfg)

            if self._checar_estagnacao(carrinho, cfg_sim):
                continue

            self._recompensa_sensores(carrinho, sensores, rec, pen_cfg)
            sobreviventes_idx.append(i)
            sobreviventes_sens.append(sensores)

        if sobreviventes_idx:
            sensor_matrix = np.stack(sobreviventes_sens)
            redes_vivas = [self.cerebros[i] for i in sobreviventes_idx]
            acoes_batch = RedeNeuralCarrinho.forward_batch(redes_vivas, sensor_matrix)

            for k, i in enumerate(sobreviventes_idx):
                carrinho = self.carrinhos[i]
                carrinho.ultima_acao = acoes_batch[k]
                carrinho.mover(acoes_batch[k])

                self._atualizar_record_volta(carrinho)
                self._atualizar_progresso_cl(carrinho, rec, cl_total)
                carrinho.checar_colisao()

                # Contramão anula qualquer ganho de pontos no frame
                if carrinho.estado_frame.get('contramao'):
                    carrinho.pontos_acumulados = min(
                        carrinho.pontos_acumulados, carrinho._pts_frame_inicio)

        self.frame_atual += 1
        return vivos == 0

    def _checar_contramao(self, carrinho, pen_cfg):
        rad = np.radians(carrinho.angulo)
        vel_dir = np.array([np.cos(rad), np.sin(rad)])
        tang = calcular_tangente_pista(carrinho.x, carrinho.y)
        dot = float(np.dot(vel_dir, tang))

        if dot < pen_cfg['contramao_limiar']:
            carrinho.estado_frame['contramao'] = True
            if carrinho.voltas_completas > 0:
                pen = pen_cfg['penalidade_contramao'] * (-dot)
                carrinho.pontos_acumulados -= pen
                if not carrinho.eventos or carrinho.eventos[-1][0] != 'Wrong way!':
                    carrinho.eventos.append((f'-{pen:.2f} Wrong way!', _COR['vermelho']))
            else:
                if not carrinho.eventos or carrinho.eventos[-1][0] != 'Wrong way!':
                    carrinho.eventos.append(('Freeze Wrong way!', _COR['amarelo']))

    def _checar_estagnacao(self, carrinho, cfg_sim) -> bool:
        """Elimina o carro que não avançou na linha central dentro da janela. True se eliminou."""
        carrinho.frames_checkpoint += 1
        if carrinho.frames_checkpoint < cfg_sim['frames_sem_progresso']:
            return False

        avanco = carrinho.max_cl_index - carrinho.cl_checkpoint
        if avanco < cfg_sim['cl_min_progresso_por_janela']:
            carrinho.vivo = False
            carrinho.motivo_morte = 'No progress'
            carrinho.eventos.append(('Stagnant', _COR['vermelho']))
            return True

        carrinho.cl_checkpoint = carrinho.max_cl_index
        carrinho.frames_checkpoint = 0
        return False

    def _recompensa_sensores(self, carrinho, sensores, rec, pen_cfg):
        """Bônus por manter distância das paredes; depois da 1ª volta, multa por raspar nelas."""
        vel_norm = carrinho.velocidade / CONFIG['carros']['velocidade_max']
        min_sensor = float(sensores[:7].min())
        carrinho.pontos_acumulados += min_sensor * vel_norm * rec['peso_centro']

        frontal_min = float(sensores[2:5].min())
        limiar = CONFIG['pista']['largura_pista'] / 15.0
        if carrinho.voltas_completas > 0 and frontal_min < limiar:
            pen_val = pen_cfg['penalidade_parede_proxima'] * (limiar - frontal_min) / limiar
            carrinho.pontos_acumulados -= pen_val
            carrinho.estado_frame['parede'] = True
            if not carrinho.eventos or carrinho.eventos[-1][0] != 'Wall!':
                carrinho.eventos.append((f'-{pen_val:.2f} Wall!', _COR['vermelho']))

    def _atualizar_record_volta(self, carrinho):
        if carrinho.estado_frame.get('volta') and self.primeira_volta_geracao is None:
            self.primeira_volta_geracao = self.geracao + 1
        if carrinho.estado_frame.get('volta') and carrinho.melhor_tempo_volta is not None:
            if (self.record_global_volta is None
                    or carrinho.melhor_tempo_volta < self.record_global_volta):
                self.record_global_volta = carrinho.melhor_tempo_volta
                self.record_global_volta_geracao = self.geracao + 1
                CONFIG['recompensas']['target_frames_volta'] = self.record_global_volta

    def _atualizar_progresso_cl(self, carrinho, rec, cl_total):
        dists2 = (_CENTERLINE[:, 0] - carrinho.x)**2 + (_CENTERLINE[:, 1] - carrinho.y)**2
        cl_idx = int(np.argmin(dists2))
        prev_cl = carrinho.max_cl_index % cl_total
        diff_cl = (cl_idx - prev_cl) % cl_total

        if 0 < diff_cl < cl_total // 2:
            vel_norm = carrinho.velocidade / CONFIG['carros']['velocidade_max']
            fv = rec['fator_velocidade_progresso']
            vel_mult = 1.0 - fv + fv * vel_norm
            pts = diff_cl * rec['peso_progresso_circuito'] * vel_mult
            carrinho.pontos_acumulados += pts
            carrinho.max_cl_index      += diff_cl
            if diff_cl >= 3:
                carrinho.eventos.append((f'+{pts:.0f} Progress', _COR['verde']))

    def evoluir_geracao(self):
        """Dá a nota de cada carro e monta a próxima geração a partir dos melhores."""
        fitness = self._calcular_fitness()
        self._registrar_geracao(fitness)
        melhor  = max(fitness)
        media   = float(np.mean(fitness))

        self.historico_melhor.append(melhor)
        self.historico_media.append(media)
        if melhor > self.melhor_fitness_geral:
            self.melhor_fitness_geral = melhor

        melhor_cl = max(c.max_cl_index for c in self.carrinhos)
        cl_avancou = melhor_cl > self._record_cl_index
        if cl_avancou:
            self._record_cl_index = melhor_cl

        if melhor > self._melhor_fitness_ultimo * 1.005 or cl_avancou:
            self.gens_sem_melhora = 0
            self._melhor_fitness_ultimo = melhor
        else:
            self.gens_sem_melhora += 1

        self.avg_laps_gen = float(np.mean([c.voltas_completas for c in self.carrinhos]))

        tempos = [c.melhor_tempo_volta for c in self.carrinhos if c.melhor_tempo_volta is not None]
        if tempos:
            melhor_gen = min(tempos)
            if self.record_global_volta is None or melhor_gen < self.record_global_volta:
                self.record_global_volta = melhor_gen
                self.record_global_volta_geracao = self.geracao + 1

        self.cerebros, self.origens, info = self.algoritmo.proxima_geracao(self, np.asarray(fitness))
        self.taxa_mutacao_atual = info.get('taxa')
        self.modo_mutacao = info.get('modo', '')
        self.resumo_geracao.update(info, origens=Counter(tipo for tipo, _ in self.origens))
        self.geracao += 1

    def _registrar_geracao(self, fitness):
        cl_total = len(_CENTERLINE)
        dist = [c.max_cl_index / cl_total for c in self.carrinhos]
        self.historico_dist_melhor.append(max(dist))
        self.historico_dist_media.append(float(np.mean(dist)))

        voltas = max(c.voltas_completas for c in self.carrinhos)

        melhor = self.carrinhos[int(np.argmax(fitness))]
        self.trilhas.append((self.geracao + 1,
                             np.array(melhor.trajetoria_x[::2]),
                             np.array(melhor.trajetoria_y[::2])))
        for c in self.carrinhos:
            if c.motivo_morte == 'Off track':
                self.batidas.append((c.x, c.y))

        self.resumo_geracao = {
            'geracao': self.geracao + 1,
            'dist_melhor': max(dist),
            'voltas': voltas,
            'mortes': Counter(c.motivo_morte for c in self.carrinhos if c.motivo_morte),
        }

    def _calcular_fitness(self):
        """Pontos acumulados x (recorde / melhor volta do carro), limitado entre 0,4 e 2,5."""
        fitness = [c.pontos_acumulados for c in self.carrinhos]
        target = self.record_global_volta or CONFIG['recompensas']['target_frames_volta']
        for i, c in enumerate(self.carrinhos):
            if c.melhor_tempo_volta is not None and c.voltas_completas >= 1:
                fator = target / c.melhor_tempo_volta
                fitness[i] *= max(0.4, min(2.5, fator))
        return fitness

    def _salvar_resultados(self):
        from datetime import datetime
        venc  = self.carrinhos[self.vencedor]
        rede  = self.cerebros[self.vencedor]
        dados = {
            'data':                        datetime.now().isoformat(timespec='seconds'),
            'geracao':                     self.geracao + 1,
            'voltas_objetivo':             CONFIG['simulacao']['voltas_objetivo'],
            'record_melhor_volta_frames':  self.record_global_volta,
            'carro_vencedor':              self.vencedor + 1,
            'pontos_vencedor':             float(venc.pontos_acumulados),
            'semente':                     getattr(self, 'semente', None),
            'algoritmo':                   self.algoritmo.chave,
            'rede_neural': {
                'W1': rede.W1.tolist(),
                'b1': rede.b1.tolist(),
                'W2': rede.W2.tolist(),
                'b2': rede.b2.tolist(),
            },
            'simulacao': {
                'populacao':  CONFIG['simulacao']['populacao'],
                'top_sobrev': CONFIG['simulacao']['top_sobreviventes'],
            },
        }
        caminho = os.path.join(os.path.dirname(__file__), '..', 'resultados.json')
        with open(caminho, 'w', encoding='utf-8') as f:
            json.dump(dados, f, indent=2)
        print(f'[resultados] Salvo em {caminho}')
        return caminho, dados
