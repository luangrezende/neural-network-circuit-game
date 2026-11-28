"""Janela do simulador: pista, carros e painéis, desenhados com matplotlib.

O que não muda durante uma geração (pista, trilhas, gráfico, painel do algoritmo) é desenhado uma vez e
guardado como fundo. A cada quadro só os carros e os valores ao vivo são desenhados por cima (blit).
"""

import logging
from collections import Counter

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.patches import Rectangle, Polygon, PathPatch
from matplotlib.path import Path as MplPath
from matplotlib.transforms import Affine2D
from matplotlib.collections import PolyCollection, LineCollection
from matplotlib.ticker import MaxNLocator

from .track import CONFIG, _CENTERLINE, _TRACK_XLIM, _TRACK_YLIM, _NOME_PISTA, gerar_contornos_pista
from .simulation import SimuladorBase
from .algorithms import ORDEM

T = CONFIG['tema']
_COR_ORIGEM = CONFIG['cores_origem']

# A pista usa aspecto 1:1 e preenche o espaço ajustando os limites; o matplotlib avisa disso a cada
# redesenho do fundo, sem nada de errado.
logging.getLogger('matplotlib.axes._base').setLevel(logging.ERROR)

_MORTES = [('Off track', 'crashed'), ('No progress', 'stalled'), ('Continuous point loss', 'kept losing points')]


def _rgba(cor, alpha):
    r, g, b, _ = mcolors.to_rgba(cor)
    return (r, g, b, alpha)


class SimuladorAprendizado(SimuladorBase):
    VELOCIDADES = (1, 2, 4, 8, 16, 32)  # passos de simulação por quadro desenhado
    QUADROS_BANNER = 240
    LARGURA_BANNER = 0.36
    ESCALA_CARRO = 1.7  # carros desenhados maiores que o tamanho físico, para aparecerem no vídeo
    ZOOM_MAX = 10.0
    ZOOM_SEGUIR = 4.0

    def __init__(self, algoritmo='genetico'):
        super().__init__(algoritmo)

        self._bg = None
        self._bg_refresh_pending = False
        self._frame_count = 0
        self._banner = None  # (quadro, linhas) com o resumo da última troca de geração
        self._pos_banner = None
        self._help_visible = False
        self._pular_geracao = False
        self.pausado = False
        self.idx_velocidade = 0
        self.mostrar_sensores = CONFIG['visualizacao']['mostrar_sensores']
        self.mostrar_trilhas = True
        self.mostrar_batidas = True
        self._vista = None  # None = pista inteira; senão (centro x, centro y, zoom)
        self.seguir = False  # câmera acompanha o líder
        self._zoom_seguir = self.ZOOM_SEGUIR
        self._camera = None
        self._botao_seguir = None
        self._pos_start = None

        # s e h já têm função no matplotlib (salvar figura, voltar zoom); aqui elas são nossas
        plt.rcParams['keymap.save'] = []
        plt.rcParams['keymap.home'] = []
        plt.rcParams['keymap.fullscreen'] = []
        plt.rcParams['font.family'] = 'DejaVu Sans'

        self.fig = plt.figure(figsize=(16, 11), facecolor=T['fundo'])
        self.ax_pista = self.fig.add_axes([0.0, 0.30, 1.0, 0.70])
        gs = self.fig.add_gridspec(1, 4, width_ratios=[1.5, 1.05, 0.8, 1.0], wspace=0.22,
                                   left=0.045, right=0.975, top=0.255, bottom=0.06)
        self.ax_grafico = self.fig.add_subplot(gs[0])
        self.ax_algo = self.fig.add_subplot(gs[1])
        self.ax_ctrl = self.fig.add_subplot(gs[2])
        self.ax_rede = self.fig.add_subplot(gs[3])

        self._precomputar_geometria_pista()

        self.fig.canvas.mpl_connect('key_press_event', self.on_key_press)
        self.fig.canvas.mpl_connect('close_event', self.on_close)
        self.fig.canvas.mpl_connect('scroll_event', self.on_scroll)
        self.fig.canvas.mpl_connect('button_press_event', self.on_click)

        self.iniciar_tentativa()

    # --- teclado ---

    def on_key_press(self, event):
        tecla = event.key
        if tecla == 'q':
            self.parar_animacao = True
            plt.close(self.fig)
        elif tecla == ' ':
            self.pausado = not self.pausado
        elif tecla in ('+', '=', 'up'):
            self.idx_velocidade = min(self.idx_velocidade + 1, len(self.VELOCIDADES) - 1)
        elif tecla in ('-', 'down'):
            self.idx_velocidade = max(self.idx_velocidade - 1, 0)
        elif tecla == 's':
            self.mostrar_sensores = not self.mostrar_sensores
        elif tecla == 't':
            self.mostrar_trilhas = not self.mostrar_trilhas
            self._bg_refresh_pending = True
        elif tecla == 'd':
            self.mostrar_batidas = not self.mostrar_batidas
            self._bg_refresh_pending = True
        elif tecla == 'n':
            self._pular_geracao = True
        elif tecla in ('h', '?'):
            self._help_visible = not self._help_visible
        elif tecla == 'f':
            self.alternar_seguir()
        elif tecla == '0':
            self.seguir = False
            self._vista = None
            self._bg_refresh_pending = True
        elif tecla in ('1', '2', '3', '4'):
            self.reiniciar(ORDEM[int(tecla) - 1])

    def alternar_seguir(self):
        """Liga ou desliga a câmera que acompanha o líder de perto."""
        self.seguir = not self.seguir
        self._camera = None
        if not self.seguir:
            self._vista = None
        self._bg_refresh_pending = True

    def on_click(self, event):
        if self._botao_seguir is not None and self._botao_seguir.get_window_extent().contains(event.x, event.y):
            self.alternar_seguir()

    def on_scroll(self, event):
        """Roda do mouse aproxima ou afasta, mantendo parado o ponto sob o cursor."""
        if event.inaxes is not self.ax_pista or event.xdata is None:
            return
        passo = 1.25 if event.button == 'up' else 1 / 1.25
        if self.seguir:
            self._zoom_seguir = min(max(self._zoom_seguir * passo, 1.5), self.ZOOM_MAX)
            return
        atual = self._vista[2] if self._vista else 1.0
        zoom = min(max(atual * passo, 1.0), self.ZOOM_MAX)
        if zoom <= 1.0:
            self._vista = None
        else:
            cx, cy = np.mean(self.ax_pista.get_xlim()), np.mean(self.ax_pista.get_ylim())
            f = atual / zoom
            self._vista = (event.xdata + (cx - event.xdata) * f, event.ydata + (cy - event.ydata) * f, zoom)
        self._bg_refresh_pending = True

    def _aplicar_vista(self):
        ax = self.ax_pista
        (x0, x1), (y0, y1) = _TRACK_XLIM, _TRACK_YLIM
        if self._vista is None:
            ax.set_xlim(x0, x1)
            ax.set_ylim(y0, y1)
            return
        cx, cy, zoom = self._vista
        meia_w, meia_h = (x1 - x0) / 2 / zoom, (y1 - y0) / 2 / zoom
        ax.set_xlim(cx - meia_w, cx + meia_w)
        ax.set_ylim(cy - meia_h, cy + meia_h)

    def _escala_carro(self):
        # perto, os carros já ficam grandes sozinhos; o exagero só é preciso com a pista inteira
        zoom = self._vista[2] if self._vista else 1.0
        return max(1.0, self.ESCALA_CARRO / zoom)

    def reiniciar(self, algoritmo):
        """Recomeça o treino do zero com outro algoritmo, na mesma janela."""
        SimuladorBase.__init__(self, algoritmo)
        self._banner = None
        self.pausado = False
        self.iniciar_tentativa()
        self._bg_refresh_pending = True

    def on_close(self, event):
        self.parar_animacao = True

    # --- ajudantes de desenho por cima do fundo ---

    @staticmethod
    def _blit(ax, artista):
        if isinstance(artista, Rectangle) or isinstance(artista, Polygon):
            ax.add_patch(artista)
        elif isinstance(artista, (LineCollection, PolyCollection)):
            ax.add_collection(artista)
        ax.draw_artist(artista)
        artista.remove()

    def _texto(self, ax, x, y, s, tamanho=9, cor=None, peso='normal', placa=False, **kw):
        kw.setdefault('transform', ax.transAxes)
        kw.setdefault('va', 'top')
        if placa and self._vista is not None:
            # com zoom a pista passa por baixo do texto; a placa da cor do fundo mantém a leitura
            kw['bbox'] = dict(boxstyle='square,pad=0.25', facecolor=T['fundo'], edgecolor='none', alpha=0.88)
        t = ax.text(x, y, s, fontsize=tamanho, color=cor or T['tinta'], fontweight=peso,
                    clip_on=False, zorder=30, **kw)
        ax.draw_artist(t)
        t.remove()

    def _barra(self, ax, x, y, largura, altura, cor, alpha=1.0):
        self._blit(ax, Rectangle((x, y), largura, altura, transform=ax.transAxes, facecolor=cor,
                                 edgecolor='none', alpha=alpha, clip_on=False, zorder=5))

    # --- geometria e fundo da pista ---

    def _precomputar_geometria_pista(self):
        ext_x, ext_y, int_x, int_y = gerar_contornos_pista()
        n, m = len(ext_x), len(int_x)
        fora = np.column_stack([ext_x, ext_y])
        dentro = np.column_stack([int_x[::-1], int_y[::-1]])
        verts = np.concatenate([fora, fora[:1], dentro, dentro[:1]])
        codes = np.array([MplPath.MOVETO] + [MplPath.LINETO] * (n - 1) + [MplPath.CLOSEPOLY]
                         + [MplPath.MOVETO] + [MplPath.LINETO] * (m - 1) + [MplPath.CLOSEPOLY],
                         dtype=np.uint8)
        self._track_path = MplPath(verts, codes)
        self._cl_x = np.append(_CENTERLINE[:, 0], _CENTERLINE[0, 0])
        self._cl_y = np.append(_CENTERLINE[:, 1], _CENTERLINE[0, 1])

        lg = CONFIG['linha_largada']
        largura = lg['largura'] / lg['num_zebras']
        x0 = lg['x'] - lg['largura'] / 2
        self._zebras = [((x0 + i * largura, lg['y'] - lg['altura'] / 2), largura, lg['altura'],
                         T['zebra'][i % 2]) for i in range(lg['num_zebras'])]

    def _preparar_fundo(self):
        """Desenha o que fica parado durante a geração e guarda como fundo."""
        ax = self.ax_pista
        ax.clear()
        self._aplicar_vista()
        ax.set_facecolor(T['fundo'])
        ax.set_aspect('equal', adjustable='datalim')
        # sem axis('off'): o retângulo do fundo precisa ser desenhado quando a câmera segue o líder
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)

        ax.add_patch(PathPatch(self._track_path, facecolor=T['asfalto'], edgecolor='none', zorder=1))
        ax.plot(self._cl_x, self._cl_y, linestyle=(0, (5, 9)), color='white', linewidth=0.7,
                alpha=0.16, zorder=2)
        self._desenhar_marcas_pista(ax)

        lg = CONFIG['linha_largada']
        giro = Affine2D().rotate_deg_around(lg['x'], lg['y'], lg['angulo']) + ax.transData
        for xy, w, h, cor in self._zebras:
            p = Rectangle(xy, w, h, facecolor=cor, edgecolor='none', zorder=5)
            p.set_transform(giro)
            ax.add_patch(p)

        if self.mostrar_batidas and self.batidas:
            bx, by = np.array(self.batidas).T
            ax.scatter(bx, by, s=6, marker='x', c=T['batida'], alpha=0.22, linewidths=0.7, zorder=4)
        if self.mostrar_trilhas and self.trilhas:
            # caminho do melhor carro de cada uma das últimas gerações; a mais recente mais forte
            n = len(self.trilhas)
            for k, (_, xs, ys) in enumerate(self.trilhas):
                peso = (k + 1) / n
                ax.plot(xs, ys, color=T['trilha'], linewidth=0.5 + 1.0 * peso,
                        alpha=0.05 + 0.35 * peso ** 2, zorder=4, solid_capstyle='round')

        rotulo = 'following the leader  (f)' if self.seguir else 'follow the leader  (f)'
        self._botao_seguir = ax.text(
            0.98, 0.89, rotulo, transform=ax.transAxes, ha='right', va='top', fontsize=9.5,
            fontweight='bold', color=T['fundo'] if self.seguir else T['tinta'], zorder=20,
            bbox=dict(boxstyle='square,pad=0.45', facecolor=T['tinta'] if self.seguir else T['fundo'],
                      edgecolor=T['tinta'], linewidth=1.0))

        self._desenhar_painel_algoritmo()
        self._desenhar_grafico()
        self._preparar_paineis_ao_vivo()
        self.fig.canvas.draw()
        self._bg = self.fig.canvas.copy_from_bbox(self.fig.bbox)
        if self._pos_banner is None and self._vista is None:
            self._posicionar_banner()

    def _desenhar_marcas_pista(self, ax):
        """Setas no sentido da corrida, marcas de 25/50/75% da volta e o rótulo da largada."""
        cl = _CENTERLINE
        n = len(cl)
        meia = CONFIG['linha_largada']['largura'] / 2

        def normal(i):
            d = cl[(i + 1) % n] - cl[i - 1]
            return np.array([-d[1], d[0]]) / (np.hypot(*d) or 1.0), np.degrees(np.arctan2(d[1], d[0]))

        passo = max(1, n // 26)
        for i in range(passo // 2, n, passo):
            _, ang = normal(i)
            ax.plot(cl[i, 0], cl[i, 1], marker=(3, 0, ang - 90), markersize=4.5, color='white',
                    alpha=0.2, linestyle='none', zorder=2)

        for frac in (0.25, 0.5, 0.75):
            i = int(round(frac * n)) % n
            nv, _ = normal(i)
            a, b = cl[i] - nv * meia, cl[i] + nv * meia
            ax.plot([a[0], b[0]], [a[1], b[1]], color='white', linewidth=1.0, alpha=0.45, zorder=3)
            p = cl[i] + nv * (meia + 1.3)
            ax.text(p[0], p[1], f'{frac:.0%}', fontsize=8, color=T['texto2'], ha='center', va='center',
                    zorder=6, clip_on=True)

        lg = CONFIG['linha_largada']
        i0 = int(np.argmin(np.hypot(cl[:, 0] - lg['x'], cl[:, 1] - lg['y'])))
        nv, _ = normal(i0)
        p = cl[i0] - nv * (meia + 1.5)
        self._pos_start = p
        ax.text(p[0], p[1], 'start', fontsize=9, fontweight='bold', color=T['tinta'], ha='center',
                va='center', zorder=6, clip_on=True)

    def _posicionar_banner(self):
        """Acha o lugar mais longe da pista para o resumo da geração."""
        ax = self.ax_pista
        obstaculos = np.vstack([_CENTERLINE, [self._pos_start]]) if self._pos_start is not None else _CENTERLINE
        pts = ax.transAxes.inverted().transform(ax.transData.transform(obstaculos))
        # distância em unidades da altura da área, para não favorecer o eixo mais largo
        aspecto = ax.bbox.width / ax.bbox.height
        w, h = self.LARGURA_BANNER, 0.19
        melhor, folga_max = (0.35, 0.80), -1.0
        for x in np.arange(0.03, 0.97 - w, 0.02):
            for y in np.arange(0.80, 0.06 + h, -0.02):
                if x < 0.26 and y > 0.70:  # textos fixos do canto de cima à esquerda
                    continue
                dx = np.maximum.reduce([x - pts[:, 0], np.zeros(len(pts)), pts[:, 0] - (x + w)]) * aspecto
                dy = np.maximum.reduce([(y - h) - pts[:, 1], np.zeros(len(pts)), pts[:, 1] - y])
                folga = float(np.min(np.hypot(dx, dy)))
                if folga > folga_max:
                    melhor, folga_max = (float(x), float(y)), folga
        self._pos_banner = melhor

    # --- painéis de baixo (parte fixa) ---

    def _titulo(self, ax, texto):
        ax.text(0.0, 1.10, texto, transform=ax.transAxes, fontsize=10.5, fontweight='bold',
                color=T['tinta'], va='bottom', ha='left')

    def _painel_vazio(self, ax, titulo):
        ax.clear()
        ax.set_facecolor(T['fundo'])
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis('off')
        self._titulo(ax, titulo)

    def _desenhar_grafico(self):
        ax = self.ax_grafico
        ax.clear()
        ax.set_facecolor(T['fundo'])
        self._titulo(ax, 'How far the best car got, per generation')
        for lado in ('top', 'right'):
            ax.spines[lado].set_visible(False)
        for lado in ('left', 'bottom'):
            ax.spines[lado].set_color(T['linha'])
        ax.tick_params(colors=T['texto3'], labelsize=8, length=0, pad=4)
        ax.grid(True, axis='y', color=T['linha'], linewidth=0.6)
        ax.set_axisbelow(True)
        ax.set_ylabel('laps', fontsize=8.5, color=T['texto2'])

        hist = self.historico_dist_melhor
        if not hist:
            ax.set_xlim(1, 20)
            ax.set_ylim(0, 1.1)
            ax.text(0.5, 0.5, 'appears after the first generation', transform=ax.transAxes,
                    fontsize=9, color=T['texto3'], ha='center', va='center')
            return

        janela = 200
        total = len(hist)
        inicio = max(0, total - janela)
        gens = np.arange(inicio + 1, total + 1)
        melhor = np.array(hist[inicio:])
        media = np.array(self.historico_dist_media[inicio:])
        ax.plot(gens, media, color=T['texto3'], linewidth=1.3)
        ax.plot(gens, melhor, color=T['tinta'], linewidth=2.0)
        ax.set_xlim(inicio + 1, max(inicio + 20, total + 1))
        ax.set_ylim(0, max(1.1, melhor.max() * 1.15))
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.axhline(1.0, color=T['texto3'], linewidth=0.8, linestyle=(0, (2, 3)))

        # rótulos direto na ponta das linhas, em vez de legenda
        ax.annotate('best', (gens[-1], melhor[-1]), xytext=(5, 0), textcoords='offset points',
                    fontsize=8.5, color=T['tinta'], fontweight='bold', va='center')
        ax.annotate('average', (gens[-1], media[-1]), xytext=(5, -2), textcoords='offset points',
                    fontsize=8.5, color=T['texto2'], va='top')
        pv = self.primeira_volta_geracao
        if pv and pv > inicio:
            ax.axvline(pv, color=T['lider'], linewidth=1.4)
            ax.text(pv, ax.get_ylim()[1], f' first lap (gen {pv})', fontsize=8, color=T['tinta'],
                    va='top', ha='left')

    def _desenhar_painel_algoritmo(self):
        ax = self.ax_algo
        algo = self.algoritmo
        self._painel_vazio(ax, f'{ORDEM.index(algo.chave) + 1}  {algo.titulo}')

        y = 0.97
        for linha in algo.resumo:
            ax.text(0.0, y, linha, fontsize=8.5, color=T['texto2'], va='top')
            y -= 0.11

        contagem = Counter(tipo for tipo, _ in self.origens)
        y -= 0.06
        for tipo, rotulo in algo.legenda:
            ax.scatter([0.025], [y - 0.045], marker='^', s=46, color=_COR_ORIGEM[tipo],
                       edgecolors=T['tinta'], linewidths=0.6, clip_on=False)
            ax.text(0.07, y, rotulo, fontsize=9, color=T['tinta'], va='top')
            ax.text(0.98, y, str(contagem.get(tipo, 0)), fontsize=9, color=T['tinta'], va='top', ha='right')
            y -= 0.11

        stag = self.gens_sem_melhora
        ruido = '' if self.taxa_mutacao_atual is None else f'noise {self.taxa_mutacao_atual:.2f}, '
        y = min(y - 0.04, 0.12)
        ax.text(0.0, y, f'{ruido}{self.modo_mutacao}', fontsize=8.5, color=T['texto2'], va='top')
        ax.text(0.98, y, f'no gain for {stag} gen{"s" if stag != 1 else ""}', fontsize=8.5, va='top',
                ha='right', color=T['alerta'] if stag >= 15 else T['texto2'])

    def _preparar_paineis_ao_vivo(self):
        self._painel_vazio(self.ax_ctrl, "Leader's controls")
        self._painel_vazio(self.ax_rede, "Leader's network")
        ax = self.ax_rede
        for x, rotulo in [(0.17, 'sensors'), (0.52, 'hidden'), (0.84, 'output')]:
            ax.text(x, 1.0, rotulo, fontsize=8, color=T['texto3'], ha='center', va='bottom')
        for y, rotulo in zip(self._ys_rede()[0], ['-90°', '-45°', '-22°', '0°', '+22°', '+45°', '+90°', 'speed']):
            ax.text(0.10, y, rotulo, fontsize=7.5, color=T['texto2'], ha='right', va='center')
        for y, rotulo in zip(self._ys_rede()[2], ['steer', 'gas']):
            ax.text(0.89, y + 0.07, rotulo, fontsize=8, color=T['texto2'], ha='left', va='center')

    @staticmethod
    def _ys_rede():
        return np.linspace(0.92, 0.04, 8), np.linspace(0.94, 0.02, 14), np.array([0.66, 0.30])

    # --- laço principal ---

    def atualizar_visualizacao(self):
        """Chamado pelo timer: avança a simulação e desenha um quadro."""
        if self.parar_animacao:
            return
        if self._bg_refresh_pending:
            self._bg_refresh_pending = False
            self._preparar_fundo()
            return
        if self.vencedor is not None:
            self._finalizar_treinamento()
            return

        if not self.pausado or self._pular_geracao:
            acabou = False
            if self._pular_geracao:
                self._pular_geracao = False
                for _ in range(20000):
                    if self.simular_frame():
                        acabou = True
                        break
            else:
                for _ in range(self.VELOCIDADES[self.idx_velocidade]):
                    acabou = self.simular_frame()
                    if acabou:
                        break

            if acabou and self.vencedor is None:
                self.evoluir_geracao()
                self._montar_banner()
                self.iniciar_tentativa()
                self._bg_refresh_pending = True
                return

        self._frame_count += 1
        vivos = [i for i, c in enumerate(self.carrinhos) if c.vivo]
        lider = max(vivos, key=lambda i: self.carrinhos[i].pontos_acumulados) if vivos else None

        self.fig.canvas.restore_region(self._bg)
        if self.seguir and lider is not None:
            alvo = np.array([self.carrinhos[lider].x, self.carrinhos[lider].y])
            # a câmera persegue o líder com atraso, para a troca de líder não dar um salto
            self._camera = alvo if self._camera is None else self._camera + (alvo - self._camera) * 0.12
            self._vista = (self._camera[0], self._camera[1], self._zoom_seguir)
            self._aplicar_vista()
            self.ax_pista.draw(self.fig.canvas.get_renderer())

        self._renderizar_carros(lider)
        self._renderizar_textos_pista(len(vivos))
        self._renderizar_controles(lider)
        self._renderizar_rede(lider)
        self.fig.canvas.blit(self.fig.bbox)

    def _montar_banner(self):
        """Resumo da geração que acabou, mostrado por alguns segundos sobre a pista."""
        r = self.resumo_geracao
        if r['voltas']:
            alcance = f'Best car finished {r["voltas"]} lap{"s" if r["voltas"] > 1 else ""}.'
        else:
            alcance = f'Best car got {r["dist_melhor"]:.0%} of the way around.'
        fora = ', '.join(f'{r["mortes"][chave]} {rotulo}' for chave, rotulo in _MORTES if r['mortes'].get(chave))
        legenda = dict(self.algoritmo.legenda)
        proxima = ', '.join(f'{n} {legenda.get(tipo, tipo)}' for tipo, n in r['origens'].items())
        self._banner = (self._frame_count, [
            (f'Generation {r["geracao"]} finished', 12, 'bold', T['tinta']),
            (alcance, 9.5, 'normal', T['tinta']),
            (f'Out: {fora}.' if fora else 'Nobody went out.', 9.5, 'normal', T['texto2']),
            (f'{self.algoritmo.titulo}: {r.get("detalhe", "")}.', 9.5, 'normal', T['texto2']),
            (f'Next: {proxima}.', 9.5, 'normal', T['texto2']),
        ])

    # --- carros ---

    def _triangulo(self, c, tamanho):
        rad = np.radians(c.angulo)
        dx, dy = tamanho * np.cos(rad), tamanho * np.sin(rad)
        px, py = -tamanho * 0.5 * np.sin(rad), tamanho * 0.5 * np.cos(rad)
        return [[c.x + dx, c.y + dy], [c.x - dx + px, c.y - dy + py], [c.x - dx - px, c.y - dy - py]]

    def _renderizar_carros(self, lider):
        """Mortos viram um x; vivos têm a cor de onde a rede veio; o líder fica amarelo."""
        ax = self.ax_pista
        tamanho = CONFIG['carros']['tamanho'] * self._escala_carro() * 0.8

        mortos = [(c.x, c.y) for c in self.carrinhos if not c.vivo]
        if mortos:
            mx, my = zip(*mortos)
            sc = ax.scatter(mx, my, marker='x', c=T['batida'], s=16, linewidths=1.0, alpha=0.5, zorder=9)
            ax.draw_artist(sc)
            sc.remove()

        verts, cores = [], []
        for i, c in enumerate(self.carrinhos):
            if c.vivo and i != lider:
                verts.append(self._triangulo(c, tamanho))
                cores.append(_COR_ORIGEM.get(self.origens[i][0], 'white'))
        if verts:
            self._blit(ax, PolyCollection(verts, facecolors=cores, edgecolors=T['asfalto'],
                                          linewidths=0.6, zorder=10))
        if lider is None:
            return

        c = self.carrinhos[lider]
        if self.mostrar_sensores:
            sensores = getattr(c, '_cached_sensores', None)
            if sensores is None:
                sensores = c.get_sensores()
            angs = np.radians(c.angulo + c._SENSOR_OFFSETS)
            d = np.asarray(sensores[:7]) * 15
            fins = np.column_stack([c.x + d * np.cos(angs), c.y + d * np.sin(angs)])
            self._blit(ax, LineCollection([[(c.x, c.y), tuple(f)] for f in fins], colors='white',
                                          linewidths=0.9, alpha=0.45, zorder=11))
            perto = np.asarray(sensores[:7]) < 0.15
            pts = ax.scatter(fins[:, 0], fins[:, 1], s=12, zorder=11,
                             c=[T['batida'] if p else 'white' for p in perto])
            ax.draw_artist(pts)
            pts.remove()

        anel = ax.scatter([c.x], [c.y], s=380, facecolors='none', edgecolors=T['lider'],
                          linewidths=1.6, zorder=12)
        ax.draw_artist(anel)
        anel.remove()
        self._blit(ax, Polygon(self._triangulo(c, CONFIG['carros']['tamanho'] * self._escala_carro()),
                               closed=True, facecolor=T['lider'], edgecolor=T['asfalto'],
                               linewidth=0.8, zorder=13))

        parte = min(max(c.max_cl_index / len(_CENTERLINE) - c.voltas_completas, 0.0), 0.99)
        onde = f'lap {c.voltas_completas + 1}, {parte:.0%}' if c.voltas_completas else f'{parte:.0%} of lap 1'
        fx, fy = ax.transAxes.inverted().transform(ax.transData.transform((c.x, c.y)))
        dx, ha = (-16, 'right') if fx > 0.7 else (16, 'left')
        dy, va = (-14, 'top') if fy > 0.75 else (14, 'bottom')
        tag = ax.annotate(f'leader  {onde}', (c.x, c.y), xytext=(dx, dy), textcoords='offset points',
                          ha=ha, va=va, fontsize=8.5, fontweight='bold', color=T['sobre_lider'], zorder=31,
                          bbox=dict(boxstyle='square,pad=0.3', facecolor=T['lider'], edgecolor='none'))
        ax.draw_artist(tag)
        tag.remove()

    # --- textos sobre a pista ---

    def _renderizar_textos_pista(self, vivos):
        ax = self.ax_pista
        recorde = (f'best lap {self.record_global_volta} frames (gen {self.record_global_volta_geracao})'
                   if self.record_global_volta else 'no full lap yet')
        estado = ('paused, space to resume' if self.pausado
                  else f'speed {self.VELOCIDADES[self.idx_velocidade]}x')
        self._texto(ax, 0.02, 0.975, f'Generation {self.geracao + 1}', 20, peso='bold', placa=True)
        self._texto(ax, 0.02, 0.905, f'{vivos} of {self.populacao_size} cars still driving', 11, T['texto2'], placa=True)
        self._texto(ax, 0.02, 0.870, recorde, 11, T['texto2'], placa=True)
        self._texto(ax, 0.02, 0.835, estado, 9.5, T['alerta'] if self.pausado else T['texto3'], placa=True)

        self._texto(ax, 0.98, 0.975, _NOME_PISTA, 13, peso='bold', ha='right', placa=True)
        self._texto(ax, 0.98, 0.935, self.algoritmo.titulo, 10.5, T['texto2'], ha='right', placa=True)

        self._texto(ax, 0.02, 0.03, 'h help    space pause    +/- speed    1-4 algorithm    n next generation    scroll zoom    0 whole track',
                    9, T['texto3'], va='bottom', placa=True)

        if (self._banner and not self._help_visible
                and self._frame_count - self._banner[0] < self.QUADROS_BANNER):
            bx, by = self._pos_banner
            linhas = self._banner[1]
            altura = 0.012 + 0.032 * len(linhas) + 0.01
            self._barra(ax, bx - 0.012, by - altura + 0.012, self.LARGURA_BANNER + 0.024, altura,
                        T['fundo'], alpha=0.93)
            self._barra(ax, bx - 0.012, by - altura + 0.012, 0.003, altura, T['tinta'])
            y = by
            for texto, tam, peso, cor in linhas:
                self._texto(ax, bx, y, texto, tam, cor, peso)
                y -= 0.036 if tam > 10 else 0.030

        if self._help_visible:
            self._renderizar_ajuda(ax)

    def _renderizar_ajuda(self, ax):
        x, y, w, h = 0.31, 0.06, 0.38, 0.88
        self._barra(ax, x, y, w, h, T['fundo'], alpha=0.97)
        self._barra(ax, x, y + h - 0.005, w, 0.005, T['tinta'])
        blocos = [
            ('How to watch', [
                ('', 'Each triangle is a car driven by its own small neural network.'),
                ('', 'All 80 drive at once. When the last one stops, each gets a'),
                ('', 'score and the algorithm builds the next 80 from those scores.'),
            ]),
            ('On the track', [
                ('car colour', 'where its network came from (legend below)'),
                ('yellow car', 'the leader; the bottom panels follow it'),
                ('white rays', "the leader's 7 sensors; red dot = wall close"),
                ('light lines', 'best car of each of the last generations'),
                ('red x', 'places where cars left the track'),
            ]),
            ('Keys', [
                ('1 - 4', 'restart with another algorithm'),
                ('space', 'pause'),
                ('+ / -', 'speed, 1x to 32x'),
                ('n', 'finish this generation now'),
                ('s  t  d', 'sensors, trails, crash marks on or off'),
                ('f', 'follow the leader up close (or click the button)'),
                ('scroll', 'zoom in and out where the mouse is;  0 shows the whole track'),
                ('h', 'close this help'),
                ('q', 'quit'),
            ]),
        ]
        yy = y + h - 0.04
        for titulo, linhas in blocos:
            self._texto(ax, x + 0.02, yy, titulo, 11.5, peso='bold')
            yy -= 0.05
            for rotulo, texto in linhas:
                if rotulo:
                    self._texto(ax, x + 0.02, yy, rotulo, 9.5, peso='bold')
                    self._texto(ax, x + 0.10, yy, texto, 9.5, T['texto2'])
                else:
                    self._texto(ax, x + 0.02, yy, texto, 9.5, T['texto2'])
                yy -= 0.034
            yy -= 0.025

    # --- painéis de baixo (parte ao vivo) ---

    def _renderizar_controles(self, lider):
        ax = self.ax_ctrl
        if lider is None:
            return
        c = self.carrinhos[lider]
        volante, acel = float(c.ultima_acao[0]), float(c.ultima_acao[1])
        vel = c.velocidade / CONFIG['carros']['velocidade_max']
        trilho, alto = T['linha'], 0.075

        lado = 'left' if volante < -0.05 else 'right' if volante > 0.05 else 'straight'
        self._texto(ax, 0.0, 0.97, 'Steering', 9, T['texto2'])
        self._texto(ax, 1.0, 0.97, lado, 9, ha='right')
        self._barra(ax, 0.0, 0.76, 1.0, alto, trilho)
        self._barra(ax, min(0.5, 0.5 + volante / 2), 0.76, abs(volante) / 2, alto, T['tinta'])
        self._barra(ax, 0.497, 0.74, 0.006, alto + 0.04, T['texto2'])

        acelera = acel >= 0.5
        self._texto(ax, 0.0, 0.62, 'Throttle', 9, T['texto2'])
        self._texto(ax, 1.0, 0.62, 'gas' if acelera else 'brake', 9, T['gas'] if acelera else T['freio'],
                    peso='bold', ha='right')
        self._barra(ax, 0.0, 0.41, 1.0, alto, trilho)
        self._barra(ax, 0.0, 0.41, acel, alto, T['gas'] if acelera else T['freio'])
        self._barra(ax, 0.497, 0.39, 0.006, alto + 0.04, T['texto2'])

        self._texto(ax, 0.0, 0.27, 'Speed', 9, T['texto2'])
        self._texto(ax, 1.0, 0.27, f'{vel:.0%}', 9, ha='right')
        self._barra(ax, 0.0, 0.06, 1.0, alto, trilho)
        self._barra(ax, 0.0, 0.06, vel, alto, T['tinta'])

    def _renderizar_rede(self, lider):
        ax = self.ax_rede
        if lider is None:
            return
        rede = self.cerebros[lider]
        s = np.clip(getattr(self.carrinhos[lider], '_cached_sensores', np.zeros(8)), 0.0, 1.0)
        oculta, saida = rede.ativacoes(s)
        x_in, x_hid, x_out = 0.17, 0.52, 0.84
        y_in, y_hid, y_out = self._ys_rede()

        segs, cores = [], []
        for pesos, xa, ya, xb, yb, corte in [(rede.W1, x_in, y_in, x_hid, y_hid, 0.2),
                                             (rede.W2, x_hid, y_hid, x_out, y_out, 0.1)]:
            maximo = max(np.abs(pesos).max(), 1e-6)
            for i, j in zip(*np.nonzero(np.abs(pesos) / maximo >= corte)):
                w = pesos[i, j] / maximo
                segs.append([(xa, ya[i]), (xb, yb[j])])
                cores.append(_rgba(T['peso_pos'] if w > 0 else T['peso_neg'], 0.12 + 0.55 * abs(w)))
        self._blit(ax, LineCollection(segs, colors=cores, linewidths=0.8, transform=ax.transAxes, zorder=2))

        for xs, ys, valores, tam in [(x_in, y_in, s, 30), (x_hid, y_hid, oculta, 22), (x_out, y_out, saida, 60)]:
            cores = [_rgba(T['tinta'], 0.12 + 0.88 * float(v)) for v in valores]
            sc = ax.scatter([xs] * len(ys), ys, s=tam, c=cores, edgecolors=T['tinta'], linewidths=0.5,
                            transform=ax.transAxes, zorder=5, clip_on=False)
            ax.draw_artist(sc)
            sc.remove()

        volante = (saida[0] - 0.5) * 2
        self._texto(ax, 0.89, y_out[0] - 0.01, f'{volante:+.2f}', 8.5, peso='bold', va='top')
        self._texto(ax, 0.89, y_out[1] - 0.01, f'{saida[1]:.2f}', 8.5, peso='bold', va='top')

    # --- fim do treino e início ---

    def _mostrar_tela_resultado(self, dados):
        ax = self.ax_pista
        ax.add_patch(Rectangle((0, 0), 1, 1, transform=ax.transAxes, facecolor=T['fundo'], alpha=0.9,
                               zorder=40, clip_on=False))
        recorde = (f'{dados["record_melhor_volta_frames"]} frames'
                   if dados['record_melhor_volta_frames'] else '-')
        linhas = [
            ('Training complete', 24, 'bold', T['tinta']),
            (f'Car #{dados["carro_vencedor"]} drove {dados["voltas_objetivo"]} laps in generation '
             f'{dados["geracao"]}, with {self.algoritmo.titulo.lower()}.', 13, 'normal', T['tinta']),
            (f'Best lap: {recorde}. Results saved to resultados.json.', 11, 'normal', T['texto2']),
            ('Keys 1-4 train again with another algorithm. Q closes.', 11, 'normal', T['texto2']),
        ]
        y = 0.62
        for texto, tam, peso, cor in linhas:
            ax.text(0.5, y, texto, transform=ax.transAxes, fontsize=tam, ha='center', va='center',
                    fontweight=peso, color=cor, zorder=41)
            y -= 0.08 if tam > 20 else 0.055
        self.fig.canvas.draw()

    def _finalizar_treinamento(self):
        self.parar_animacao = True
        print(f'Car #{self.vencedor + 1} completed {CONFIG["simulacao"]["voltas_objetivo"]} laps '
              f'in generation {self.geracao + 1} ({self.algoritmo.titulo}).')
        _, dados = self._salvar_resultados()
        self._mostrar_tela_resultado(dados)

    def iniciar_animacao(self):
        print(f'{_NOME_PISTA}: {self.populacao_size} cars, {self.algoritmo.titulo.lower()}. '
              f'Goal: {CONFIG["simulacao"]["voltas_objetivo"]} laps. Press h in the window for help.')
        try:
            self.fig.canvas.manager.set_window_title(f'Neural Network Circuit Game - {_NOME_PISTA}')
        except AttributeError:
            pass
        try:
            w = self.fig.canvas.manager.window
            w.geometry('1700x1000+40+20')
            w.minsize(1280, 800)
            w.update()
        except Exception:
            try:
                w = self.fig.canvas.manager.window
                w.resize(1700, 1000)
                w.setMinimumSize(1280, 800)
            except Exception:
                pass

        self._preparar_fundo()
        self._bg_refresh_pending = True

        timer = self.fig.canvas.new_timer(interval=0)
        timer.add_callback(self.atualizar_visualizacao)
        timer.start()
        plt.show()
