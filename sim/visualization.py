"""Janela do simulador: pista, carros e painéis, desenhados com matplotlib.

O que não muda durante uma geração (pista, trilhas, gráfico, painel do algoritmo) é desenhado uma vez e
guardado como fundo. A cada quadro só os carros e os valores ao vivo são desenhados por cima (blit).

Textos em várias linhas são empilhados em pontos, não em fração do eixo: com a escala de tela do Windows
em 125% ou 150% as fontes crescem e a janela não, e o espaço entre linhas precisa crescer junto.
"""

import logging
import textwrap

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib import font_manager
from matplotlib.patches import Rectangle, Polygon, PathPatch
from matplotlib.path import Path as MplPath
from matplotlib.transforms import Affine2D, ScaledTranslation
from matplotlib.collections import PolyCollection, LineCollection
from matplotlib.ticker import MaxNLocator

from .track import CONFIG, _CENTERLINE, _TRACK_XLIM, _TRACK_YLIM, _NOME_PISTA, gerar_contornos_pista
from .simulation import SimuladorBase
from .algorithms import ALGORITMOS, ORDEM

T = CONFIG['tema']
_COR_ORIGEM = CONFIG['cores_origem']
_ENTRELINHA = 1.5  # altura de uma linha, em múltiplos do tamanho da fonte

# A pista usa aspecto 1:1 e preenche o espaço ajustando os limites; o matplotlib avisa disso a cada
# redesenho do fundo, sem nada de errado.
logging.getLogger('matplotlib.axes._base').setLevel(logging.ERROR)


def _rgba(cor, alpha):
    r, g, b, _ = mcolors.to_rgba(cor)
    return (r, g, b, alpha)


def _fonte():
    disponiveis = {f.name for f in font_manager.fontManager.ttflist}
    for nome in ('Segoe UI', 'Inter', 'Helvetica Neue', 'Arial'):
        if nome in disponiveis:
            return nome
    return 'DejaVu Sans'


class SimuladorAprendizado(SimuladorBase):
    VELOCIDADES = (1, 2, 4, 8, 16, 32)  # passos de simulação por quadro desenhado
    ESCALA_CARRO = 1.7  # carros desenhados maiores que o tamanho físico, para aparecerem no vídeo
    ZOOM_MAX = 10.0
    ZOOM_SEGUIR = 4.0

    def __init__(self, algoritmo='genetico'):
        super().__init__(algoritmo)

        self._bg = None
        self._bg_refresh_pending = False
        self._frame_count = 0
        self._resumo = None  # uma linha com o resultado da geração anterior
        self._help_visible = False
        self._pular_geracao = False
        self.pausado = False
        self.idx_velocidade = 0
        self.mostrar_sensores = CONFIG['visualizacao']['mostrar_sensores']
        self.mostrar_trilhas = True
        self.mostrar_batidas = False
        self._vista = None  # None = pista inteira; senão (centro x, centro y, zoom)
        self.seguir = False  # câmera acompanha o líder
        self._zoom_seguir = self.ZOOM_SEGUIR
        self._camera = None
        self._botao_seguir = None
        self._botao_rodar = None
        self._confirmar = None  # algoritmo do reinício esperando confirmação
        self._botoes_dialogo = []
        # painel de eventos: último quadro desenhado em que cada evento aconteceu com o líder
        self._eventos_lider = None
        self._eventos_vistos = {}

        # as teclas são todas do simulador; sem barra de ferramentas nem atalhos do matplotlib
        for chave in [k for k in plt.rcParams if k.startswith('keymap.')]:
            plt.rcParams[chave] = []
        plt.rcParams['toolbar'] = 'None'
        plt.rcParams['font.family'] = [_fonte(), 'DejaVu Sans']

        # a pista fica num cartão próprio, mais claro que a janela onde estão os painéis
        self.fig = plt.figure(figsize=(16, 10), facecolor=T['janela'])
        self.ax_pista = self.fig.add_axes([0.012, 0.325, 0.976, 0.66])
        # da esquerda para a direita: progresso, algoritmo, rede do líder, o que a rede manda e o que isso rende
        gs = self.fig.add_gridspec(1, 5, width_ratios=[1.0, 1.45, 0.9, 0.95, 1.15], wspace=0.3,
                                   left=0.04, right=0.975, top=0.25, bottom=0.045)
        self.ax_grafico = self.fig.add_subplot(gs[0])
        self.ax_algo = self.fig.add_subplot(gs[1])
        self.ax_rede = self.fig.add_subplot(gs[2])
        self.ax_comandos = self.fig.add_subplot(gs[3])
        self.ax_eventos = self.fig.add_subplot(gs[4])

        self._precomputar_geometria_pista()

        self.fig.canvas.mpl_connect('key_press_event', self.on_key_press)
        self.fig.canvas.mpl_connect('close_event', self.on_close)
        self.fig.canvas.mpl_connect('scroll_event', self.on_scroll)
        self.fig.canvas.mpl_connect('button_press_event', self.on_click)
        self.fig.canvas.mpl_connect('resize_event', self.on_resize)

        self.iniciar_tentativa()

    # --- teclado e mouse ---

    def on_key_press(self, event):
        tecla = event.key
        if self._confirmar is not None:
            if tecla in ('enter', 'y'):
                self.reiniciar(self._confirmar)
            elif tecla in ('escape', 'n'):
                self._confirmar = None
            return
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
        elif tecla == 'r':
            self.pedir_reinicio(self.algoritmo.chave)
        elif tecla in ('1', '2', '3', '4'):
            self.pedir_reinicio(ORDEM[int(tecla) - 1])

    def pedir_reinicio(self, algoritmo):
        """Recomeçar apaga o treino em andamento, então pergunta antes; com o treino terminado, não há o que perder."""
        if self.vencedor is not None:
            self.reiniciar(algoritmo)
        else:
            self._confirmar = algoritmo
            self._help_visible = False

    def alternar_seguir(self):
        """Liga ou desliga a câmera que acompanha o líder de perto."""
        self.seguir = not self.seguir
        self._camera = None
        if not self.seguir:
            self._vista = None
        self._bg_refresh_pending = True

    def on_click(self, event):
        if self._confirmar is not None:
            # com a pergunta aberta só os botões dela respondem
            for caixa, acao in self._botoes_dialogo:
                if caixa.contains(event.x, event.y):
                    acao()
                    return
            return
        for botao, acao in [(self._botao_seguir, self.alternar_seguir),
                            (self._botao_rodar, lambda: self.pedir_reinicio(self.algoritmo.chave))]:
            if botao is not None and botao.get_bbox_patch().get_window_extent().contains(event.x, event.y):
                acao()
                return

    def _cancelar_reinicio(self):
        self._confirmar = None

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

    def on_resize(self, event):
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
        self._resumo = None
        self._confirmar = None
        self.pausado = False
        self.iniciar_tentativa()
        self._bg_refresh_pending = True

    def on_close(self, event):
        self.parar_animacao = True

    # --- ajudantes de desenho ---

    @staticmethod
    def _blit(ax, artista):
        if isinstance(artista, Rectangle) or isinstance(artista, Polygon):
            ax.add_patch(artista)
        elif isinstance(artista, (LineCollection, PolyCollection)):
            ax.add_collection(artista)
        ax.draw_artist(artista)
        artista.remove()

    def _pilha(self, ax, x, y, linhas, ha='left', blit=False, placa=False, recuo=0.0):
        """Escreve linhas (texto, tamanho, cor, peso) uma abaixo da outra a partir de (x, y) do eixo.

        Devolve quantos pontos desceu, para quem continuar escrevendo embaixo.
        """
        desce = -recuo
        for texto, tam, cor, peso in linhas:
            t = ax.annotate(texto, (x, y), xycoords='axes fraction', xytext=(0, desce),
                            textcoords='offset points', ha=ha, va='top', fontsize=tam, color=cor,
                            fontweight=peso, zorder=30, annotation_clip=False)
            if placa and self._vista is not None:
                # com zoom a pista passa por baixo do texto; a placa da cor do fundo mantém a leitura
                t.set_bbox(dict(boxstyle='square,pad=0.25', facecolor=T['fundo'], edgecolor='none', alpha=0.88))
            if blit:
                ax.draw_artist(t)
                t.remove()
            desce -= tam * _ENTRELINHA
        return -desce

    def _deslocado(self, ax, x, y, dx_pt, dy_pt):
        """Transformação para um ponto (x, y) do eixo deslocado em pontos."""
        return ax.transAxes + ScaledTranslation(dx_pt / 72, dy_pt / 72, self.fig.dpi_scale_trans), (x, y)

    def _barra(self, ax, x, y, largura, altura, cor, alpha=1.0):
        self._blit(ax, Rectangle((x, y), largura, altura, transform=ax.transAxes, facecolor=cor,
                                 edgecolor='none', alpha=alpha, clip_on=False, zorder=29))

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
        # sem axis('off'): o retângulo do fundo precisa ser desenhado quando a câmera segue o líder,
        # e a borda é o contorno do cartão da pista
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_color(T['linha'])
            spine.set_linewidth(1.0)
            spine.set_zorder(35)

        ax.add_patch(PathPatch(self._track_path, facecolor=T['asfalto'], edgecolor='none', zorder=1))
        self._desenhar_largada(ax)

        if self.mostrar_batidas and self.batidas:
            bx, by = np.array(self.batidas).T
            ax.scatter(bx, by, s=6, marker='x', c=T['batida'], alpha=0.22, linewidths=0.7, zorder=4)
        if self.mostrar_trilhas and self.trilhas:
            # caminho do melhor carro de cada uma das últimas gerações; a mais recente mais forte
            n = len(self.trilhas)
            for k, (_, xs, ys) in enumerate(self.trilhas):
                peso = (k + 1) / n
                ax.plot(xs, ys, color=T['trilha'], linewidth=0.5 + 1.0 * peso,
                        alpha=0.04 + 0.30 * peso ** 2, zorder=4, solid_capstyle='round')

        rotulo = 'following the leader  (f)' if self.seguir else 'follow the leader  (f)'
        self._botao_seguir = self._botao(ax, rotulo, (0.98, 0.975), (-4, -30), 'top')
        self._botao_rodar = self._botao(ax, 'run again  (r)', (0.98, 0.025), (-4, 4), 'bottom')

        self._desenhar_painel_algoritmo()
        self._desenhar_grafico()
        self._preparar_rede()
        self._preparar_comandos()
        self._painel_vazio(self.ax_eventos, 'Events')
        self.fig.canvas.draw()
        self._bg = self.fig.canvas.copy_from_bbox(self.fig.bbox)

    def _botao(self, ax, rotulo, xy, desloc, va, ligado=False, ha='right', zorder=20, transf=None):
        """Texto com moldura que responde ao clique; ligado = cores invertidas."""
        return ax.annotate(
            rotulo, xy, xycoords=transf or 'axes fraction', xytext=desloc, textcoords='offset points',
            ha=ha, va=va, fontsize=9.5, fontweight='bold', zorder=zorder, annotation_clip=False,
            color=T['fundo'] if ligado else T['tinta'],
            bbox=dict(boxstyle='square,pad=0.5', facecolor=T['tinta'] if ligado else T['fundo'],
                      edgecolor=T['tinta'], linewidth=1.0))

    def _desenhar_largada(self, ax):
        lg = CONFIG['linha_largada']
        giro = Affine2D().rotate_deg_around(lg['x'], lg['y'], lg['angulo']) + ax.transData
        for xy, w, h, cor in self._zebras:
            p = Rectangle(xy, w, h, facecolor=cor, edgecolor='none', zorder=5)
            p.set_transform(giro)
            ax.add_patch(p)

        cl = _CENTERLINE
        n = len(cl)
        i0 = int(np.argmin(np.hypot(cl[:, 0] - lg['x'], cl[:, 1] - lg['y'])))
        d = cl[(i0 + 1) % n] - cl[i0 - 1]
        normal = np.array([-d[1], d[0]]) / (np.hypot(*d) or 1.0)
        p = cl[i0] - normal * (lg['largura'] / 2 + 1.5)
        ax.text(p[0], p[1], 'start', fontsize=9.5, fontweight='bold', color=T['tinta'], ha='center',
                va='center', zorder=6, clip_on=True)

    # --- painéis de baixo (parte fixa) ---

    def _titulo(self, ax, texto):
        ax.annotate(texto, (0, 1), xycoords='axes fraction', xytext=(0, 12), textcoords='offset points',
                    fontsize=11, fontweight='bold', color=T['tinta'], va='bottom', ha='left',
                    annotation_clip=False)

    def _painel_vazio(self, ax, titulo):
        ax.clear()
        ax.set_facecolor(T['janela'])
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis('off')
        self._titulo(ax, titulo)

    def _desenhar_grafico(self):
        ax = self.ax_grafico
        ax.clear()
        ax.set_facecolor(T['janela'])
        self._titulo(ax, 'Best car, in laps')
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.tick_params(colors=T['texto3'], labelsize=8.5, length=0, pad=5)
        ax.grid(True, axis='y', color=T['linha'], linewidth=0.6)
        ax.set_axisbelow(True)
        ax.yaxis.set_major_locator(MaxNLocator(4, steps=[1, 2, 5, 10]))
        ax.xaxis.set_major_locator(MaxNLocator(6, integer=True))

        hist = self.historico_dist_melhor
        if not hist:
            ax.set_xlim(1, 20)
            ax.set_ylim(0, 1.1)
            ax.text(0.5, 0.5, 'appears after the first generation', transform=ax.transAxes,
                    fontsize=9.5, color=T['texto3'], ha='center', va='center')
            return

        inicio = max(0, len(hist) - 200)
        gens = np.arange(inicio + 1, len(hist) + 1)
        melhor = np.array(hist[inicio:])
        ax.plot(gens, melhor, color=T['tinta'], linewidth=2.0, solid_capstyle='round')
        ax.set_xlim(inicio + 1, max(inicio + 20, len(hist) + 1))
        ax.set_ylim(0, max(1.1, melhor.max() * 1.15))
        ax.axhline(1.0, color=T['lider'], linewidth=0.9, linestyle=(0, (2, 3)))
        ax.annotate('1 lap', (1, 1.0), xycoords=('axes fraction', 'data'), xytext=(4, 0),
                    textcoords='offset points', fontsize=8.5, color=T['lider'], va='center',
                    annotation_clip=False)

    def _desenhar_painel_algoritmo(self):
        ax = self.ax_algo
        algo = self.algoritmo
        self._painel_vazio(ax, algo.titulo)
        # quebra o texto pela largura do painel, que muda com a janela e com a escala do Windows
        largura_pt = ax.get_position().width * self.fig.get_figwidth() * 72
        linhas = textwrap.wrap(' '.join(algo.resumo), max(24, int(largura_pt / (9.0 * 0.5))))
        desceu = self._pilha(ax, 0, 1, [(linha, 9.0, T['texto2'], 'normal') for linha in linhas])

        # cor de cada carro em duas colunas, para caber mesmo com fonte grande
        for k, (tipo, rotulo) in enumerate(algo.legenda):
            x = 0.0 if k % 2 == 0 else 0.52
            dy = -(desceu + 10 + (k // 2) * 9.5 * _ENTRELINHA)
            transf, xy = self._deslocado(ax, x, 1, 5, dy - 6)
            ax.plot(*xy, marker='^', markersize=8, color=_COR_ORIGEM[tipo], markeredgecolor=T['janela'],
                    transform=transf, clip_on=False)
            ax.annotate(rotulo, (x, 1), xycoords='axes fraction', xytext=(16, dy), textcoords='offset points',
                        fontsize=9.5, color=T['tinta'], va='top', annotation_clip=False)

    def _preparar_rede(self):
        self._painel_vazio(self.ax_rede, "Leader's neural network")
        ax = self.ax_rede
        x_in, x_hid, x_out = self._xs_rede()
        for x, rotulo in [(x_in, 'sensors'), (x_hid, 'hidden')]:
            ax.annotate(rotulo, (x, 0), xycoords='axes fraction', xytext=(0, -6), textcoords='offset points',
                        fontsize=8.5, color=T['texto3'], ha='center', va='top', annotation_clip=False)
        for y, rotulo in zip(self._ys_rede()[2], ['steer', 'gas']):
            ax.annotate(rotulo, (x_out, y), xycoords='axes fraction', xytext=(10, 0), textcoords='offset points',
                        fontsize=9.5, color=T['texto2'], ha='left', va='center', annotation_clip=False)

    @staticmethod
    def _xs_rede():
        return 0.08, 0.45, 0.80

    @staticmethod
    def _ys_rede():
        return np.linspace(0.95, 0.05, 8), np.linspace(0.98, 0.02, 14), np.array([0.70, 0.30])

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

        if not (self.pausado or self._confirmar) or self._pular_geracao:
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
                    self._anotar_eventos()
                    if acabou:
                        break

            if acabou and self.vencedor is None:
                self.evoluir_geracao()
                self._montar_resumo()
                self.iniciar_tentativa()
                self._bg_refresh_pending = True
                return

        self._frame_count += 1
        vivos = [i for i, c in enumerate(self.carrinhos) if c.vivo]
        lider = max(vivos, key=lambda i: self.carrinhos[i].pontos_acumulados) if vivos else None

        self.fig.canvas.restore_region(self._bg)
        if self.seguir and lider is not None:
            alvo = np.array([self.carrinhos[lider].x, self.carrinhos[lider].y])
            # a câmera persegue o líder com atraso, para a troca de líder não dar um salto;
            # o atraso é por passo de simulação, senão em 8x o carro sai da tela
            k = 1 - 0.88 ** self.VELOCIDADES[self.idx_velocidade]
            self._camera = alvo if self._camera is None else self._camera + (alvo - self._camera) * k
            self._vista = (self._camera[0], self._camera[1], self._zoom_seguir)
            self._aplicar_vista()
            self.ax_pista.draw(self.fig.canvas.get_renderer())

        self._renderizar_carros(lider)
        self._renderizar_textos_pista(len(vivos))
        self._renderizar_rede(lider)
        self._renderizar_comandos(lider)
        self._renderizar_eventos(lider)
        self.fig.canvas.blit(self.fig.bbox)

    def _montar_resumo(self):
        r = self.resumo_geracao
        if r['voltas']:
            feito = f'finished {r["voltas"]} lap{"s" if r["voltas"] > 1 else ""}'
        else:
            feito = f'got {r["dist_melhor"]:.0%} of a lap'
        self._resumo = f'Generation {r["geracao"]}: best car {feito}'

    # --- carros ---

    def _triangulo(self, c, tamanho):
        rad = np.radians(c.angulo)
        dx, dy = tamanho * np.cos(rad), tamanho * np.sin(rad)
        px, py = -tamanho * 0.5 * np.sin(rad), tamanho * 0.5 * np.cos(rad)
        return [[c.x + dx, c.y + dy], [c.x - dx + px, c.y - dy + py], [c.x - dx - px, c.y - dy - py]]

    def _renderizar_carros(self, lider):
        """Mortos viram um x; vivos têm a cor de onde a rede veio; o líder tem a cor de destaque."""
        ax = self.ax_pista
        tamanho = CONFIG['carros']['tamanho'] * self._escala_carro() * 0.8

        mortos = [(c.x, c.y) for c in self.carrinhos if not c.vivo]
        if mortos:
            mx, my = zip(*mortos)
            sc = ax.scatter(mx, my, marker='x', c=T['batida'], s=12, linewidths=0.9, alpha=0.4, zorder=9)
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
                                          linewidths=0.9, alpha=0.4, zorder=11))
            perto = np.asarray(sensores[:7]) < 0.15
            pts = ax.scatter(fins[:, 0], fins[:, 1], s=10, zorder=11,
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
                          ha=ha, va=va, fontsize=9, fontweight='bold', color=T['sobre_lider'], zorder=31,
                          bbox=dict(boxstyle='square,pad=0.3', facecolor=T['lider'], edgecolor='none'))
        ax.draw_artist(tag)
        tag.remove()

    # --- textos sobre a pista ---

    def _renderizar_textos_pista(self, vivos):
        ax = self.ax_pista
        linhas = [(f'Generation {self.geracao + 1}', 19, T['tinta'], 'bold'),
                  (f'{vivos} of {self.populacao_size} cars still driving', 11, T['texto2'], 'normal')]
        if self._resumo:
            linhas.append((self._resumo, 11, T['texto2'], 'normal'))
        if self.pausado:
            linhas.append(('paused, space to resume', 10, T['alerta'], 'bold'))
        elif self.idx_velocidade:
            linhas.append((f'{self.VELOCIDADES[self.idx_velocidade]}x speed', 10, T['texto3'], 'normal'))
        self._pilha(ax, 0.02, 0.975, linhas, blit=True, placa=True)
        self._pilha(ax, 0.98, 0.975, [(_NOME_PISTA, 13, T['tinta'], 'bold')], ha='right', blit=True,
                    placa=True, recuo=4)

        dica = ax.annotate('h  help and keys', (0.02, 0.025), xycoords='axes fraction', ha='left',
                           va='bottom', fontsize=9.5, color=T['texto3'], zorder=30)
        ax.draw_artist(dica)
        dica.remove()

        if self._help_visible:
            self._renderizar_ajuda(ax)
        if self._confirmar is not None:
            self._renderizar_confirmacao(ax)

    def _renderizar_confirmacao(self, ax):
        """Caixa no meio da pista; o treino fica parado até a resposta."""
        cx, cy = ax.transAxes.transform((0.5, 0.5))
        em_pontos = Affine2D().scale(1 / 72) + self.fig.dpi_scale_trans + Affine2D().translate(cx, cy)
        self._blit(ax, Rectangle((-185, -62), 370, 132, transform=em_pontos, facecolor=T['janela'],
                                 edgecolor=T['linha'], linewidth=1.0, clip_on=False, zorder=40))
        mesmo = self._confirmar == self.algoritmo.chave
        titulo = 'Restart training?' if mesmo else f'Switch to {ALGORITMOS[self._confirmar].titulo.lower()}?'
        for texto, y, tam, cor, peso in [
                (titulo, 44, 15, T['tinta'], 'bold'),
                ('This run is lost and training starts again', 16, 10.5, T['texto2'], 'normal'),
                ('from generation 1.', 0, 10.5, T['texto2'], 'normal')]:
            t = ax.annotate(texto, (0, 0), xycoords=em_pontos, xytext=(0, y), textcoords='offset points',
                            ha='center', va='center', fontsize=tam, color=cor, fontweight=peso, zorder=41,
                            annotation_clip=False)
            ax.draw_artist(t)
            t.remove()

        self._botoes_dialogo = []
        for rotulo, dx, ha, ligado, acao in [
                ('restart  (enter)', -8, 'right', True, lambda: self.reiniciar(self._confirmar)),
                ('cancel  (esc)', 8, 'left', False, self._cancelar_reinicio)]:
            b = self._botao(ax, rotulo, (0, 0), (dx, -36), 'center', ligado=ligado, ha=ha, zorder=42,
                            transf=em_pontos)
            ax.draw_artist(b)
            self._botoes_dialogo.append((b.get_bbox_patch().get_window_extent(), acao))
            b.remove()

    def _renderizar_ajuda(self, ax):
        self._barra(ax, 0, 0, 1, 1, T['fundo'], alpha=0.96)
        esquerda = [
            ('How to watch', [
                'Each triangle is a car driven by its own small',
                'neural network. All 80 drive at once. When the',
                'last one stops, the algorithm uses their scores',
                'to build the next 80.',
            ]),
            ('On the track', [
                'car colour: where its network came from',
                'car with a ring: the leader',
                "white rays: the leader's sensors (red = wall close)",
                'light lines: best car of the last generations',
            ]),
            ('Under the track', [
                "AI commands: steering, throttle and speed of the leader",
                'events: what is earning or costing it points now',
            ]),
        ]
        teclas = [('r', 'run again from generation 1'), ('1 - 4', 'switch algorithm (both ask first)'), ('space', 'pause'), ('+  -', 'speed'),
                  ('n', 'finish this generation now'), ('f', 'follow the leader'),
                  ('scroll', 'zoom;  0 shows the whole track'), ('s  t  d', 'sensors, trails, crash marks'),
                  ('h', 'close this help'), ('q', 'quit')]

        desceu = 0.0
        for titulo, linhas in esquerda:
            desceu = self._pilha(ax, 0.16, 0.86, [(titulo, 13, T['tinta'], 'bold')], blit=True, recuo=desceu)
            desceu = self._pilha(ax, 0.16, 0.86, [(t, 10.5, T['texto2'], 'normal') for t in linhas],
                                 blit=True, recuo=desceu) + 12
        desceu = self._pilha(ax, 0.56, 0.86, [('Keys', 13, T['tinta'], 'bold')], blit=True)
        for tecla, texto in teclas:
            self._pilha(ax, 0.56, 0.86, [(tecla, 10.5, T['tinta'], 'bold')], blit=True, recuo=desceu)
            t = ax.annotate(texto, (0.56, 0.86), xycoords='axes fraction', xytext=(62, -desceu),
                            textcoords='offset points', va='top', fontsize=10.5, color=T['texto2'], zorder=30)
            ax.draw_artist(t)
            t.remove()
            desceu += 10.5 * _ENTRELINHA

    # --- rede do líder (parte ao vivo) ---

    def _renderizar_rede(self, lider):
        ax = self.ax_rede
        if lider is None:
            return
        rede = self.cerebros[lider]
        s = np.clip(getattr(self.carrinhos[lider], '_cached_sensores', np.zeros(8)), 0.0, 1.0)
        oculta, saida = rede.ativacoes(s)
        x_in, x_hid, x_out = self._xs_rede()
        y_in, y_hid, y_out = self._ys_rede()

        segs, cores = [], []
        for pesos, xa, ya, xb, yb, corte in [(rede.W1, x_in, y_in, x_hid, y_hid, 0.2),
                                             (rede.W2, x_hid, y_hid, x_out, y_out, 0.1)]:
            maximo = max(np.abs(pesos).max(), 1e-6)
            for i, j in zip(*np.nonzero(np.abs(pesos) / maximo >= corte)):
                w = pesos[i, j] / maximo
                segs.append([(xa, ya[i]), (xb, yb[j])])
                cores.append(_rgba(T['peso_pos'] if w > 0 else T['peso_neg'], 0.10 + 0.5 * abs(w)))
        self._blit(ax, LineCollection(segs, colors=cores, linewidths=0.8, transform=ax.transAxes, zorder=2))

        for xs, ys, valores, tam in [(x_in, y_in, s, 30), (x_hid, y_hid, oculta, 22), (x_out, y_out, saida, 70)]:
            cores = [_rgba(T['tinta'], 0.12 + 0.88 * float(v)) for v in valores]
            sc = ax.scatter([xs] * len(ys), ys, s=tam, c=cores, edgecolors=T['tinta'], linewidths=0.5,
                            transform=ax.transAxes, zorder=5, clip_on=False)
            ax.draw_artist(sc)
            sc.remove()

    # --- comandos e eventos do líder ---

    # barras do painel de comandos, em fração da altura do painel
    _Y_VOLANTE, _Y_ACELERADOR, _Y_PEDAL, _Y_VELOCIDADE, _ALTURA_BARRA = 0.75, 0.45, 0.32, 0.0, 0.09
    EVENTO_QUADROS = 12  # um evento fica aceso alguns quadros, senão some antes de dar para ler

    def _texto(self, ax, x, y, texto, tam, cor, ha='left', va='top', peso='normal', dy=0.0, blit=False):
        t = ax.annotate(texto, (x, y), xycoords='axes fraction', xytext=(0, dy), textcoords='offset points',
                        ha=ha, va=va, fontsize=tam, color=cor, fontweight=peso, zorder=30, annotation_clip=False)
        if blit:
            ax.draw_artist(t)
            t.remove()
        return t

    @staticmethod
    def _limiar_devagar(carro):
        """Fração da velocidade máxima abaixo da qual o carro perde pontos (só depois da 1ª volta)."""
        if carro.voltas_completas == 0:
            return 0.0
        pen = CONFIG['penalidades']
        return min(0.9, pen['limiar_devagar_inicial'] + (carro.voltas_completas - 1) * pen['incremento_limiar_devagar'])

    def _preparar_comandos(self):
        ax = self.ax_comandos
        self._painel_vazio(ax, 'AI commands')
        h = self._ALTURA_BARRA
        for y, rotulo in [(self._Y_VOLANTE, 'steering'), (self._Y_ACELERADOR, 'throttle'),
                          (self._Y_VELOCIDADE, 'speed')]:
            self._texto(ax, 0, y + h, rotulo, 8.5, T['texto3'], va='bottom', dy=3)
            ax.add_patch(Rectangle((0, y), 1, h, transform=ax.transAxes, facecolor=T['linha'],
                                   edgecolor='none', clip_on=False))
        # meio do volante e divisória entre acelerar e frear
        ax.add_patch(Rectangle((0.497, self._Y_VOLANTE), 0.006, h, transform=ax.transAxes,
                               facecolor=T['texto3'], edgecolor='none', clip_on=False))
        ax.add_patch(Rectangle((0.499, self._Y_PEDAL - 0.05), 0.002, 0.1, transform=ax.transAxes,
                               facecolor=T['linha'], edgecolor='none', clip_on=False))

    def _renderizar_comandos(self, lider):
        if lider is None:
            return
        ax = self.ax_comandos
        c = self.carrinhos[lider]
        volante, acelerador = float(c.ultima_acao[0]), float(c.ultima_acao[1])
        acelera = acelerador >= 0.5
        h = self._ALTURA_BARRA

        y = self._Y_VOLANTE
        ponta = 0.5 + 0.5 * float(np.clip(volante, -1.0, 1.0))
        self._barra(ax, min(0.5, ponta), y, abs(ponta - 0.5), h, T['texto2'], alpha=0.8)
        self._barra(ax, ponta - 0.006, y - 0.025, 0.012, h + 0.05, T['tinta'])
        self._texto(ax, 1, y + h, f'{volante:+.2f}', 8.5, T['texto2'], ha='right', va='bottom', dy=3, blit=True)

        y = self._Y_ACELERADOR
        self._barra(ax, 0, y, float(np.clip(acelerador, 0.0, 1.0)), h, T['gas'] if acelera else T['freio'], 0.9)
        self._texto(ax, 1, y + h, f'{acelerador:.2f}', 8.5, T['texto2'], ha='right', va='bottom', dy=3, blit=True)
        for x, rotulo, ligado, cor in [(0.25, 'GAS', acelera, T['gas']), (0.75, 'BRAKE', not acelera, T['freio'])]:
            self._texto(ax, x, self._Y_PEDAL, rotulo, 8.5, cor if ligado else T['texto3'], ha='center',
                        va='center', peso='bold', blit=True)

        y = self._Y_VELOCIDADE
        vel = c.velocidade / CONFIG['carros']['velocidade_max']
        limiar = self._limiar_devagar(c)
        self._barra(ax, 0, y, float(np.clip(vel, 0.0, 1.0)), h, T['freio'] if vel < limiar else T['gas'], 0.9)
        if limiar > 0:
            # abaixo desta marca o carro perde pontos por andar devagar
            self._barra(ax, limiar - 0.004, y - 0.025, 0.008, h + 0.05, T['batida'])
        self._texto(ax, 1, y + h, f'{vel:.0%}', 8.5, T['texto2'], ha='right', va='bottom', dy=3, blit=True)

    def _anotar_eventos(self):
        """Guarda o quadro em que cada evento do líder aconteceu; em velocidade alta, vários passos passam
        entre dois quadros desenhados e um evento de um passo só (a volta, por exemplo) se perderia."""
        if self._eventos_lider is None:
            return
        for chave, ligado in self.carrinhos[self._eventos_lider].estado_frame.items():
            if ligado:
                self._eventos_vistos[chave] = self._frame_count

    def _renderizar_eventos(self, lider):
        if lider is None:
            return
        if lider != self._eventos_lider:
            self._eventos_lider = lider
            self._eventos_vistos = {}
        self._anotar_eventos()

        ax = self.ax_eventos
        c = self.carrinhos[lider]
        rec, pen = CONFIG['recompensas'], CONFIG['penalidades']
        antes = c.voltas_completas == 0  # velocidade, parede e lentidão só contam depois da 1ª volta
        extra = (c.voltas_completas - 1) * pen['agravante_por_volta'] if not antes else 0.0
        limiar = self._limiar_devagar(c)
        linhas = [
            ('rapido', 'Speed', T['gas'], f"+{rec['peso_velocidade'] + extra:.1f}/fr",
             f'above {limiar:.0%} of top speed', antes),
            ('volta', 'Lap done', T['gas'], f"+{rec['recompensa_volta']:.0f}", 'completed a lap', False),
            ('parede', 'Wall', T['freio'], f"−{pen['penalidade_parede_proxima']:.0f}",
             'too close to a wall', antes),
            ('contramao', 'Wrong way', T['alerta'] if antes else T['freio'],
             'freeze' if antes else f"−{pen['penalidade_contramao']:.0f}", 'driving backwards', False),
            ('devagar', 'Too slow', T['alerta'], f"−{pen['peso_devagar_pos_volta'] + extra:.1f}/fr",
             f'below {limiar:.0%} of top speed', antes),
        ]
        n = len(linhas)
        for k, (chave, nome, cor, valor, descricao, travado) in enumerate(linhas):
            if travado:
                valor, descricao = '-', 'counts after the first lap'
            visto = self._eventos_vistos.get(chave)
            ligado = not travado and visto is not None and self._frame_count - visto <= self.EVENTO_QUADROS
            topo = 1 - k / n
            self._barra(ax, 0, topo - 0.78 / n, 0.014, 0.78 / n, cor if ligado else T['linha'])
            self._texto(ax, 0.06, topo, nome, 8.5, T['tinta'] if ligado else T['texto2'],
                        peso='bold' if ligado else 'normal', blit=True)
            self._texto(ax, 0.06, topo, descricao, 7, T['texto3'], dy=-10.5, blit=True)
            self._texto(ax, 1, topo, valor, 8.5, cor if ligado else T['texto3'], ha='right',
                        peso='bold' if ligado else 'normal', blit=True)

    # --- fim do treino e início ---

    def _mostrar_tela_resultado(self, dados):
        ax = self.ax_pista
        ax.add_patch(Rectangle((0, 0), 1, 1, transform=ax.transAxes, facecolor=T['fundo'], alpha=0.92,
                               zorder=40, clip_on=False))
        recorde = (f'{dados["record_melhor_volta_frames"]} frames'
                   if dados['record_melhor_volta_frames'] else '-')
        linhas = [
            ('Training complete', 26, T['tinta'], 'bold'),
            (f'Car #{dados["carro_vencedor"]} drove {dados["voltas_objetivo"]} laps in generation '
             f'{dados["geracao"]}, with {self.algoritmo.titulo.lower()}.', 13, T['tinta'], 'normal'),
            (f'Best lap: {recorde}. Results saved to resultados.json.', 11, T['texto2'], 'normal'),
            ('Run again (r) trains from scratch; keys 1-4 switch the algorithm. Q closes.', 11, T['texto2'],
             'normal'),
        ]
        # o botão de rodar de novo continua clicável por cima da tela final
        if self._botao_rodar is not None:
            self._botao_rodar.set_zorder(45)
        desce = 0.0
        for texto, tam, cor, peso in linhas:
            ax.annotate(texto, (0.5, 0.64), xycoords='axes fraction', xytext=(0, -desce),
                        textcoords='offset points', ha='center', va='top', fontsize=tam, color=cor,
                        fontweight=peso, zorder=41, annotation_clip=False)
            desce += tam * 1.7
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
