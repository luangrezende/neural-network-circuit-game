import json
from pathlib import Path

import pytest

PISTAS = sorted((Path(__file__).parent.parent / 'tracks').glob('*.json'))


@pytest.mark.parametrize('arquivo', PISTAS, ids=lambda p: p.stem)
def test_pista_valida(arquivo):
    pista = json.loads(arquivo.read_text(encoding='utf-8'))
    pts = pista['pontos_controle']
    assert len(pts) >= 4
    assert pts[0] == pts[-1], 'o circuito precisa ser fechado'
    assert pista['largura_pista'] > 0
    for chave in ('x', 'y', 'largura_linha', 'angulo_carro_graus', 'angulo_linha_graus'):
        assert chave in pista['largada']


def test_tem_interlagos_e_original():
    assert {'interlagos', 'original'} <= {p.stem for p in PISTAS}
