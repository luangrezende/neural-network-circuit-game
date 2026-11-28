import os
import sys

# A pista é escolhida na importação do pacote sim; os testes usam a original, que é a mais rápida.
os.environ['NNCG_TRACK'] = 'original'
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
