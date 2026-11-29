"""Entrada compatível para a nova avaliação. Ver README.md e docs/IDENTIDADES.md."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from geral.galeria import Galeria

if __name__ == '__main__':
    cmd = sys.argv[1] if len(sys.argv)>1 else ''
    if cmd in ('listar','remover','limpar'):
        gal=Galeria.load('clusters')
        if cmd=='listar':
            for name,E in gal.people.items(): print(f'{name}: {len(E)} descritores')
        elif cmd=='limpar':
            gal.clear();gal.save();print('Galeria eliminada')
        else:
            if len(sys.argv)!=3: raise SystemExit('Uso: python geral/identidade.py remover NOME')
            print('Removido' if gal.remove(sys.argv[2]) else 'Não existe');gal.save()
    else:
        from geral.avaliacao_identidade import main
        main()
