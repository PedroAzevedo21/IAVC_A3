"""Cria manifest e cópias locais a partir de origem/<pessoa>/[sessao_ou_rajada/]/*.jpg.
Grupos/pastas nunca atravessam partições. Fotografias soltas são grupos individuais.
Não produz evidência de independência entre sessões quando estas não existem.
"""
import argparse
import csv
import hashlib
import json
import random
import shutil
import sys
from pathlib import Path
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
EXT = {'.jpg','.jpeg','.png','.bmp','.webp'}


def decoded_hash(path):
    with Image.open(path) as img:
        img = ImageOps.exif_transpose(img).convert('RGB')
        return hashlib.sha256(str(img.size).encode()+img.tobytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('origem',type=Path)
    ap.add_argument('--output',type=Path,default=ROOT/'data'/'identidades')
    ap.add_argument('--consentimento-confirmado',action='store_true')
    ap.add_argument('--seed',type=int,default=42)
    ap.add_argument('--desconhecidos',nargs='*',default=[],help='nomes de pastas a reservar para desconhecidos externos; não entram no registo')
    a = ap.parse_args()
    if not a.consentimento_confirmado:
        ap.error('Confirmar autorização dos participantes com --consentimento-confirmado')
    if a.output.exists() and any(a.output.iterdir()):
        ap.error('Pasta de destino não vazia; usar outra pasta para preservar a divisão existente')
    if not a.origem.is_dir(): ap.error('Pasta de origem inexistente')
    a.output.mkdir(parents=True,exist_ok=True)
    rows, hashes, warnings = [],{},[]
    for person_dir in sorted(p for p in a.origem.iterdir() if p.is_dir() and not p.name.startswith('.')):
        person = person_dir.name
        groups = {}
        for file in sorted(person_dir.rglob('*')):
            if file.suffix.lower() not in EXT: continue
            h = decoded_hash(file)
            if h in hashes:
                if hashes[h] != person: raise ValueError('Mesma imagem associada a duas identidades')
                warnings.append(f'Duplicado removido em {person}: {file.name}'); continue
            hashes[h] = person
            rel = file.relative_to(person_dir)
            group = rel.parts[0] if len(rel.parts)>1 else h
            groups.setdefault(group,[]).append((file,h))
        if len(groups)<3:
            raise ValueError(f'{person}: são precisos ≥3 grupos independentes para registo/validação/teste; encontrados {len(groups)}')
        order = sorted(groups)
        random.Random(a.seed).shuffle(order)
        nr = max(1,int(len(order)*.5)); nv = max(1,int(len(order)*.25))
        for i,g in enumerate(order):
            split = ('validacao' if i<len(order)//2 else 'teste') if person in a.desconhecidos else ('registo' if i<nr else 'validacao' if i<nr+nv else 'teste')
            for file,h in groups[g]:
                dest = a.output/split/person/(h[:16]+file.suffix.lower())
                dest.parent.mkdir(parents=True,exist_ok=True)
                shutil.copy2(file,dest)
                session = g if len(file.relative_to(person_dir).parts)>1 else 'mesma_sessao_ou_desconhecida'
                rows.append(dict(path=dest.relative_to(a.output).as_posix(),person=person,split=split,group=g,
                                 sha256_pixels=h,session=session,pose='nao_anotado',distance='nao_anotado',
                                 lighting='constante',background='constante',occlusion='nao_anotado'))
    if not rows: raise ValueError('Não foram encontradas fotografias')
    with (a.output/'manifest.csv').open('w',newline='',encoding='utf-8') as fp:
        w=csv.DictWriter(fp,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    (a.output/'consentimento.json').write_text(json.dumps({'explicit_confirmation':True,'scope':'demonstracao_academica_local',
        'participants':sorted({r['person'] for r in rows}),'retention':'eliminar no fim do trabalho ou a pedido'},indent=2),encoding='utf-8')
    (a.output/'preparacao.json').write_text(json.dumps({'seed':a.seed,'warnings':warnings,'counts':{p:sum(r['split']==p for r in rows) for p in ('registo','validacao','teste')},
        'limitation':'Mesma luz/fundo: não permite concluir robustez a outras condições. Rever rajadas e quase duplicados antes de avaliar.'},indent=2,ensure_ascii=False),encoding='utf-8')
    print(a.output/'manifest.csv')
    print('Rever grupos, pose e distância no manifest antes de avaliar; não mudar a divisão depois de observar o teste.')


if __name__=='__main__': main()
