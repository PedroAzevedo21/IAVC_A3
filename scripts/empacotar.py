"""Pacote público conservador: sem pesos, dados biométricos ou resultados pessoais."""
import argparse
import zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output',type=Path,default=ROOT.parent/'Entrega_Publica.zip')
    a=ap.parse_args();a.output.parent.mkdir(parents=True,exist_ok=True)
    prefixes=('data/','resultados_sistema/','geral/resultados/identidade/')
    with zipfile.ZipFile(a.output,'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(ROOT.rglob('*')):
            if not p.is_file():continue
            rel=p.relative_to(ROOT).as_posix()
            if any(part in ('.venv','__pycache__','.git','faceregognition') for part in p.parts):continue
            if rel.startswith(prefixes) or p.suffix.lower() in ('.onnx','.pt','.npz','.npy','.mp4','.avi','.zip','.log'):continue
            if rel=='geral/resultados/config.json':
                z.writestr('IAVC_Face/'+rel,'{"modelo":"multitarefa","limiar_identidade":0.4,"limiar_genero":0.75,"limiar_expressao":0.45,"origem_limiar":"provisorio"}\n')
            elif p.resolve()!=a.output.resolve():z.write(p,'IAVC_Face/'+rel)
    print(a.output)

if __name__=='__main__':main()
