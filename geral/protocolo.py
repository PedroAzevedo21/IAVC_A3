"""Protocolo de identificação: calibração separada do teste, métricas e folds.
Módulo independente de OpenCV/ONNX, para testar a lógica sem dados pessoais.
"""
import numpy as np
from geral.galeria import Galeria


def threshold_for_far(scores, target=.01):
    scores = np.asarray(scores, dtype=np.float64)
    if scores.ndim != 1 or not len(scores) or not np.isfinite(scores).all():
        raise ValueError('Calibração exige scores de desconhecidos válidos e não vazios')
    if not 0 <= target < 1:
        raise ValueError('FAR alvo deve estar em [0,1[')
    # O matching usa >=; nextafter trata empates e score=1 sem falsa aceitação.
    values = np.unique(scores)
    candidates = np.r_[-1., np.nextafter(values, np.inf)]
    return next(float(t) for t in candidates if np.mean(scores >= t) <= target)


def score_records(gallery, records):
    """Registos incluem embedding=None para falha de deteção/qualidade.
    As falhas contam como Unknown, e são reportadas separadamente.
    """
    out = []
    for r in records:
        item = {k:v for k,v in r.items() if k != 'embedding'}
        e = r.get('embedding')
        if e is None:
            item.update(score=None, nearest=None, available=False)
        else:
            s = gallery.scores(e)[0]
            k = int(s.argmax())
            item.update(score=float(s[k]), nearest=gallery.names[k], available=True)
        item['known'] = r['person'] in gallery.names
        out.append(item)
    return out


def metrics(scored, threshold):
    known = [r for r in scored if r['known']]
    unknown = [r for r in scored if not r['known']]
    def accepted(r):
        return r['score'] is not None and r['score'] >= threshold
    def rate(n,d):
        return n/d if d else None
    correct = sum(accepted(r) and r['nearest'] == r['person'] for r in known)
    wrong = sum(accepted(r) and r['nearest'] != r['person'] for r in known)
    rejected = sum(not accepted(r) for r in known)
    fa = sum(accepted(r) for r in unknown)
    detected = [r for r in known if r['available']]
    return dict(n_known=len(known), n_unknown=len(unknown), correct=correct, wrong=wrong, rejected=rejected,
                false_accepts=fa, rank1=rate(sum(r['nearest']==r['person'] for r in detected),len(detected)),
                identification_rate=rate(correct,len(known)), frr=rate(rejected,len(known)),
                misidentification_rate=rate(wrong,len(known)), fnir=rate(rejected+wrong,len(known)),
                far=rate(fa,len(unknown)), unknown_rejection=rate(len(unknown)-fa,len(unknown)),
                coverage=rate(sum(r['available'] for r in scored),len(scored)),
                failed_known=sum(not r['available'] for r in known), failed_unknown=sum(not r['available'] for r in unknown))


def calibrate(gallery, validation, target=.01):
    scored = score_records(gallery, validation)
    unknown = [r['score'] for r in scored if not r['known'] and r['available']]
    if not any(r['known'] and r['available'] for r in scored):
        raise ValueError('Validação sem caras conhecidas utilizáveis')
    threshold = threshold_for_far(unknown,target)
    return threshold, metrics(scored,threshold)


def gallery_from(records, people, mode='clusters', count=0, seed=0):
    rng = np.random.default_rng(seed)
    values = {}
    for p in people:
        rows = [r['embedding'] for r in records if r['person']==p and r.get('embedding') is not None]
        if not rows:
            raise ValueError(f'Sem amostras de registo utilizáveis para {p}')
        E = np.asarray(rows)
        values[p] = E[rng.permutation(len(E))[:count]] if count else E
    return Galeria(values,mode)


def rotating_evaluation(records, modes=('media','clusters','vizinho'), target=.01):
    """Cada identidade fica fora da galeria numa ronda. Nunca escolhe limiar no teste."""
    people = sorted({r['person'] for r in records if r['split']=='registo'})
    if len(people) < 3:
        raise ValueError('São necessárias pelo menos 3 identidades para as rondas rotativas')
    reg = [r for r in records if r['split']=='registo']
    val = [r for r in records if r['split']=='validacao']
    test = [r for r in records if r['split']=='teste']
    out = []
    for held in people:
        enrolled = [p for p in people if p != held]
        minimum = min(sum(r['person']==p and r.get('embedding') is not None for r in reg) for p in enrolled)
        counts = sorted({k for k in (1,3,5,10) if k < minimum}) + [0]
        for mode in modes:
            for count in counts:
                for rep in range(5 if count else 1):
                    gal = gallery_from(reg,enrolled,mode,count,rep)
                    threshold, vm = calibrate(gal,val,target)
                    scored = score_records(gal,test)
                    conditions = {}
                    for field in ('pose','distance','lighting','background','occlusion','session'):
                        for value in sorted({str(r.get(field,'nao_anotado')) for r in scored}):
                            group = [r for r in scored if str(r.get(field,'nao_anotado'))==value]
                            conditions[field+':'+value] = metrics(group,threshold)
                    sweep = []
                    # Diagnóstico de sensibilidade; estes resultados não escolhem o limiar final.
                    for delta in (-.1,-.05,0.,.05,.1):
                        t = threshold+delta
                        sweep.append({'threshold':t,'metrics':metrics(scored,t)})
                    out.append(dict(unknown_person=held,enrolled=enrolled,mode=mode,count=count or 'todas',repeat=rep,
                                    threshold=threshold,validation=vm,test=metrics(scored,threshold),
                                    by_condition=conditions,sensitivity_test=sweep))
    return out
