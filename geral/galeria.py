"""Galeria de pessoas conhecidas (menos de 20, com consentimento). Guarda SÓ descritores e nomes, nunca imagens."""
import os
import sys
import hashlib
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from expressao.comum import ROOT                      # noqa: E402

PATH = os.path.join(ROOT, "data", "galeria.npz")
UNKNOWN = "Unknown"
MAX_PEOPLE = 19


def unit(v):
    v = np.asarray(v)
    norm = np.linalg.norm(v, axis=-1, keepdims=True)
    # Evita drift de bits a cada save/load de vetores já unitários.
    return v / np.where(np.abs(norm - 1) <= 1e-6, 1, np.maximum(norm, 1e-9))


def clusters(E, k_max=4, per=5, iters=20, seed=0):
    """k-means esférico (cosseno) dos descritores de uma pessoa -> K protótipos unitários [K,512].
    K = min(k_max, N // per): cada protótipo resume pelo menos ~5 amostras (pose / expressão / distância parecidas)."""
    E = unit(np.asarray(E, np.float32))
    k = max(1, min(k_max, len(E) // per))
    if k == 1:
        return unit(E.mean(0))[None]
    rng = np.random.RandomState(seed)
    C = [E[rng.randint(len(E))]]
    for _ in range(1, k):                                   # k-means++: começa por amostras afastadas
        d = np.clip(1 - np.max(E @ np.array(C).T, 1), 0, None)   # arredondamentos podem dar < 0
        C.append(E[rng.choice(len(E), p=d / d.sum()) if d.sum() > 0 else rng.randint(len(E))])
    C = np.array(C)
    for _ in range(iters):
        a = (E @ C.T).argmax(1)
        C = unit(np.stack([E[a == j].mean(0) if (a == j).any() else C[j] for j in range(k)]))
    return C


class Galeria:
    def __init__(self, people=None, mode="media", path=PATH):
        """people: {nome: descritores [N,512]}. mode: 'media' (um template por pessoa), 'vizinho' (o mais parecido
        de todas as amostras) ou 'clusters' (K protótipos por pessoa, notas da aula; score = o protótipo mais parecido)."""
        if mode not in ("media", "clusters", "vizinho"):
            raise ValueError("estratégia inválida")
        self.people = {n: unit(np.asarray(e, np.float32)) for n, e in (people or {}).items()}
        if len(self.people) > MAX_PEOPLE:
            raise ValueError("máximo de 19 identidades")
        self.mode, self.path = mode, str(path)
        self._build()

    def _build(self):
        self.names = list(self.people)
        if self.names:
            T = [unit(self.people[n].mean(0))[None] if self.mode == "media" else clusters(self.people[n])
                 if self.mode == "clusters" else self.people[n] for n in self.names]
            self.T, self.owner = np.concatenate(T), np.repeat(np.arange(len(T)), [len(t) for t in T])

    @classmethod
    def load(cls, mode="media", path=PATH):
        if not os.path.exists(path):
            return cls(mode=mode, path=path)
        with np.load(path) as d:
            return cls({k: d[k] for k in d.files}, mode, path)

    def fingerprint(self):
        """Liga a calibração à estratégia, nomes e amostras exatas da galeria."""
        h = hashlib.sha256(self.mode.encode())
        for n in self.names:
            h.update(n.encode("utf-8") + b"\0")
            h.update(np.round(self.people[n], 6).astype("<f4").tobytes())
        return h.hexdigest()

    def save(self):
        if not self.people:
            if os.path.exists(self.path):
                os.remove(self.path)
            return
        parent = os.path.dirname(os.path.abspath(self.path))
        os.makedirs(parent, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=parent, suffix=".npz")
        try:
            with os.fdopen(fd, "wb") as fp:
                np.savez(fp, **self.people)
            os.chmod(tmp, 0o600)
            os.replace(tmp, self.path)
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)

    def add(self, name, embs):
        name = name.strip()
        if not name or name in (UNKNOWN, "_desconhecidos", "file") or any(c in name for c in "/\\") or name.startswith("_"):
            raise ValueError(f"nome inválido: {name!r}")
        if name not in self.people and len(self.people) >= MAX_PEOPLE:
            raise ValueError("a galeria é limitada a menos de 20 pessoas")
        embs = np.atleast_2d(np.asarray(embs, np.float32))
        if embs.shape[1] != 512 or not len(embs) or not np.isfinite(embs).all() or (np.linalg.norm(embs, axis=1) < 1e-9).any():
            raise ValueError("descritores inválidos (esperado N x 512, finitos e não nulos)")
        embs = unit(embs)
        self.people[name] = np.concatenate([self.people[name], embs]) if name in self.people else embs
        self._build()

    def remove(self, name):
        found = self.people.pop(name, None) is not None
        self._build()
        return found

    def clear(self):
        self.people = {}
        self._build()

    def scores(self, E):
        """[N,512] -> similaridade com cada pessoa [N,P] (cosseno; máximo por pessoa nos modos 'vizinho' e 'clusters')."""
        if not self.people:
            return np.empty((len(np.atleast_2d(E)), 0), dtype=np.float32)
        S = np.clip(np.atleast_2d(E) @ self.T.T, -1.0, 1.0)
        return np.stack([S[:, self.owner == p].max(1) for p in range(len(self.names))], 1)

    def match(self, e, thr):
        if not self.people:
            return UNKNOWN, 0.0
        s = self.scores(e)[0]
        p = int(s.argmax())
        return (self.names[p] if s[p] >= thr else UNKNOWN), float(s[p])
