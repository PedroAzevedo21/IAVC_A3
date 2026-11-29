"""Medições do processo; não guarda imagens, nomes nem embeddings."""
import csv
import json
import platform
import time
from pathlib import Path

import numpy as np
import psutil


class Monitor:
    def __init__(self, path, metadata=None):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.start = time.perf_counter()
        self.process = psutil.Process()
        self.process.cpu_percent(None)
        self.rows = []
        self.metadata = metadata or {}
        self.fp = self.path.open('w', newline='', encoding='utf-8')
        self.writer = csv.DictWriter(self.fp, fieldnames=['elapsed_s','faces','det_ms','analysis_ms','latency_ms','update_fps','display_fps','cpu_percent','rss_mb','scenario'])
        self.writer.writeheader()
        self.last = None
        self.scenario = 'nao_classificado'

    def add(self, faces, det_ms, analysis_ms, latency_ms, display_fps=0):
        now = time.perf_counter()
        row = dict(elapsed_s=now-self.start, faces=faces, det_ms=det_ms, analysis_ms=analysis_ms,
                   latency_ms=latency_ms, update_fps=1/(now-self.last) if self.last else 0,
                   display_fps=display_fps, cpu_percent=self.process.cpu_percent(None),
                   rss_mb=self.process.memory_info().rss/2**20, scenario=self.scenario)
        self.last = now
        self.rows.append(row)
        self.writer.writerow(row)
        self.fp.flush()
        return row

    def close(self):
        if self.fp.closed:
            return
        self.fp.close()
        report = {'metadata': self.metadata, 'platform': platform.platform(), 'cpu_logical': psutil.cpu_count(),
                  'provider': 'CPUExecutionProvider', 'cpu_note': '100% = um núcleo; pode ultrapassar 100%. GPU não utilizada.',
                  'latency_note': 'Desde retorno de cap.read até submissão a imshow; exclui exposição, buffers do driver e scan-out.',
                  'warmup_note': 'Primeiras 5 atualizações de cada cenário excluídas dos percentis.', 'scenarios': {}}
        for scenario in sorted({r['scenario'] for r in self.rows}):
            all_rows = [r for r in self.rows if r['scenario'] == scenario]
            rows = all_rows[5:]
            item = {'total_updates': len(all_rows), 'measured_updates': len(rows)}
            for key in ['latency_ms','det_ms','analysis_ms','update_fps','cpu_percent','rss_mb']:
                values = [r[key] for r in rows]
                item[key] = {'median': float(np.median(values)), 'p95': float(np.percentile(values,95)), 'max': float(max(values))} if values else None
            report['scenarios'][scenario] = item
        self.path.with_suffix('.json').write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
