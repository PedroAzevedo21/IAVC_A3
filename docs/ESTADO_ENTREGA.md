# Estado verificável da entrega — 28/11/2026

## Implementado nesta revisão

- Galeria: criação automática da pasta, escrita atómica, limite de 19 pessoas, validação de embeddings e fingerprint estável.
- Aplicação: frame e resultados sincronizados, parar/reabrir captura, trocar fonte, gestão da galeria, filtros de qualidade e incerteza, propagação de erros do worker e cancelamento de resultados antigos.
- Módulos: inferência seletiva por extração do subgrafo ONNX; uma sessão ativa, sem calcular os ramos desativados. Verificação de equivalência preparada, ainda não executada com ONNX Runtime neste ambiente.
- Suavização: desligada por omissão; estado reiniciado ao mudar galeria/configuração.
- SCRFD: decoder ONNX local para remover a dependência pesada de InsightFace na instalação da aplicação. Preserva o contrato do modelo; precisa de verificação numérica em inferência no destino.
- Identidade: preparação de manifest, separação por grupos, duplicados exatos, rondas rotativas, comparação de estratégias e quantidades, métricas por condição, sensibilidade e exportação JSON/Markdown.
- Calibração: apenas validação, empates tratados, estratégia/galeria/hash do modelo associados; limiar transferido de duas para três identidades marcado como provisório.
- Desempenho: CSV/JSON com CPU, RSS, tempos e frequência por cenário, sem dados biométricos.
- Métricas macro de expressão do multitarefa completadas a partir das matrizes já guardadas.
- README, consentimento/eliminação, fontes/licenças, guião de demonstração, empacotamento público e relatório atualizados.

## Executado e confirmado aqui

- 13 testes automáticos de lógica: todos passaram. Incluem regressões de gravação, fingerprint, métricas, limiares, separação de dados, concorrência e logging.
- Preparador executado numa fixture de 36 imagens artificiais de cores (não são caras): 18 registo / 9 validação / 9 teste. Manifest lido e auditado.
- Parsing de todos os ficheiros Python e hashes dos modelos.
- Métricas macro recalculadas das matrizes de confusão existentes. Não foi feita nova inferência para esses números.

## Não executado; depende de dados/hardware

| Trabalho | Motivo / próximo passo |
|---|---|
| Avaliação com os três voluntários | Fotografias ainda não recebidas. Consentimento confirmado pelo utilizador. |
| Calibração validada com três registados e desconhecidos externos | Há só três pessoas. Rondas rotativas avaliam duas registadas; não validam o mesmo limiar com as três. |
| Inferência real e instalação limpa | OpenCV/ONNX/ONNX Runtime não disponíveis; PyPI bloqueado com HTTP 403 neste ambiente. Executar scripts/verificar_instalacao.py no portátil. |
| Testes obrigatórios na webcam | Exigem participantes e webcam do portátil. Guião e instrumentação prontos. |
| Vídeo de demonstração | Exige gravação com participantes informados ou demonstração ao vivo. |
| Robustez a iluminação/fundo diferentes | Não é medida pelas fotografias descritas. Deve ser testada ao vivo ou com novas imagens. |

Não há resultados inventados de identidade nem tempos novos do portátil. Resultados de datasets e benchmarks antigos estão identificados como históricos. O relatório é atualizado e utilizável como base da entrega; a secção empírica de identidade/sistema será completada depois dos ensaios.

## Prioridade no portátil

1. Instalar dependências e executar verificações.
2. Preparar as imagens e rever a separação.
3. Executar avaliação rotativa e guardar resultados.
4. Testar cenários da webcam e gravar logs/demonstração.
5. Incorporar os resultados reais no relatório; não apresentar a avaliação rotativa como galeria de três validada.
