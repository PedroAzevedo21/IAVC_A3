Análise facial em tempo real

Arquitetura, resultados e protocolo de identificação

Assignment 3 · Visão Computacional · Python · Versão atualizada em 28/11/2026

## Objetivo e âmbito

A aplicação processa webcam ou vídeo localmente, deteta várias caras, estima idade aparente, categorias visuais de género e expressões, e compara embeddings com uma galeria consentida de menos de 20 pessoas. A integração usa SCRFD e uma rede multitarefa, preservando o ramo original de identidade.

Os resultados quantitativos dos datasets e benchmarks apresentados nas secções 2–5 provêm dos ficheiros de resultados do projeto original. A revisão não repetiu o treino. As métricas macro de expressão foram recalculadas das matrizes guardadas. A avaliação com os três voluntários e os ensaios reais no portátil ainda não foram executados; o protocolo e o código estão preparados.

## Arquitetura do modelo final

O tronco e o ramo de identidade ficam congelados. Os ramos de atributos possuem convoluções e cabeças próprias; recebem os mesmos mapas intermédios. O modelo exportado devolve embedding, probabilidades de género, idade, probabilidades de expressão e distribuição etária. Os especialistas independentes servem de referência experimental, não de professores do modelo final.

## Integração e execução

O frame processado e as respetivas caixas são publicados juntos por um worker. A interface dispõe de seleção de fonte, pausa, paragem/reabertura da captura, registo e eliminação de pessoas e ativação de tarefas. A desativação extrai um subgrafo ONNX sem os ramos dispensados. A suavização temporal existe como extra experimental, desligado por omissão devido ao âmbito do enunciado.


---

# 2. Deteção e alinhamento

Foram comparados três detetores pré-treinados numa amostra aleatória de 100 imagens da validação WIDER Face (seed 0), com 563 caras válidas. Matching IoU ≥0,5. A AP usa limiar baixo de 0,02; precisão/recall usam os limiares operacionais de cada detetor. Não corresponde à avaliação oficial completa Easy/Medium/Hard.

| Detetor | AP | Precisão | Recall | ms/imagem |
|---|---|---|---|---|
| SCRFD-500MF | 0,762 | 0,978 | 0,625 | 29,4 |
| RetinaFace MobileNet | 0,761 | 0,985 | 0,567 | 62,3 |
| RetinaFace ResNet50 | 0,720 | 0,972 | 0,552 | 395,0 |

O SCRFD foi selecionado pelo compromisso observado entre precisão e custo. O recall para caras menores que 16 píxeis é 0,024 no SCRFD, mostrando a limitação dominante. Pose atípica, oclusão e desfoque também foram analisados. O tamanho reduzido da amostra e os diferentes limiares operacionais limitam comparações gerais.

Figura 1. Curvas precisão–recall guardadas na avaliação original dos detetores.

![Figura 1. Curvas precisão–recall guardadas na avaliação original dos detetores.](../../deteccao/resultados/deteccao_curva_PR.png)

## Geometria e efeito do alinhamento

Uma transformação de semelhança estimada a partir dos cinco landmarks normaliza rotação, escala e translação para o template ArcFace 112 x 112. Não frontaliza uma face em perfil. Em 40 caras, o erro residual médio dos landmarks foi 4,90 ±3,69 píxeis.

| Rotação | Cosseno sem alinhamento | Cosseno com alinhamento |
|---|---|---|
| −30° | 0,369 | 0,936 |
| +30° | 0,367 | 0,952 |
| +45° | 0,108 | 0,930 |

Ensaio com dez caras frontais grandes, comparando cada imagem rodada com a original. Os valores são condicionais às caras detetadas. O alinhamento melhora a estabilidade do descritor neste ensaio; não demonstra por si só desempenho de identificação entre pessoas.


---

# 3. Idade e género visual

Foram estudadas regressão, classificação por grupos, formulação ordinal e aprendizagem de distribuição etária (DLDL). Na rede final, cada ramo é afinado a partir de camadas da MobileFaceNet. A idade combina um alvo gaussiano sobre 0–116 anos com uma componente L1; género usa classificação em duas categorias anotadas. O tronco e a identidade permanecem congelados.

| Modelo | MAE (anos) | RMSE | F1 macro género |
|---|---|---|---|
| Multitarefa | 4,14 | 6,10 | 0,952 |
| FairFace | 5,28 | 7,76 | 0,942 |
| MobileNet FT ordinal | 6,03 | 8,44 | 0,918 |

Avaliação nas mesmas 4 682 caras do teste UTKFace. Multitarefa: viés +0,07 anos; 70,6% das previsões têm erro absoluto ≤5 anos. Bootstrap emparelhado (1 000 reamostragens) da diferença MAE multitarefa − FairFace: −1,14 anos, IC95% [−1,27; −1,01]. Estes intervalos refletem a amostra, não variabilidade entre treinos.

## Erro por faixa etária

| Idade anotada | Multitarefa MAE | FairFace MAE | MobileNet FT MAE |
|---|---|---|---|
| 0–2 | 0,93 | 1,00 | 1,39 |
| 10–19 | 3,26 | 3,29 | 7,62 |
| 20–29 | 3,01 | 3,35 | 4,81 |
| 40–49 | 5,95 | 7,01 | 7,87 |
| 60–69 | 6,02 | 10,00 | 8,65 |
| 70+ | 6,98 | 13,99 | 9,33 |

## Género: precisão, recall e confusão

| Categoria anotada | Precisão | Recall | F1 |
|---|---|---|---|
| F | 0,942 | 0,958 | 0,950 |
| M | 0,962 | 0,947 | 0,955 |

Matriz (linhas reais, colunas previstas; F,M): [[2123,92],[130,2337]]. A aplicação marca como incerto um resultado abaixo de 0,75. Esta regra reduz cobertura e não transforma a confiança do modelo numa probabilidade calibrada de verdade.

## Limitações da comparação

O split UTKFace é por imagem, não por identidade; pode haver a mesma pessoa no treino e teste. O multitarefa foi afinado nesse domínio, o FairFace não. Não se pode atribuir a diferença apenas à arquitetura. A análise por etnia anotada e ajustada à idade continua a mostrar diferenças entre grupos. Idade é uma estimativa visual comparada à anotação cronológica disponível; género visual não é identidade de género.


---

# 4. Expressões e generalização

Os especialistas HSEmotion B0/B2 já vinham treinados no AffectNet. O ramo final foi afinado no subconjunto de treino disponível, reservando 10% desse treino para seleção de época/limiar. A avaliação usa a validação oficial distribuída e BTFER sem afinação adicional. As categorias comuns são sete; Contempt é excluída e as probabilidades renormalizadas.

| Modelo | AffectNet: balanced acc. | BTFER: balanced acc. |
|---|---|---|
| HSEmotion B0 | 0,615 | 0,749 |
| HSEmotion B2 | 0,631 | 0,745 |
| Multitarefa | 0,600 | 0,725 |

| Multitarefa | N | Accuracy | P macro | R macro | F1 macro |
|---|---|---|---|---|---|
| AffectNet | 2993 | 0.6081 | 0.6042 | 0.6001 | 0.5990 |
| BTFER | 1847 | 0.7287 | 0.7256 | 0.7246 | 0.7224 |

## Confusão do modelo multitarefa

Figura 2. Contagens das matrizes originais; linhas reais e colunas previstas. Cor normalizada por linha. As métricas macro foram calculadas diretamente destas contagens.

Foram excluídas 552 imagens da validação AffectNet com possíveis repetições no treino disponível; permanecem 3 445 imagens nas oito classes, das quais 2 993 nas sete comuns. O BTFER limpo contém 1 847 imagens. Não é possível auditar todo o treino original dos especialistas; permanece incerteza sobre sobreposições não observadas.

A tarefa partilhada perde algum desempenho de expressão face aos especialistas. Uma explicação plausível é a invariância à expressão aprendida para identidade, além de diferenças de resolução, capacidade e dados. Não se isolou causalmente cada fator. O limiar 0,45 foi escolhido no desenvolvimento: no teste AffectNet rotula 73% das caras com 68,7% de acerto. Expressão prevista não prova estado emocional interno.


---

# 5. Custo e integração da aplicação

Benchmark histórico: Apple M1, 8 GB, Python x86_64 via Rosetta, CPU; frames preparados de 1280 x 720, oito iterações de aquecimento e mediana de 40 medições. Os sistemas foram alternados no mesmo processo. Os números abaixo não são novos ensaios no portátil de entrega.

| Sistema | 1 cara: ms / atual./s | 2 caras | 4 caras |
|---|---|---|---|
| Multitarefa + galeria + EMA | 44 / 22,7 | 52 / 19,1 | 70 / 14,3 |
| Multitarefa sem EMA | 42 / 23,8 | 51 / 19,7 | 69 / 14,6 |
| MobileNet FT + B0 + ArcFace | 64 / 15,5 | 82 / 12,2 | 115 / 8,7 |
| FairFace + B2 + ArcFace | 127 / 7,9 | 208 / 4,8 | 364 / 2,7 |

A partilha de características reduz o trabalho repetido entre tarefas. Estes sistemas diferem também em arquitetura e dimensão, pelo que o ganho não mede isoladamente o efeito da partilha. A memória de 671 MB do benchmark original incluía todos os modelos carregados e não mede a app multitarefa isolada.

## Correções de funcionamento

| Área | Comportamento atualizado |
|---|---|
| Frame e caixas | Cada resultado acompanha o frame que originou a inferência; não se sobrepõem caixas antigas a frames novos. |
| Galeria | Cria pasta, escreve atomicamente e valida vetores. Alterações invalidam o estado temporal e a calibração correspondente. |
| Módulos | Subgrafo ONNX apenas com saídas ativas. Trocar módulos pode introduzir um atraso inicial de compilação. |
| Qualidade | Cara mínima de 40 píxeis e nitidez mínima para atributos; registo ao vivo aplica filtros mais exigentes. |
| Captura | Parar/reabrir, pausa e seleção de fonte; falhas no worker são comunicadas e recursos fechados. |

## Instrumentação do ensaio real

CSV e JSON registam número de caras, tempos de deteção/análise, latência desde cap.read até preparação da apresentação, atualizações/s, CPU e memória RSS. Não contêm nomes nem imagens. Os resumos excluem cinco atualizações iniciais por cenário; alterações de módulos exigem um novo ensaio. CPU 100% representa um núcleo e pode ultrapassar 100%; GPU não utilizada.

Os cenários obrigatórios são uma/várias pessoas, entradas e saídas, pose/distância/iluminação, duas pessoas registadas e uma desconhecida. A ficha e o guião estão em docs/DEMONSTRACAO.md. Nenhum destes ensaios reais foi marcado como realizado nesta revisão.


---

# 6. Identidade com três voluntários

Os embeddings de 512 dimensões são extraídos pelo ramo original congelado. A galeria usa média, protótipos por clustering esférico ou todas as amostras. A comparação é por cosseno; o maior score só é aceite se ultrapassar o limiar calibrado. Guardam-se apenas os embeddings de registo, não os de validação/teste na galeria operacional.

| Ronda | Identidades na galeria | Desconhecido |
|---|---|---|
| 1 | P02, P03 | P01 |
| 2 | P01, P03 | P02 |
| 3 | P01, P02 | P03 |

Cada pessoa tem grupos de imagens separados para registo (~50%), validação (~25%) e teste (~25%). Fotografias da mesma rajada/sessão devem ficar juntas. A preparação elimina duplicados exatos e a auditoria impede repetição de grupos entre partições. Imagens soltas são tratadas como grupos individuais, sem garantir independência temporal; quase duplicados exigem revisão antes de fixar o split.

Para cada estratégia e número de amostras, o limiar é escolhido exclusivamente na validação visando FAR empírico ≤1%. A avaliação inclui cinco amostragens determinísticas de subconjuntos e todas as amostras. As taxas são reportadas por condições anotadas e há uma análise de sensibilidade do teste, que não deve ser usada para retunar o sistema.

| Métrica | Definição |
|---|---|
| Rank-1 | Acerto do vizinho mais próximo antes do limiar, entre caras processadas. |
| Identificação / FRR / troca | Conhecidos corretos, rejeitados e aceites com nome errado; categorias separadas. |
| FAR / rejeição Unknown | Desconhecidos aceites / rejeitados. |
| Cobertura | Fração de exemplos com cara e qualidade suficientes; falhas contam como Unknown no sistema. |

## Limites e estado dos dados

O utilizador confirmou consentimento e dispõe de três pessoas fotografadas com vários ângulos, mas mesma luz/fundo. As imagens ainda não foram recebidas nesta revisão: não há resultados novos de identidade. O protocolo mede a galeria de duas por ronda, não uma galeria de três com um desconhecido externo.

O desconhecido de validação e teste em cada ronda tem a mesma identidade, embora imagens diferentes. Poucos participantes e imagens correlacionadas limitam a inferência estatística. Um FAR observado de zero não garante uma taxa populacional de 1%. O limiar transferido para registar as três pessoas fica explicitamente provisório. Para validar essa galeria completa são necessários desconhecidos externos autorizados.


---

# 7. Reprodutibilidade e responsabilidade

## Verificação desta revisão

| Verificação | Estado |
|---|---|
| Testes de lógica | 13 testes passaram: galeria, métricas, calibração, partições, concorrência e logging. |
| Preparação de imagens | Fixture de 36 imagens artificiais: 18 registo / 9 validação / 9 teste; manifest auditado. Não é teste de reconhecimento. |
| Sintaxe e integridade | Parsing Python e hashes SHA-256 dos modelos. |
| Inferência real | Pendente: OpenCV e ONNX Runtime indisponíveis; instalação PyPI bloqueada por HTTP 403. |
| Webcam e demonstração | Pendente de execução no portátil e participantes. |

O verificador scripts/verificar_instalacao.py compara os resultados dos ramos ativos/desativados com a inferência completa, verifica formas de saída, normalização de embeddings, frame vazio e sincronização do worker. Deve ser executado após instalar requirements.txt num ambiente Python 3.10–3.12. Não foi executado aqui e não constitui prova de funcionamento até passar no destino.

## Consentimento, interpretação e eliminação

A demonstração é educativa, local e limitada a participantes informados. Embeddings são dados biométricos, mesmo sem fotografias. O utilizador pode remover identidades e limpar a galeria; fotografias, manifest e gravações devem também ser eliminados quando deixarem de ser necessários. A escrita atómica e permissões locais não substituem encriptação ou controlo de acesso do sistema operativo.

A idade é estimativa visual, género corresponde às categorias anotadas e expressão não é uma medição do estado emocional. Diferenças demográficas, confiança não calibrada, pose extrema e condições de captura limitam a utilização. Não usar para decisões de acesso, assiduidade, vigilância ou outras consequências pessoais.

## Modelos e distribuição

InsightFace distingue código MIT de modelos/dados para investigação não comercial. A licença de código de HSEmotion/EmotiEffLib ou RetinaFace não deve ser automaticamente extrapolada a checkpoints históricos. As condições e fontes estão inventariadas em docs/MODELOS_E_LICENCAS.md. O ZIP público exclui pesos e dados pessoais; a cópia privada preserva os pesos já fornecidos.

## Referências principais

Deng et al. ArcFace, CVPR 2019. https://arxiv.org/abs/1801.07698

Guo et al. SCRFD, ICLR 2022. https://arxiv.org/abs/2105.04714

Deng et al. RetinaFace. https://arxiv.org/abs/1905.00641

InsightFace: https://github.com/deepinsight/insightface

FairFace: https://github.com/dchen236/FairFace

HSEmotion/EmotiEffLib: https://github.com/sb-ai-lab/EmotiEffLib

Fontes internas: deteccao/resultados; idade_genero/resultados; expressao/resultados; multitarefa/resultados; enunciado Assignment 3.
