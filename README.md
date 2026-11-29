# Análise facial local — Assignment 3

Aplicação Python: webcam/vídeo → SCRFD → alinhamento → rede multitarefa (idade, género, expressão, embedding) → galeria local → imagem anotada e estatísticas.

**Estado:** código atualizado e testes de lógica executados. As fotografias dos três voluntários ainda não foram fornecidas nesta revisão; resultados de identidade e testes reais na webcam estão pendentes. Os resultados dos datasets incluídos são os do projeto original. Ver [estado da entrega](docs/ESTADO_ENTREGA.md).

## Instalação numa pasta nova

Python **3.10 a 3.12**, 64 bits. Abrir terminal na pasta que contém este README.

Windows (PowerShell; não é necessário ativar o ambiente):

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts/verificar_instalacao.py
.\.venv\Scripts\python.exe app_geral.py
```

Linux/macOS:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python scripts/verificar_instalacao.py
.venv/bin/python app_geral.py
```

Nos exemplos seguintes, `python` significa o Python desse ambiente virtual. No Windows podes continuar a usar `.\.venv\Scripts\python.exe`.

Não instalar OpenCV headless junto com opencv-python. A aplicação principal não precisa de Torch, TensorFlow ou InsightFace instalado: usa ONNX Runtime e um decoder SCRFD local. Para repetir treino/conversão, usar `requirements-treino.txt`; a lista antiga está em `requirements-original.txt` apenas para referência histórica.

Os ficheiros `models/det_500m.onnx` e `models/multitarefa.onnx` são necessários à app. A cópia privada de trabalho preserva os pesos fornecidos pelo utilizador. Consultar [fontes e licenças](docs/MODELOS_E_LICENCAS.md) antes de distribuir pesos; o empacotador público exclui-os por omissão.

**Validação neste ambiente:** instalação das dependências de inferência bloqueada por acesso de rede (HTTP 403 ao PyPI). Não foi validada aqui uma instalação limpa com inferência; `verificar_instalacao.py` executa essa verificação no computador de destino e falha se houver incompatibilidade.

## Executar

```bash
python app_geral.py
python app_geral.py --source 1
python app_geral.py --source video.mp4 --log resultados_sistema/video.csv
python app_geral.py --source video.mp4 --headless --max-frames 200 --log resultados_sistema/repetivel.csv
python app_geral.py --suavizacao
```

A suavização por IoU/EMA é um extra **desligado por omissão**, dado que tracking e associação temporal de identidade estão excluídos do núcleo do enunciado. Na avaliação de identidade usam-se imagens independentes, sem EMA/histerese. Não comparar o FAR dessa avaliação com uma demo com histerese como se fosse a mesma regra.

| Tecla | Ação |
|---|---|
| `1`, `2`, `3` | Liga/desliga identidade, idade+género, expressão. Os ramos desativados são removidos do subgrafo de inferência. |
| `n` | Confirma consentimento (`SIM`), pede nome e recolhe 10 amostras com uma única cara, qualidade e diversidade mínimas. |
| `r` | Remove uma pessoa pelo nome. |
| `L` | Apaga a galeria após escrever `SIM`. |
| `c` | Fecha/reabre a captura. |
| `p` | Pausa/retoma a leitura. |
| `o` | Escolhe outra fonte (índice ou caminho; introdução de texto ASCII pela janela OpenCV). |
| `s` | Liga/desliga suavização experimental. |
| `t` | Alterna cenário do ensaio; grava o nome do cenário no CSV. |
| `x` | Cancela o registo em curso. |
| `q` | Termina e fecha recursos. |

As caixas são desenhadas no frame que foi efetivamente analisado. A taxa de atualização da janela anotada fica limitada pelo processamento. A primeira inferência e uma mudança de módulos podem demorar mais devido à criação da sessão ONNX. As amostras desses momentos devem ser tratadas como aquecimento no ensaio.

## Fotografias dos três voluntários

Colocar as fotografias em `minhas_fotos/Pessoa1/`, `Pessoa2/`, `Pessoa3/`. Usar nomes fictícios. Fotografias da mesma rajada devem ficar numa subpasta comum para não atravessarem partições. Se só há uma sessão, declarar essa limitação; não inventar sessões independentes.

```bash
python scripts/preparar_identidades.py minhas_fotos --consentimento-confirmado
python geral/avaliacao_identidade.py rotativo
python geral/avaliacao_identidade.py registar --mode clusters --usar-limiar-rotativo
python app_geral.py --galeria clusters
```

O preparador cria cópias e um `manifest.csv` com registo/validação/teste. Não altera os originais e recusa sobrescrever uma preparação existente. Rever grupos e condições antes de executar os testes. Não colocar todas as imagens na galeria: as de validação e teste têm de ficar reservadas.

**Rotativo:** três rondas; duas pessoas registadas e uma desconhecida em cada ronda. A calibração utiliza apenas a validação. A comparação inclui `media`, `clusters`, `vizinho` e diferentes números de fotos. A galeria final pode conter as três, mas o limiar transferido das rondas continua **provisório**, pois não houve desconhecidos perante essa galeria completa.

Detalhes: [protocolo de identidade](docs/IDENTIDADES.md). Um voluntário desconhecido externo permitiria calibrar/testar a galeria de três sem esta limitação. Mesma iluminação/fundo não impede o exercício, mas não mede robustez a alterações dessas condições.

## Testar e medir

```bash
python -m unittest discover -s tests -v
python scripts/verificar_instalacao.py
python app_geral.py --log resultados_sistema/portatil.csv
```

Os testes unitários cobrem galeria, limiares, separação de dados, métricas, concorrência e logging. O verificador executa os modelos reais, compara saídas com ramos ativos/desativados e testa o worker. O guião da [demonstração](docs/DEMONSTRACAO.md) contém os cenários obrigatórios e a ficha para registar observações. Não grava vídeo automaticamente; para o vídeo de entrega pode usar-se gravação de ecrã com participantes informados.

O CSV não contém imagens, nomes ou embeddings. O JSON resume latência, frequência de atualização, CPU e RSS por cenário. CPU 100% corresponde a um núcleo; GPU não é usada. Latência medida desde o retorno de `cap.read()` até preparação do frame para apresentação, excluindo buffers do driver e atraso físico do monitor.

## Resultados e relatório

- [Relatório atualizado](docs/relatorios/Relatorio_Atualizado.pdf): arquitetura, resultados existentes, protocolo e limites do estado atual.
- `multitarefa/resultados/avaliacao.md`: resultados do modelo final, incluindo métricas macro recalculadas das matrizes guardadas.
- `geral/resultados/identidade/`: gerado só após avaliar as fotografias.
- `resultados_sistema/`: ensaios locais; não substituir por números históricos de outra máquina.
- `docs/GUIA_RESULTADOS.md` e PDFs antigos: histórico, não especificação atual.

Para regenerar o PDF: `python -m pip install -r requirements-relatorio.txt` e `python scripts/gerar_relatorio.py`. O gerador usa os resultados históricos incluídos; incorporar os resultados de identidade/sistema após executar os ensaios.

Para repetir as experiências originais, são necessários os datasets nas pastas descritas nos módulos e as dependências de treino. Não vêm no ZIP. A app funciona sem datasets de treino.

## Privacidade e entrega

Apenas demonstração académica consentida. Género = categorias visuais do dataset; expressão não prova emoção interna; idade é estimativa visual. A galeria guarda vetores biométricos e nomes fictícios localmente. Remover a galeria pela aplicação ou `python geral/identidade.py limpar`; apagar também fotografias e manifest quando deixarem de ser necessários, seguindo [consentimento e eliminação](docs/CONSENTIMENTO.md).

```bash
python scripts/empacotar.py --output Entrega_Publica.zip
```

O ZIP público inclui código, documentação e resultados agregados dos datasets, mas exclui pesos, galeria, fotos e relatórios de identidade que possam conter nomes/caminhos. Os modelos devem ser obtidos pelos procedimentos em `docs/MODELOS_E_LICENCAS.md`, incluindo treino local do multitarefa se não houver acesso autorizado ao checkpoint. A cópia privada de trabalho com pesos não deve ser publicada automaticamente.
