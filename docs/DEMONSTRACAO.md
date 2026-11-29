# Guião de demonstração e teste real

Duração sugerida: 3–5 minutos, participantes consentidos. Abrir a aplicação com logging. Carregar apenas a galeria prevista para a ronda e confirmar estratégia/limiar. Para mostrar Unknown tendo apenas três pessoas, usar duas na galeria e a terceira fora. O vídeo pode ser gravado com a ferramenta de gravação de ecrã do portátil; não publicar sem autorização.

| Passo | Ação | Critério observável |
|---|---|---|
| 1 | Uma pessoa de frente | Caixa, score, idade, género visual, expressão/confiança; valores incertos diferenciados. |
| 2 | Duas pessoas | Uma caixa e atributos por cara. |
| 3 | Entrar e sair | Sem caixas antigas persistentes; sem transferir nomes entre pessoas. |
| 4 | Rodar cabeça, aproximar/afastar | Registar limites; caras pequenas/desfocadas podem não ter atributos. |
| 5 | Alterar iluminação | Registar falhas reais; as fotografias da galeria não validaram esta condição. |
| 6 | Duas pessoas registadas juntas | Nomes corretos ou Unknown; contar trocas. |
| 7 | Terceira pessoa fora da galeria | Unknown. Se reconhecida erradamente, registar falha, não esconder nem retunar no teste. |
| 8 | Teclas 1/2/3 | Módulos deixam de calcular saídas; primeiras alterações têm custo de criação de sessão. |
| 9 | Parar/reiniciar câmara e trocar fonte | Captura fecha e reabre; resultados antigos são invalidados. |
| 10 | Registar/remover/apagar galeria | Registo requer confirmação; apagamento funciona; estatuto do limiar regressa a provisório. |

Usar `t` para selecionar o cenário antes de o executar. Permanecer ~20–30 s por cenário no ensaio de desempenho; as primeiras 5 atualizações são excluídas dos resumos. Não mudar módulos a meio de uma medição comparativa; iniciar ficheiro de log novo para outra configuração.

Guardar `resultados_sistema/portatil.csv` e `.json`. Anotar hardware, resolução, número de caras e versão do software. A leitura de vídeo em headless processa cada frame; não representa os FPS de captura da webcam.

## Ficha de observação (preencher apenas após executar)

| Cenário | Data/hardware | Observado | Falhas | Evidência |
|---|---|---|---|---|
| Uma pessoa | Pendente | Pendente | Pendente | Pendente |
| Várias pessoas | Pendente | Pendente | Pendente | Pendente |
| Entradas/saídas | Pendente | Pendente | Pendente | Pendente |
| Pose/distância/luz | Pendente | Pendente | Pendente | Pendente |
| Duas registadas | Pendente | Pendente | Pendente | Pendente |
| Desconhecido | Pendente | Pendente | Pendente | Pendente |

A suavização está desligada no ensaio base. Se demonstrada como extra, identificar o ensaio separadamente; os testes sintéticos antigos de EMA não comprovam ausência de trocas de identidade em movimento.
