# Participação e eliminação dos dados

## Informação ao participante

Este exercício académico utiliza fotografias ou webcam localmente para demonstrar deteção de caras, estimativas de atributos e comparação com uma galeria pequena. Não é um sistema de controlo de acessos, vigilância, assiduidade ou avaliação de pessoas. A expressão prevista não demonstra a emoção sentida; as categorias de género são anotações visuais dos datasets; a idade estimada pode estar errada.

Guardam-se fotografias autorizadas para a avaliação, um manifest com pseudónimos/partições e vetores biométricos para a galeria. Os frames da webcam não são gravados automaticamente. Logs de desempenho contêm apenas tempos, recursos e número de caras. Uma gravação de demonstração exige que os participantes saibam que o vídeo será guardado e quem o irá ver.

## Registo local de autorização

Para cada pseudónimo, registar localmente: confirmação explícita, finalidade explicada, se autoriza fotografias, webcam e/ou vídeo de demonstração, destinatários da entrega e data prevista de eliminação. Não incluir assinaturas ou contactos na entrega pública. A confirmação por linha de comandos é um registo do operador, não substitui informar a pessoa.

O participante pode pedir remoção. O operador elimina o registo e confirma a eliminação das cópias usadas no exercício.

## Eliminar

- Galeria: tecla `r` para uma pessoa ou `L` para todas; alternativa `python geral/identidade.py limpar`.
- Imagens preparadas: apagar as fotografias dessa pessoa em `data/identidades/{registo,validacao,teste}/` e as linhas correspondentes no manifest. Atualizar a lista de participantes e repetir a avaliação se necessário.
- Apagar também os originais guardados pelo grupo quando já não necessários, resultados de identidade com nomes/caminhos e gravações de demonstração. Verificar cópias de segurança e anexos partilhados.
- O fingerprint invalida a calibração após mudar a galeria. Calibrações antigas podem ser removidas de `geral/resultados/config.json`.

A galeria é gravada atomicamente e pede permissões locais restritas onde o sistema as suporta. Isto não é encriptação; no Windows proteger a pasta pela conta do utilizador e não a colocar num repositório público.
