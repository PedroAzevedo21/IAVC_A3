# Modelos, dados e redistribuição

Fontes primárias consultadas em 28/11/2026. Uma licença do código de um repositório não é automaticamente uma autorização sobre todos os pesos ou imagens. Não aplicar retroativamente a licença atual a um checkpoint antigo sem verificar a sua origem.

| Artefacto local | Origem e função | Condições/documentação |
|---|---|---|
| det_500m.onnx | SCRFD-500MF, InsightFace; deteção | Código InsightFace MIT; a política dos modelos/dados publicados restringe-os a investigação não comercial. Consultar a política exata do checkpoint antes de redistribuir. |
| w600k_mbf.onnx | MobileFaceNet treinada com ArcFace; base da multitarefa | Mesma política InsightFace. Não confundir a licença MIT do código com a dos pesos. |
| genderage.onnx e derivados FT | Modelo InsightFace e afinações locais UTKFace | A afinação/conversão não elimina as condições da origem nem as do dataset. |
| multitarefa.onnx e pesos.pt | Ramos treinados localmente; tronco/identidade derivados do checkpoint ArcFace | Depende dos termos do checkpoint e dos datasets de treino. Não atribuir licença livre nova a estes pesos. |
| fairface_res34.onnx | Conversão de FairFace ResNet34 | README FairFace indica CC BY 4.0 na secção de dados. Essa indicação, isoladamente, não esclarece todos os termos dos pesos convertidos. Preservar atribuição e verificar distribuição do checkpoint. |
| expr_hsemotion_b0/b2.onnx | HSEmotion (atualmente EmotiEffLib), treino AffectNet | Repositório atual declara Apache-2.0 para o código. Verificar condições dos checkpoints históricos, do treino e da distribuição usada. |
| retinaface_mv1_0.25.onnx | yakhyo/retinaface-pytorch | Repositório MIT; verificar termos e proveniência do ficheiro de pesos concreto. |

## Fontes oficiais e aquisição

- InsightFace: https://github.com/deepinsight/insightface — política de modelos e documentação. Model zoo histórico: https://github.com/deepinsight/insightface/tree/master/model_zoo . O pacote buffalo_s é a referência para os ficheiros det_500m.onnx e w600k_mbf.onnx usados no projeto; confirmar nomes e hashes do ficheiro obtido.
- ArcFace: https://arxiv.org/abs/1801.07698 . SCRFD: https://arxiv.org/abs/2105.04714 . RetinaFace: https://arxiv.org/abs/1905.00641 .
- FairFace: https://github.com/dchen236/FairFace — obter os pesos pela ligação oficial; converter com `idade_genero/converter_fairface.py`, seguindo as opções do módulo.
- HSEmotion/EmotiEffLib: https://github.com/sb-ai-lab/EmotiEffLib . O script histórico `expressao/obter_hsemotion.py` identifica os checkpoints B0/B2; verificar se as ligações continuam disponíveis.
- RetinaFace leve: https://github.com/yakhyo/retinaface-pytorch — selecionar a versão MobileNet0.25 correspondente ao decoder.
- UTKFace: https://susanqq.github.io/UTKFace/ . WIDER Face: http://shuoyang1213.me/WIDERFACE/ . AffectNet: https://mohammadmahoor.com/affectnet/ . Usar as distribuições efetivamente descritas no enunciado e verificar os respetivos termos.

A versão privada preserva os pesos que já estavam no ZIP enviado. A versão pública gerada pelo empacotador não inclui pesos, imagens nem galeria. Para executar uma versão sem pesos, obter o detetor e, com acesso autorizado, o checkpoint multitarefa do grupo; alternativamente reproduzir preparação/treino com os datasets necessários e `multitarefa/treinar.py`. O treino reproduz o procedimento, não garante pesos idênticos.

## Integridade

`models/manifest_sha256.json` regista os hashes dos modelos fornecidos. Serve para reconhecer os ficheiros usados nos resultados, não prova licença nem autoria. Guardar os avisos e atribuições originais juntamente com uma eventual distribuição autorizada.

O decoder SCRFD local implementa a descodificação dos scores, distâncias às caixas e landmarks nas escalas 8/16/32 e NMS, para o modelo de 9 saídas fornecido. A interface é específica desse modelo; não garante compatibilidade com qualquer checkpoint SCRFD.
