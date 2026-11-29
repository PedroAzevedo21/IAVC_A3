# Identidade: protocolo para três voluntários

## O que os dados permitem

Fotografias de três pessoas, com vários ângulos e a mesma luz/fundo, permitem avaliar uma pequena galeria e variações de pose presentes nas imagens. Não permitem concluir desempenho em outras iluminações, fundos, novas sessões ou população geral. Uma maior diversidade de imagens pode ser acrescentada antes de fixar o protocolo; nunca escolher novas imagens para melhorar um resultado depois de observar o teste.

## Preparação e separação

1. Confirmar autorização e usar pseudónimos (P01/P02/P03).
2. Colocar imagens originais em `minhas_fotos/<pessoa>/`. Se houver rajadas/sessões, agrupar em subpastas. O grupo inteiro fica numa só partição.
3. Executar `python scripts/preparar_identidades.py minhas_fotos --consentimento-confirmado`.
4. O split é determinístico (seed 42), aproximadamente 50% registo, 25% validação e 25% teste por grupos. São precisos pelo menos três grupos por pessoa. Fotografia solta conta como grupo individual, o que **não garante independência temporal**.
5. Rever o manifest e anotar pose, distância, luz, fundo, oclusão e sessão onde houver informação. Não inventar variações: luz/fundo são constantes por omissão para este conjunto.
6. Duplicados exatos dos píxeis são retirados na preparação. A avaliação rejeita repetições e grupos partilhados entre partições. Quase duplicados exigem revisão visual: verificar sequências/rajadas antes de congelar o split.

Recomendação prática: pelo menos 12 fotografias suficientemente diferentes por pessoa, preferencialmente mais, sem exigir esse número no código. Poucas imagens produzem taxas muito discretas e pouca evidência estatística.

## Três rondas

| Ronda | Galeria | Desconhecido |
|---|---|---|
| 1 | P02, P03 | P01 |
| 2 | P01, P03 | P02 |
| 3 | P01, P02 | P03 |

As imagens de registo da pessoa excluída não entram na galeria. O seu conjunto de validação permite escolher o limiar; o seu conjunto de teste mede a rejeição. Conhecidos também usam validação e teste separados. O desconhecido é a mesma identidade nos dois conjuntos, o que deve constar do relatório.

Comando: `python geral/avaliacao_identidade.py rotativo`.

Para cada estratégia e quantidade de fotos, escolhe-se o menor limiar com FAR empírico na validação ≤1%. Um score é aceite se for ≥ limiar; os empates são tratados de forma conservadora. São reportadas 5 amostragens determinísticas para quantidades reduzidas; não são 5 populações independentes. O limiar não é escolhido por resultados do teste. Curvas/tabelas de sensibilidade no teste são apenas diagnóstico.

## Métricas

- Rank-1: identidade mais próxima correta, antes do limiar, entre as caras processadas.
- Identificação correta: conhecidos aceites com o nome correto / todos os exemplos conhecidos.
- FRR: conhecidos devolvidos como Unknown / todos os conhecidos.
- Troca de identidade: conhecidos aceites com nome errado / todos os conhecidos.
- FNIR: rejeições + trocas / todos os conhecidos.
- FAR: desconhecidos aceites como alguém / todos os desconhecidos.
- Rejeição de Unknown: 1 − FAR.
- Cobertura: fração com uma cara e qualidade suficientes para extrair embedding. As falhas são explicitadas; na avaliação do sistema contam como Unknown, não desaparecem do denominador.

O FAR alvo não é uma garantia estatística. Com 20 imagens desconhecidas, uma única falsa aceitação já corresponde a 5%. Zero erros não demonstra FAR populacional inferior a 1%. Imagens da mesma pessoa/sessão são correlacionadas.

## Uso final das três pessoas

`python geral/avaliacao_identidade.py registar --mode clusters --usar-limiar-rotativo`

Regista apenas as imagens da partição de registo. O limiar transferido é o máximo dos limiares de validação das três rondas para a estratégia escolhida. É uma precaução, **não calibração validada para a galeria de três**, pelo que a aplicação mostra PROVISÓRIO. Mais identidades/protótipos podem aumentar a probabilidade de uma correspondência falsa.

Para calibração completa, obter imagens autorizadas de identidade(s) externa(s). Preparar com `--desconhecidos P04` para reservar P04 apenas à validação/teste. Depois:

```bash
python geral/avaliacao_identidade.py registar --mode clusters
python geral/avaliacao_identidade.py calibrar --mode clusters
python geral/avaliacao_identidade.py testar --mode clusters
```

Idealmente desconhecidos diferentes entre validação e teste, anotados manualmente no manifest. O limiar fica ligado ao hash do modelo, estratégia e fingerprint da galeria; qualquer alteração invalida o estatuto de calibrado.

## Limites de operação

Nenhuma imagem pública deve ser usada como template de identidade. Fotos de registo com várias caras são rejeitadas para evitar inscrever a pessoa errada. O modelo não é afinado com estas três identidades: apenas se guardam e comparam embeddings. A inferência decorre localmente.
