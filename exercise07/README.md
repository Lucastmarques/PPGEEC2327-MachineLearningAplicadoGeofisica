# Exercício 07 — Picking automático de semblance com K-means

Conversão para Python do laboratório [**Automatic Semblance Picking using Clustering Algorithms**](http://utam.gg.utah.edu/Classes/ML/LAB1/Chapter.Book.Cluster/Chapter.Cluster1/lab.html), de Yuqing Chen. O [notebook](exercise07.ipynb) reúne o roteiro, a implementação, a execução, as figuras e as respostas em Markdown.

O exercício usa K-means para agrupar as coordenadas dos pixels mais intensos de um espectro de semblance e conectar seus centroides em uma curva de velocidade. Investiga as duas perguntas do laboratório: **o efeito de retirar a limiarização** e **a escolha do número de grupos K**. Também verifica convergência e grupos vazios.

## Arquivos

```text
exercise07/
├── README.md
├── exercise07.ipynb
├── conda.yaml
├── src/
│   ├── data.py            # leitura do ZIP, hashes, mediana e limiarização
│   ├── clustering.py      # K-means, histórico e silhueta amostral
│   ├── experiments.py     # experimentos, diagnósticos e exportação
│   ├── plotting.py        # figuras
│   └── validation.py      # verificações numéricas independentes
└── original/
    ├── SOURCES.json
    ├── lab.html
    ├── K_Means_Method.zip
    ├── autosembpick.pdf
    ├── pick_result.png
    ├── K_Means_Method/    # extração local dos três arquivos do ZIP
    └── results/main/     # saídas regeneráveis
```

As duas subpastas principais são `src/` e `original/`. O pacote oficial foi baixado, verificado e extraído, preservando os arquivos MATLAB. A extração e os resultados ficam locais, conforme o `.gitignore`; o ZIP com o script e o dado necessário é versionado. O notebook lê o binário diretamente do ZIP e pode ser executado sem conexão após clonar o repositório.

[SOURCES.json](original/SOURCES.json) registra URLs, data, tamanhos, hashes SHA-256 e correspondência entre a extração e o arquivo compactado. O HTML é uma cópia do roteiro; sua folha de estilos não foi espelhada.

## Preparar e executar

A partir de `exercise07/`:

```bash
conda env create --file conda.yaml
conda activate exercise07
python -m ipykernel install --user --name exercise07 --display-name "Python (exercise07)"
jupyter lab exercise07.ipynb
```

Selecione **Python (exercise07)** e execute **Run All**. Para atualizar o ambiente, use `conda env update --file conda.yaml --prune`.

Para executar pelo terminal, com o mesmo ambiente e kernel registrados:

```bash
jupyter nbconvert --to notebook --execute --inplace \
  --ExecutePreprocessor.kernel_name=exercise07 \
  --ExecutePreprocessor.timeout=300 exercise07.ipynb
```

O notebook também identifica a pasta quando iniciado na raiz do repositório. A execução usa CPU, precisão dupla e NumPy/SciPy, Pandas e Matplotlib. A configuração está na primeira célula de código; as tabelas e figuras são recalculadas em `original/results/main/`. As análises quantitativas em Markdown descrevem a execução de referência e devem ser revistas se os parâmetros mudarem.

Se o ZIP estiver ausente, o leitor tenta baixar o pacote oficial e verifica o hash antes de gravá-lo. Se o site falhar, salve [K_Means_Method.zip](http://utam.gg.utah.edu/Classes/ML/LAB1/Chapter.Book.Cluster/Chapter.Cluster1/K_Means_Method.zip) em `original/`. O SHA-256 esperado é:

```text
efbe8158eb8a5ebd1a17285ad1066821bb4641c15cd7bd9bdfb68691303c6eba
```

Um ZIP existente com hash diferente é recusado. O dado interno também é verificado antes da leitura.

## Dados e experimentos

`vel_spec.bin775` contém um espectro já calculado, de dimensão **3521 × 381**, sem picks verdadeiros ou manuais. O script fornece o eixo de velocidades de **1400 a 5200 m/s**, com passo de 10 m/s, e o eixo de tempo de **0,001 a 3,521 s**, com passo de 1 ms. O pacote não contém o CMP bruto, nem metadados suficientes para identificar esse painel com um exemplo específico do artigo.

| Parâmetro | Referência |
|---|---|
| Filtro | Mediana `3 × 3`, com preenchimento zero nas bordas |
| Limiar | p90 por coluna, seguido de p90 entre colunas; comparação estrita `>` |
| Características | Coordenadas `(coluna, linha)`, em base 1, sem escala adicional |
| Inicialização | Diagonal determinística, com os mesmos passos inteiros do MATLAB |
| Grupos e atualizações | K = 15; 15 atualizações, sem parada antecipada |
| Grupos vazios | Centro `(0,0)`, preservando o script |
| Grade de K | `5, 8, 10, 12, 15, 18, 20, 25, 30` |
| Convergência na grade | Até 100 atualizações; deslocamento máximo `≤ 1e-6` |
| Silhueta | Mesmo subconjunto de 1500 pontos para cada K; semente `2026` |

São **12 execuções**: referência, duas sem limiar (15 atualizações e até estabilizar) e nove valores de K. A grade mantém os mesmos pontos e a mesma regra de inicialização. O K = 15 da grade permite avaliar separadamente o orçamento de iterações da referência.

## Pontos importantes da conversão

| MATLAB | Python |
|---|---|
| `K_mean_cluster.m`: leitura, filtro e seleção | `data.py` |
| Laços de atribuição e atualização dos centros | `clustering.py`: `kmeans` |
| Variável `res` | Soma das distâncias quadráticas, SSE |
| Reexecuções para responder às perguntas | `experiments.py` e notebook |
| `imagesc`, centroides e curva | `plotting.py` |

- **Formato do binário:** `float32` little-endian, reconstruído por colunas (`order="F"`) e convertido para `float64`, reproduzindo a precisão de saída de `fread`. O pacote contém 5.366.004 bytes de dados.
- **Mediana e percentis:** o filtro usa zeros nas bordas. Os dois percentis usam `method="hazen"`, correspondente à interpolação do `prctile` clássico. Um percentil global ou o método padrão do NumPy altera o conjunto selecionado.
- **Objetivo:** seguimos a SSE acumulada pelo script e apresentada na equação (3) do artigo. A expressão normalizada por tamanho de grupo no HTML é diferente. As amplitudes decidem a seleção; os centroides são médias não ponderadas das coordenadas.
- **Atribuição:** as distâncias são calculadas em blocos para controlar memória. Empates ficam com o primeiro centro. Uma atribuição final deixa os rótulos exportados consistentes com os centros retornados.
- **Grupos vazios:** a regra original mantém esses centros em zero; o número de grupos ativos pode ser menor que K. Os zeros ficam no NPZ e são omitidos da curva, pois não representam picks válidos.
- **Plotagem:** usamos `1400 + (coluna−1)×10`, corrigindo o deslocamento de 10 m/s da fórmula de plotagem original. Os centros ativos são ordenados pelo tempo. As figuras comparativas compartilham a escala do mesmo espectro.
- **Escolha de K:** o cotovelo é calculado pela distância à reta entre os extremos da curva SSE/N normalizada; a silhueta usa distâncias entre os pontos da amostra fixa. Os candidatos são escolhidos dinamicamente, sem codificar um resultado numérico no fluxo dos experimentos.

Os **14 testes numéricos** de `validation.py` incluem comparação com laços literais, percentis por interpolação independente, mediana nas bordas, coordenadas, desempate, SSE, silhueta analítica, repetibilidade e descida do objetivo. São executados no notebook, que também verifica os resultados exportados. MATLAB não foi executado nessa validação; a imagem oficial serve como referência visual.

## Resultados de referência

O duplo p90 resultou em limiar **63,5060** e selecionou **39.413 pixels (2,9380%)**. As amplitudes do arquivo não estão normalizadas no intervalo [0, 1].

| Configuração | Grupos ativos | Atualizações | SSE por ponto | Amplitude média nos centros |
|---|---:|---:|---:|---:|
| Com limiar, K = 15, orçamento original | 13 | 15 | 4038,16 | 63,41 |
| Com limiar, K = 15, até estabilizar | 13 | 41 | 3282,29 | 65,31 |
| Sem limiar, K = 15, orçamento original | 15 | 15 | 16708,82 | 5,25 |
| Sem limiar, K = 15, até estabilizar | 15 | 49 | 16690,31 | 7,75 |

**Questão 1:** sem a seleção por amplitude, o agrupamento recebe uma grade retangular completa. Todos os pixels têm o mesmo peso, e os centros ficam na coluna central, equivalente a **3300 m/s**, deixando de acompanhar as regiões intensas. Prolongar a execução não resolve essa perda de informação. As SSEs das entradas com e sem limiar descrevem conjuntos diferentes e não constituem uma comparação direta de qualidade do picking.

**Questão 2:** o cotovelo sugeriu **K = 15**; a maior silhueta da grade ocorreu em **K = 5**, com aproximadamente **0,6019**. K = 5 teve cinco grupos ativos, enquanto K = 30 teve 26. Todos os casos da grade estabilizaram em 25 a 86 atualizações. A inspeção das curvas e da cobertura temporal ajuda a avaliar a troca entre poucos nós e maior detalhamento; nenhum escore isolado determina um K geofisicamente correto.

Na referência com K = 15, permitir estabilização reduziu a SSE em **18,72%** em relação às 15 atualizações. Isso mostra que o limite original de iterações e a quantidade de grupos devem ser examinados separadamente.

## Saídas e limites da análise

Em `original/results/main/`, `summary.csv` reúne as 12 execuções; `k_sweep.csv` contém a grade; `settings.json` registra configuração, versões, hashes e candidatos de K. `silhouette_sample_indices.npy` identifica os pontos amostrados. Cada experimento exporta:

- `state.npz`: centros, rótulos em base 0, inicialização, trajetória e escala dos atributos;
- `history.csv`: objetivo antes/depois da atualização, deslocamento máximo e grupos vazios;
- `picks.csv`: grupos ativos, velocidade, tempo, número de pixels e amplitude interpolada;
- `config.json`: parâmetros efetivamente utilizados.

`figures/` contém os PNG; as figuras e tabelas também estão incorporadas ao notebook. A nova execução sobrescreve arquivos com o mesmo nome. Ao mudar a grade, a tabela da execução atual determina quais resultados participam da análise.

O histórico distingue SSE antes da média e SSE após a média com as mesmas atribuições. A SSE final usa uma nova atribuição aos centros retornados. A amplitude média na curva usa interpolação linear somente entre o primeiro e o último centro ativo, sem extrapolação; a cobertura temporal é reportada separadamente. Os centroides podem ficar entre máximos do espectro, mesmo quando todos os pontos do grupo passaram pelo limiar.

Os índices têm amplitudes de variação distintas nos dois eixos, favorecendo partições temporais na métrica original. Uma mudança de escala exigiria reavaliar K. A inicialização é única e determinística por K; não se garante mínimo global. O cotovelo depende da grade e a silhueta é amostral. Não há curva verdadeira, CMP bruto ou outros painéis para medir erro de velocidade, avaliar NMO/empilhamento ou demonstrar generalização. As amplitudes nos picks são diagnósticos descritivos.

## Fontes

- [Laboratório — Yuqing Chen](http://utam.gg.utah.edu/Classes/ML/LAB1/Chapter.Book.Cluster/Chapter.Cluster1/lab.html).
- [Pacote MATLAB e dados](http://utam.gg.utah.edu/Classes/ML/LAB1/Chapter.Book.Cluster/Chapter.Cluster1/K_Means_Method.zip), preservados sem alteração no ZIP local.
- Yuqing Chen e Gerard Schuster, [*Automatic Semblance Picking by a Bottom-up Clustering Method*](original/autosembpick.pdf), artigo indicado pelo laboratório.
- [Registro de origem e integridade](original/SOURCES.json).
