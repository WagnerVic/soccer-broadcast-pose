# Rodadas dos pseudo-rótulos no Google Colab — plano de execução

Issue: #211. Branch: `feat/colab-runs`, com PR para `feat/pseudo-labels`. A campanha roda na tag `colab-20261205`.

As rodadas das etapas 1 a 5 rodavam numa RTX 4090 por SSH, dentro do Docker de `Dockerfile.finetuning`. Essa máquina
saiu do ar, e as rodadas passam para o Google Colab. Este documento diz:

- o que muda;
- o que depende de quê;
- em que ordem rodar.

---

## 1. O que precisa rodar

| Etapa | Task | O que roda | Treinos | GPU estimada |
|---|---|---|---|---|
| 1 | #190 | Contrato do MMPose; moda das 12 predições nos 10 D-FULL do artigo | 0 (avaliação) | minutos |
| 2 | #197 | Piloto (A, F e F2x na semente 1); depois A e F nas 5 sementes | 16 | ~9 h |
| 3 | #203 | O modelo A marca os recortes sem rótulo (pool); análise e portão | 0 (inferência) | ~1 h |
| 4 | #206 | B e C nas 5 sementes; comparação provisória | 20 | ~12 h |
| 5 | #210 | Recortes do vídeo do Brasil; Fp nas 5 sementes; comparação final | 5 (+4 F2x) | ~6 h |

São cerca de 41 treinos e 28 h de GPU. Se o A em L = 50 pedir 8 sementes, entram as sementes 6 a 8, só nesse L
(~5 h a mais).

Um treino de três fases tem três execuções do MMEngine (30/40/30% das iterações):

- cada fase guarda o melhor checkpoint pela seleção;
- o treino copia o vencedor para `<treino>/best_PCK.pth`.

O ajuste com os rótulos (B e C) é uma fase só, de 250 iterações.

## 2. O que muda em relação à 4090

| Na 4090 | No Colab | Por quê |
|---|---|---|
| Docker `pytorch:2.4.0-cuda12.1` | venv Python 3.11 criado com `uv` (`scripts/colab/setup_env.sh`) | O Colab não tem Docker. O runtime mais recente usa Python 3.13, e o `torch 2.4.0` e o `mmcv 2.2.0` só têm rodas até o 3.12. O venv isola o ambiente da versão do runtime |
| `make docker-run CMD=...` | `.venv-mmpose/bin/python scripts/...` nas células | Mesmos scripts e argumentos; só sai o Docker |
| Peso COCO e `yolo26x.pt` dentro da imagem | Peso COCO baixado da OpenMMLab pelo setup; `yolo26x.pt` copiado do Drive | O peso COCO não existe no Mac; o `yolo26x.pt` é o mesmo da extração feita no Mac |
| `~/runs` no disco da máquina | `runs` é um link para `MyDrive/amns-colab/runs` | O disco da VM some quando a sessão acaba |
| Dados montados só para leitura em `data/` | `data/3dsp/{train,test}` descompactados no disco local a cada sessão | O FAQ do Colab desaconselha ler milhares de arquivos pequenos direto do Drive |
| Recortes do Brasil em `runs/crops/brazil` | Extraídos para o Drive e copiados a cada sessão para `/content/crops_brazil`, de onde o Fp lê | Mesmo motivo dos dados; o caminho é fixo porque entra na assinatura |
| `tmux` mantém a rodada viva | A aba do Colab precisa ficar aberta | O plano atual não tem execução em segundo plano (é do Pro+) |

### Layout fixo em toda sessão

A retomada do `run_arms.py` compara uma assinatura de cada passo. Essa assinatura inclui o comando inteiro, com o caminho
do Python, `--data-dir`, `--runs-root` e `--external`. Se algum caminho mudar entre sessões, todos os passos são
refeitos. Por isso o layout é fixo:

```
/content/football-orient-pose/          clone na tag da campanha
├── .venv-mmpose/bin/python             interpretador de todos os passos
├── checkpoints/rtmpose-x_coco.pth      baixado pelo setup
├── yolo26x.pt                          copiado de inputs/
├── data/3dsp/{train,test}/             descompactado de inputs/data_3dsp.zip
└── runs -> /content/drive/MyDrive/amns-colab/runs
/content/crops_brazil/                  cópia local de runs/crops/brazil (notebook 06)

/content/drive/MyDrive/amns-colab/
├── inputs/      subido uma vez do Mac (ver seção 5)
├── runs/        saída de todas as rodadas
└── executados/  notebooks executados pelo papermill, com as saídas
```

### Código fixo: a tag da campanha

Todo notebook roda o mesmo código, o da tag `colab-20261205` (parâmetro `REF`). Se a branch andasse no meio da
campanha, um comando ou um script mudaria, e a retomada refaria passos ou misturaria versões.

- **`scripts/colab/checkout_ref.sh`** deixa o clone destacado no commit da tag.
  - Ele recusa um ref que não contenha o `db29600`, o commit que grava as assinaturas da retomada. Sem esse commit,
    toda sessão nova refaria a rodada inteira.
  - Uma branch também é aceita, com aviso; ela serve para testes, não para a campanha.
- **O `campanha.json` grava o commit que a tag resolveu.** Se a tag for movida, as etapas seguintes param.
- **Uma correção no meio da campanha** pede tag nova e decisão explícita, porque muda o que a retomada considera
  concluído.

### Parâmetros fixos: o `campanha.json`

- **Na primeira vez,** a Etapa 2 grava `runs/<RUN>/campanha.json`, com ref, commit, sementes, orçamentos, iterações e
  as sementes extras de L = 50. Depois, ela para se algum desses valores mudar.
- **As etapas 3 a 5 só leem esse arquivo.** O que muda entre sessões é `SESSAO`, o subconjunto de sementes daquela
  sessão.
- **Uma decisão que muda um parâmetro** (as do piloto, as sementes 6–8) segue três passos:
  1. apagar o `campanha.json`;
  2. rodar de novo;
  3. conferir na prévia o que será refeito.

### Prévia antes de treinar

Todo notebook que treina mostra a prévia antes da célula de treinos. A prévia é o `run_arms.py --dry-run --resume`, que
diz, por passo, se ele roda ou é pulado, e por quê:

- novo;
- entrada refeita;
- saída sumiu;
- comando ou entradas mudaram.

A regra é a mesma da execução, e um teste confere que a previsão bate com o que a execução faz. Um treino que devia ser
pulado e aparece na prévia custa horas de GPU: é ali que se pega.

### Assinatura dos checkpoints

Para arquivos acima de 64 MB (os checkpoints), a assinatura usa o tamanho mais o SHA-1 do primeiro e do último MB do
arquivo. Antes, usava a data de modificação, que o Drive não garante depois de remontar e que muda numa cópia. A conta
nova é determinística e independe do sistema de arquivos.

O limite: um byte trocado no meio de um checkpoint, com o mesmo tamanho, passa despercebido. Um treino novo muda as
pontas (o cabeçalho do arquivo e o estado do otimizador), então o caso não aparece na prática.

## 3. Dependências

```
pack_inputs (Mac) ─┬─> 01 Etapa 1: confere o ambiente; moda nos D-FULL (runs/fm_dfull) ─────────┐
                   ├─> 05 extração do Brasil (runs/crops/brazil) ──────────────┐                 │
                   └─> 02 piloto ─> [decisões] ─> 02 A e F ─┬─> 06 Fp ─────────┴─────────────────┤
                                                            └─> 03 pool ─> [portão] ─> 04 B e C ─┴─> compare_arms
```

- **A Etapa 1 vem primeiro.** Ela grava `runs/fm_dfull/ambiente_ok.json` quando os 10 D-FULL reproduzem a Tabela III, e
  os notebooks 02, 03, 04 e 06 param sem esse arquivo. O arquivo também guarda a identificação do venv: se o setup
  mudar, a Etapa 1 roda de novo.
- **A extração do Brasil (05) é independente.** Ela não toca na pasta da rodada.
- **Dependentes, em cadeia:**
  1. o piloto decide as iterações, o F2x, o número de sementes e os orçamentos (critérios da #197);
  2. A e F nas sementes decididas; no fim, o DP do A em L = 50 decide as sementes 6–8;
  3. o pool precisa do A;
  4. o portão da Etapa 3 é registrado antes de B e C (o 04 para sem o `gate.md`);
  5. B e C precisam do pool.
- **Fp** precisa só do F e dos recortes do Brasil. Ele pode rodar **enquanto o portão é decidido**, sem esperar B e C.
- **`compare_arms.py`** precisa do `runs/fm_dfull/fm_dfull.json` (Etapa 1) e dos braços da rodada. O 04 e o 06 conferem
  esse arquivo antes de treinar.

Pontos que pedem decisão do Wagner entre etapas:

- as decisões do piloto (#197);
- as sementes 6–8;
- o portão (#203).

Nada depois deles roda antes de estarem registrados.

## 4. Estratégia de execução

### Como cada notebook roda

Há um notebook por etapa em `notebooks/colab/`. Todos têm a mesma estrutura:

1. uma célula de parâmetros (tag `parameters`);
2. uma célula de preparo: põe o clone na tag e roda `scripts/colab/prepare.sh`;
3. as células da etapa;
4. por último, a célula que grava o Drive.

| Notebook | Etapa | Grava na pasta da rodada? |
|---|---|---|
| `01_moda_dfull.ipynb` | 1 | não (`runs/fm_dfull`) |
| `02_piloto_A_F.ipynb` | 2 (modos `fumaça`, `piloto` e `sementes`) | sim (a fumaça, numa rodada à parte) |
| `03_pool_portao.ipynb` | 3 | sim |
| `04_B_C.ipynb` | 4 | sim |
| `05_extracao_brasil.ipynb` | 5, recortes | não (`runs/crops/brazil`) |
| `06_brasil_Fp.ipynb` | 5, Fp e comparação final | sim |

Os `.ipynb` são gerados por `scripts/colab/build_notebooks.py`: a edição é no gerador, e depois o script roda. Um
teste falha se o notebook do repositório divergir do gerador.

O pouco de lógica que as células precisam fica em `scripts/colab/nb.py`, com testes:

- rodar um comando parando o notebook na falha;
- conferir a Etapa 1;
- o `campanha.json`;
- montar as chamadas do `run_arms`;
- os recortes;
- a poda.

Há dois modos de rodar:

- **Por um notebook de controle (padrão).** Um notebook novo, aberto na aba do Colab, serve de painel. Nele, você monta
  o Drive, roda o preparo e lança o notebook da etapa com `papermill` em segundo plano. O `papermill` roda no Python do
  Colab, e o trabalho pesado vai para o venv dentro das células:

  ```bash
  pip install -q papermill
  cd /content/football-orient-pose
  nohup python3 -m papermill notebooks/colab/02_piloto_A_F.ipynb \
    /content/drive/MyDrive/amns-colab/executados/02_piloto_A_F_<data>.ipynb -p MODO piloto \
    > /content/drive/MyDrive/amns-colab/executados/02_<data>.log 2>&1 &
  ```

  O notebook executado vai para `executados/`, com as saídas. O acompanhamento é pelo `progress.tsv`, pelos `logs/` e
  pelo `nvidia-smi`. Os parâmetros trocam com `-p NOME valor`. Ao fim da sessão, rode `drive.flush_and_unmount()` no
  notebook de controle.
- **À mão (plano B).** Abrir o notebook pelo link do GitHub no Colab, na tag:
  `https://colab.research.google.com/github/WagnerVic/soccer-broadcast-pose/blob/colab-20261205/notebooks/colab/<notebook>.ipynb`.
  Depois, conectar a A100 e usar "Executar tudo". Nesse modo, a última célula grava e desmonta o Drive.

### Sessões

- **Uma sessão por vez em cada pasta de rodada.** O `run_arms.py` não tem trava entre processos: duas sessões na mesma
  `runs/<rodada>` sobrescrevem o `fingerprints.json` uma da outra. O 01 e o 05 não gravam na pasta da rodada.
- **Fatias.** Uma sessão dura até ~12 h e cai com a aba fechada.
  - A Etapa 2 vai em duas sessões (`SESSAO = "1 2 3"`, depois `"4 5"`), e a Etapa 4 em duas ou três.
  - Cada sessão nova relança o mesmo notebook, que retoma.
  - A análise e as comparações só rodam sem `SESSAO`, com todas as sementes.
- **Queda no meio de um treino.** O treino interrompido recomeça do zero na sessão seguinte, e os passos já concluídos
  são pulados. A pasta interrompida fica como `.incomplete-N`.
- **Queda na extração.** A pasta fica sem o `extraction.json`, e o 05 para pedindo para apagá-la.
- **Queda numa avaliação da Etapa 1.** Um `.npz` cortado não abre, e o 01 refaz aquele modelo.
- **Paralelismo.** O 01 e o 05 podem ir numa segunda sessão, se a conta permitir duas GPUs ao mesmo tempo; senão, em
  sequência. ⚠️ Não confirmado quantas sessões de GPU o plano permite ao mesmo tempo.

### Ordem recomendada

1. **Mac:** `scripts/colab/pack_inputs.sh` e subir `inputs/` ao Drive.
2. **Sessão 1:** setup (medir o tempo; ver P3 nos riscos) e Etapa 1.
   - A semente 1 é conferida antes das outras nove.
   - A Etapa 1 prova que a **avaliação** equivale à da 4090: pesos, pré-processamento, `flip_test` e métrica. Ela não
     prova o caminho de treino.
3. **Sessão 1 (cont.):** `MODO = "fumaça"`, um A curto (300 iterações) numa rodada à parte. Ele confere o treino de ponta
   a ponta (cópia do `best_PCK.pth`, `selection.json`, `eval`, escrita no Drive) antes de gastar uma hora de piloto.
4. **Sessão 1 (cont.):** prévia e piloto da Etapa 2; medir as unidades/h no painel de recursos.
5. **Teste de queda:**
   1. interromper o piloto no meio;
   2. remontar o Drive e relançar;
   3. conferir na prévia que só o treino interrompido roda.
6. **Decisões do piloto** (Wagner).
7. **Sessões 2–3:** A e F nas sementes. No fim, a célula de variação dá o DP do A em L = 50, e o Wagner decide as
   sementes 6–8 (`SEEDS_L50_EXTRA`).
8. **Sessão 4:** pool e análise da Etapa 3 (03); extração do Brasil (05), numa segunda sessão ou depois.
9. **Portão** (Wagner). Enquanto isso, **sessão 5:** Fp (06), sem a comparação final.
10. **Sessões 6–8:** B e C; comparação provisória (04).
11. **Sessão final:** 06 de novo, com `FP_REFERENCE = "F2x"` se o piloto pedir, e a comparação final. Depois, copiar as
    tabelas para `docs/experiments/pseudolabels/`.

## 5. Entradas (Mac → Drive)

`scripts/colab/pack_inputs.sh` monta, fora do repositório, a pasta para subir em `MyDrive/amns-colab/inputs/`:

| Arquivo | Origem no Mac | Tamanho |
|---|---|---|
| `data_3dsp.zip` | `data/train` e `data/test`, sob `3dsp/` | ~60 MB |
| `dfull/<pasta>/cenario_D/best_PCK.pth` (10) | `results/checkpoints/{replica_run1,seeds_1-9}/` | ~2 GB |
| `yolo26x.pt` | raiz do repositório | ~113 MB |
| `brasil_selecao.mp4` | `data/raw/videos/` | ~33 MB |

## 6. Custo e espaço

- **Unidades.** ~28 h de A100 a 5,4–7,5 unidades/h (taxas medidas por terceiros) dão 150–210 unidades, contra 199,99
  disponíveis.
  - A taxa real é medida no piloto.
  - Se passar, as opções são comprar 100 unidades (R$ 58) ou deixar as sementes 6–8 de fora.
- **Drive.** São ~48 checkpoints de ~195 MB por semente (~9,5 GB; ~48 GB nas 5).
  - Só o `<treino>/best_PCK.pth` é lido adiante, então os `fase*/best_PCK_iter_*.pth` de um treino concluído podem ser
    apagados (~2,4 GB por semente).
  - Os notebooks trazem uma célula opcional de poda.

## 7. Riscos

| Risco | Efeito | O que fazer |
|---|---|---|
| Instalação sem Docker diverge da imagem | Números diferentes do artigo | A Etapa 1 reproduz a `table3_runs.csv` antes de qualquer treino (avaliação); a fumaça e o piloto exercitam o treino |
| `numpy<2` e versões sem pino (ultralytics, albumentations) | Erro de importação ou comportamento diferente | O setup imprime as versões; elas entram no registro da rodada |
| Caminho diferente entre sessões | Retomada refaz tudo | Layout fixo da seção 2; prévia antes de treinar |
| Branch andou ou tag movida no meio da campanha | Passos refeitos ou versões misturadas | Tag fixa; o `campanha.json` guarda o commit e para na divergência |
| Parâmetro diferente entre notebooks | B e C puxam o A, e o A treina de novo | Parâmetros só no `campanha.json`; prévia antes de treinar |
| Aba fechada ou sessão expirada | Perde o treino em andamento | Fatias por sessão; a retomada é automática |
| Drive sobe as gravações fora de ordem | Um arquivo cortado ou uma gravação perdida no fim da sessão | `drive.flush_and_unmount()` ao fim; o 01 só pula um modelo cujo `.npz` abre inteiro |
| Venv refeito em toda sessão (P3) | Minutos de A100 a cada sessão | Medir na sessão 1; se pesar, guardar um `tar` do venv no Drive, identificado pelo carimbo do setup |
| Unidades acabam no meio | Volta às regras do plano gratuito; o runtime pode cair | Medir no piloto; comprar antes de faltar |
| A100 indisponível | Atraso | Esperar; a L4 funciona, mas é mais lenta (⚠️ não medido) |
| `num_workers=4` e `/dev/shm` da VM | Carregamento lento ou erro de memória compartilhada | O setup imprime `nproc` e `df -h /dev/shm` |
| O `chumpy` (dependência do `mmpose`) importa o `pip` no `setup.py` sem declará-lo | O `uv` não instala o `mmpose` | O setup declara o `pip` como dependência de build do `chumpy`. Conferido com `uv pip compile` para Linux e Python 3.11: resolve com numpy 1.26.4, mmcv 2.2.0, mmpose 1.3.2, mmdet 3.3.0 e scikit-learn 1.9.1. ⚠️ A instalação de verdade só no Colab |

## 8. Entregas desta frente

1. Este plano.
2. A assinatura dos checkpoints por conteúdo e a prévia "roda/pula" no `run_arms.py`, com testes. As sementes que só
   existem no menor L, no `analyze_pseudolabels.py`.
3. `scripts/colab/setup_env.sh`, `checkout_ref.sh`, `prepare.sh` e `pack_inputs.sh`.
4. Os notebooks 01–06 e os testes que conferem que eles são válidos, só chamam scripts do repositório e montam as
   chamadas certas.

A validação no Colab precisa do ok do Wagner antes de gastar unidades. A ordem:

1. criar e enviar a tag;
2. setup;
3. Etapa 1 (semente 1, depois as 10);
4. fumaça;
5. prévia;
6. piloto;
7. teste de queda.
