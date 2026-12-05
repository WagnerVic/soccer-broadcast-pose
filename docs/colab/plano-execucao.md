# Rodadas dos pseudo-rótulos no Google Colab — plano de execução

Issue: #211. Branch: `feat/colab-runs`, com PR para `feat/pseudo-labels`.

As rodadas das etapas 1 a 5 rodavam numa RTX 4090 por SSH, dentro do Docker de `Dockerfile.finetuning`. Essa máquina
saiu do ar, e as rodadas passam para o Google Colab. Este documento diz o que muda, o que depende de quê e em que ordem
rodar. O guia de conexão do MCP está em [`conectar-mcp.md`](conectar-mcp.md).

---

## 1. O que precisa rodar

| Etapa | Task | O que roda | Treinos | GPU estimada |
|---|---|---|---|---|
| 1 | #190 | Contrato do MMPose; moda das 12 predições nos 10 D-FULL do artigo | 0 (avaliação) | minutos |
| 2 | #197 | Piloto (A, F e F2x na semente 1); depois A e F nas 5 sementes | 16 | ~9 h |
| 3 | #203 | O modelo A marca os recortes sem rótulo (pool); análise e portão | 0 (inferência) | ~1 h |
| 4 | #206 | B e C nas 5 sementes; comparação provisória | 20 | ~12 h |
| 5 | #210 | Recortes do vídeo do Brasil; Fp nas 5 sementes; comparação final | 5 (+4 F2x) | ~6 h |

Cerca de 41 treinos e 28 h de GPU. Se o A em L = 50 pedir 8 sementes, entram as sementes 6 a 8 (~5 h a mais).

Dentro de um treino de três fases há três execuções do MMEngine (30/40/30% das iterações). Cada uma guarda o melhor
checkpoint pela seleção; o treino copia o vencedor para `<treino>/best_PCK.pth`. O ajuste com os rótulos (B e C) é uma
fase só, de 250 iterações.

## 2. O que muda em relação à 4090

| Na 4090 | No Colab | Por quê |
|---|---|---|
| Docker `pytorch:2.4.0-cuda12.1` | venv Python 3.11 criado com `uv` (`scripts/colab/setup_env.sh`) | O Colab não tem Docker. O runtime mais recente usa Python 3.13, e o `torch 2.4.0` e o `mmcv 2.2.0` só têm rodas até o 3.12. O venv isola o ambiente da versão do runtime |
| `make docker-run CMD=...` | `.venv-mmpose/bin/python scripts/...` nas células | Mesmos scripts e argumentos; só sai o Docker |
| Peso COCO e `yolo26x.pt` dentro da imagem | Peso COCO baixado da OpenMMLab pelo setup; `yolo26x.pt` copiado do Drive | O peso COCO não existe no Mac; o `yolo26x.pt` é o mesmo da extração feita no Mac |
| `~/runs` no disco da máquina | `runs` é um link para `MyDrive/amns-colab/runs` | O disco da VM some quando a sessão acaba |
| Dados montados só para leitura em `data/` | `data/3dsp/{train,test}` descompactados no disco local a cada sessão | O FAQ do Colab desaconselha ler milhares de arquivos pequenos direto do Drive |
| `tmux` mantém a rodada viva | A aba do Colab precisa ficar aberta | O plano atual não tem execução em segundo plano (é do Pro+) |

### Layout fixo em toda sessão

A retomada do `run_arms.py` compara uma assinatura de cada passo, e essa assinatura inclui o comando inteiro: o caminho
do Python, `--data-dir` e `--runs-root`. Se algum caminho mudar entre sessões, todos os passos são refeitos. Por isso o
layout é fixo:

```
/content/football-orient-pose/          clone da branch
├── .venv-mmpose/bin/python             interpretador de todos os passos
├── checkpoints/rtmpose-x_coco.pth      baixado pelo setup
├── yolo26x.pt                          copiado de inputs/
├── data/3dsp/{train,test}/             descompactado de inputs/data_3dsp.zip
└── runs -> /content/drive/MyDrive/amns-colab/runs

/content/drive/MyDrive/amns-colab/
├── inputs/      subido uma vez do Mac (ver seção 5)
├── runs/        saída de todas as rodadas
└── executados/  notebooks executados pelo papermill, com as saídas
```

### Assinatura dos checkpoints

Hoje, para arquivos acima de 64 MB (os checkpoints), a assinatura usa tamanho e data de modificação em nanossegundos.
Não há garantia de que o Drive preserve esse valor depois de remontar, e, se não preservar, todo passo que lê um
checkpoint seria refeito. A troca: tamanho + SHA-1 do primeiro e do último MB do arquivo. A conta é determinística e
independe do sistema de arquivos. Como nenhuma rodada começou, nada é invalidado.

## 3. Dependências

```
pack_inputs (Mac) ─┬─> Etapa 1: moda nos D-FULL (runs/fm_dfull) ────────────────────────────┐
                   ├─> extração do Brasil (runs/crops/brazil) ─────────────┐                 │
                   └─> Etapa 2: piloto ─> [decisões] ─> A e F ─┬─> Fp ─────┴─────────────────┤
                                                               └─> pool ─> [portão] ─> B e C ┴─> compare_arms
```

- **Independentes entre si:** a Etapa 1, a extração do Brasil e o restante. Gravam em pastas diferentes e só se juntam
  no `compare_arms.py`.
- **Dependentes, em cadeia:**
  1. o piloto decide as iterações, o F2x, o número de sementes e os orçamentos (critérios da #197);
  2. A e F nas sementes decididas;
  3. o pool precisa do A;
  4. o portão da Etapa 3 é registrado antes de B e C;
  5. B e C precisam do pool.
- **Fp** precisa só do F e dos recortes do Brasil. Pode rodar **enquanto o portão é decidido**, sem esperar B e C.
- **`compare_arms.py`** precisa do `runs/fm_dfull/fm_dfull.json` (Etapa 1) e dos braços da rodada.

Pontos que pedem decisão do Wagner entre etapas: as decisões do piloto (#197) e o portão (#203). Nada depois deles
roda antes de estarem registrados.

## 4. Estratégia de execução

### Como cada notebook roda

Há um notebook por etapa em `notebooks/colab/`. Todos começam com uma célula de parâmetros (tag `parameters`) e uma
célula de preparo (`scripts/colab/prepare.sh`); o resto só chama os scripts do repositório.

| Notebook | Etapa |
|---|---|
| `01_moda_dfull.ipynb` | 1 |
| `02_piloto_A_F.ipynb` | 2 |
| `03_pool_portao.ipynb` | 3 |
| `04_B_C.ipynb` | 4 |
| `05_brasil_Fp.ipynb` | 5 |

Os `.ipynb` são gerados por `scripts/colab/build_notebooks.py`: a edição é no gerador, depois roda-se o script. Um
teste falha se o notebook do repositório divergir do gerador. O pouco de lógica que as células precisam (rodar um
comando parando o notebook na falha, conferir a Etapa 1 contra a Tabela III, podar checkpoints) fica em
`scripts/colab/nb.py`, com testes.

- **Pelo MCP (padrão).** O MCP do Colab abre um notebook novo, que serve de painel de controle. Nele: montar o Drive,
  rodar o preparo e lançar o notebook da etapa com `papermill` em segundo plano (`nohup`). O notebook executado vai
  para `executados/`, com as saídas. O acompanhamento é por chamadas curtas: `progress.tsv`, `logs/` e `nvidia-smi`.
  Nenhuma chamada do MCP espera um treino terminar.
- **À mão (plano B).** Abrir o notebook pelo link do GitHub no Colab, conectar a A100 e "Executar tudo".

### Sessões

- **Uma sessão por vez em cada pasta de rodada.** O `run_arms.py` não tem trava entre processos: duas sessões na mesma
  `runs/<rodada>` sobrescrevem o `fingerprints.json` uma da outra.
- **Fatias.** Uma sessão dura até ~12 h e cai com a aba fechada. A Etapa 2 vai em duas sessões (`--seeds 1 2 3`, depois
  `--seeds 4 5`), e a Etapa 4 em duas ou três. Cada sessão nova relança o mesmo notebook com `--resume`.
- **Queda no meio de um treino.** O treino interrompido recomeça do zero na sessão seguinte; os passos já concluídos
  são pulados. A pasta interrompida fica como `.incomplete-N`.
- **Paralelismo.** A Etapa 1 e a extração do Brasil não tocam na pasta da rodada. Se a conta permitir duas GPUs ao
  mesmo tempo, podem ir numa segunda sessão; senão, em sequência. ⚠️ Não confirmado quantas sessões de GPU o plano
  permite ao mesmo tempo.

### Ordem recomendada

1. **Mac:** `scripts/colab/pack_inputs.sh` e subir `inputs/` ao Drive.
2. **Sessão 1:** setup, contrato do MMPose e Etapa 1. A Etapa 1 reproduz o `pck_02` de `docs/experiments/table3_runs.csv`,
   o que prova que o ambiente sem Docker equivale ao da 4090. Se não reproduzir, nada segue.
3. **Sessão 1 (cont.):** `--dry-run` e piloto da Etapa 2; medir as unidades/h no painel de recursos.
4. **Teste de queda:** interromper o piloto no meio, remontar o Drive e relançar com `--resume`. Nenhum passo concluído
   pode ser refeito.
5. **Decisões do piloto** (Wagner).
6. **Sessões 2–3:** A e F nas sementes.
7. **Sessão 4:** pool e análise da Etapa 3; extração do Brasil.
8. **Portão** (Wagner). Enquanto isso, **sessão 5:** Fp.
9. **Sessões 6–8:** B e C; comparação provisória.
10. **Sessão final:** F2x nas 5 sementes, se o piloto pedir; comparação final; copiar as tabelas para
    `docs/experiments/pseudolabels/`.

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
  disponíveis. A taxa real é medida no piloto. Se passar, as opções são comprar 100 unidades (R$ 58) ou deixar as
  sementes 6–8 de fora.
- **Drive.** São ~48 checkpoints de ~195 MB por semente (~9,5 GB; ~48 GB nas 5). Só o `<treino>/best_PCK.pth` é lido
  adiante, então os `fase*/best_PCK_iter_*.pth` de um treino concluído podem ser apagados (~2,4 GB por semente). Os
  notebooks trazem uma célula opcional de poda.

## 7. Riscos

| Risco | Efeito | O que fazer |
|---|---|---|
| Instalação sem Docker diverge da imagem | Números diferentes do artigo | A Etapa 1 tem de reproduzir a `table3_runs.csv` antes de qualquer treino |
| `numpy<2` e versões sem pino (ultralytics, albumentations) | Erro de importação ou comportamento diferente | O setup imprime as versões; elas entram no registro da rodada |
| Caminho diferente entre sessões | Retomada refaz tudo | Layout fixo da seção 2 |
| Aba fechada ou sessão expirada | Perde o treino em andamento | Fatias por sessão e `--resume` |
| Unidades acabam no meio | Volta às regras do plano gratuito; o runtime pode cair | Medir no piloto; comprar antes de faltar |
| A100 indisponível | Atraso | Esperar; a L4 funciona, mas é mais lenta (⚠️ não medido) |
| `num_workers=4` e `/dev/shm` da VM | Carregamento lento ou erro de memória compartilhada | O setup imprime `nproc` e `df -h /dev/shm` |
| O `chumpy` (dependência do `mmpose`) importa o `pip` no `setup.py` sem declará-lo | O `uv` não instala o `mmpose` | O setup declara o `pip` como dependência de build do `chumpy`. Conferido com `uv pip compile` para Linux e Python 3.11: resolve com numpy 1.26.4, mmcv 2.2.0, mmpose 1.3.2, mmdet 3.3.0 e scikit-learn 1.9.1. ⚠️ A instalação de verdade só no Colab |

## 8. Entregas desta frente

1. Este plano e o guia do MCP.
2. A assinatura dos checkpoints por conteúdo no `run_arms.py`, com teste.
3. `scripts/colab/setup_env.sh`, `prepare.sh` e `pack_inputs.sh`.
4. Os notebooks 01–05 e um teste que confere que eles são válidos e só chamam scripts do repositório.
5. A configuração do MCP.

Validação no Colab, com o ok do Wagner antes de gastar unidades: setup → contrato → Etapa 1 reproduz a tabela →
`--dry-run` → piloto → teste de queda.
