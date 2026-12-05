# Conectar o Claude Code ao Colab pelo MCP

Issue: #211. Plano geral em [`plano-execucao.md`](plano-execucao.md).

## O que é

O [`colab-mcp`](https://github.com/googlecolab/colab-mcp) é o servidor MCP oficial do Google para o Colab (v1.0.2).
Ele roda no Mac e faz a ponte entre o Claude Code e **uma aba do Colab aberta no navegador**. Por essa aba, o agente
cria e executa células no runtime conectado, que é onde está a GPU.

Como funciona:

1. O servidor sobe um WebSocket em `localhost`, numa porta aleatória e com um token aleatório. Ele só aceita conexões
   vindas de `colab.research.google.com`, uma de cada vez.
2. No começo, o servidor expõe uma única ferramenta, `open_colab_browser_connection`.
3. Quando o agente chama essa ferramenta, o servidor abre no navegador padrão um notebook **novo e vazio**, com o token
   no endereço, e espera 60 s pela conexão.
4. Conectada a aba, o servidor repassa as ferramentas de notebook que a própria página do Colab oferece (criar e
   executar células, instalar pacotes etc.).

Limites que moldam o uso:

- **Só notebook novo.** O MCP não abre um notebook que já existe. Por isso os notebooks das etapas não são abertos por
  ele: o notebook novo vira um painel de controle, que roda as etapas com `papermill`.
- **A aba precisa ficar aberta.** Fechou a aba, a ponte cai e, sem execução em segundo plano no plano atual, o runtime
  também cai depois de um tempo.
- **Chamadas curtas.** Cada chamada esbarra no tempo limite de ferramenta do Claude Code. Treinos nunca rodam dentro de
  uma chamada: rodam em segundo plano no runtime, e o acompanhamento é por leituras de log.
- ⚠️ Os nomes das ferramentas de notebook só aparecem depois de conectar. Ainda não foram vistos.

## Instalação

Requisito: `uv` no Mac. Já está instalado (`/opt/homebrew/bin/uvx`, uv 0.13.1). O servidor pede Python ≥ 3.13, e o
`uvx` baixa sozinho.

**Opção recomendada: escopo do projeto.** O `.mcp.json` na raiz do repositório já traz a configuração. Fica
versionado e só vale aqui:

```json
{
  "mcpServers": {
    "colab-mcp": {
      "command": "uvx",
      "args": ["git+https://github.com/googlecolab/colab-mcp"]
    }
  }
}
```

Alternativa, só para o seu usuário e fora do git:

```bash
claude mcp add colab-mcp -- uvx git+https://github.com/googlecolab/colab-mcp
```

Na primeira vez que o Claude Code achar o `.mcp.json`, ele pede para aprovar o servidor. Essa aprovação é sua.

Para chamadas mais longas, o tempo limite de ferramenta MCP do Claude Code pode subir com a variável `MCP_TOOL_TIMEOUT`
(em ms). ⚠️ Não confirmado se o campo `"timeout"` do README do `colab-mcp` vale no Claude Code. O desenho não depende
disso, porque nenhuma chamada espera um treino.

## Primeira conexão

1. Reabrir a sessão do Claude Code (ou recarregar os servidores MCP) para ele subir o `colab-mcp`.
2. Pedir ao agente para conectar ao Colab. Ele chama `open_colab_browser_connection`, e o navegador padrão abre o
   notebook vazio.
3. Na aba que abriu, confirmar a conexão, se o Colab pedir. Use a conta Google do plano com as unidades.
4. No menu **Ambiente de execução → Alterar o tipo de ambiente de execução**, escolher **A100** e salvar. A versão do
   runtime pode ficar em "Mais recente": o venv Python 3.11 independe dela.
5. Deixar a aba aberta.

Depois disso, o agente:

- monta o Drive;
- roda o `scripts/colab/prepare.sh`, que clona a branch, monta o venv, descompacta os dados e cria os links;
- lança o notebook da etapa em segundo plano, com o comando abaixo.

O `papermill` roda no Python do próprio Colab, não no venv. O kernel do notebook é o do Colab, e o
trabalho pesado vai para o venv dentro das células.

```bash
pip install -q papermill
cd /content/football-orient-pose
nohup python3 -m papermill notebooks/colab/02_piloto_A_F.ipynb \
  /content/drive/MyDrive/amns-colab/executados/02_piloto_A_F_<data>.ipynb -p MODO piloto \
  > /content/drive/MyDrive/amns-colab/executados/02_<data>.log 2>&1 &
```

Os parâmetros de cada notebook ficam na primeira célula de código e trocam com `-p NOME valor`:
`RUN`, `SEEDS`, `BUDGETS`, `ITERS` e `PODAR`, além de `MODO` na etapa 2 e `FP_REFERENCE` na 5.

O agente acompanha em chamadas curtas: `tail` do `runs/<rodada>/progress.tsv` e dos `logs/`, além de `nvidia-smi`.

## O que fica com você

- Aprovar o servidor MCP no Claude Code.
- Confirmar a conexão e montar o Drive na aba do Colab. A autorização do Drive é uma tela do Google, com a sua conta.
- Escolher a A100 e manter a aba aberta.
- Decidir entre as etapas: as decisões do piloto e o portão.

## Se o MCP não funcionar

Os notebooks das etapas também rodam à mão. Abra o link
`https://colab.research.google.com/github/WagnerVic/soccer-broadcast-pose/blob/feat/colab-runs/notebooks/colab/<notebook>.ipynb`,
escolha a A100 e use "Executar tudo". O conteúdo é o mesmo; muda só quem aperta o botão.

Outra saída é o [Colab CLI](https://github.com/googlecolab/google-colab-cli) oficial, também do Google
(`colab new --gpu A100`, `colab exec -f`, `colab upload` e `colab download`). Ele não cria notebook, mas roda os
mesmos scripts direto do terminal do Mac. Ele não tem opção para fixar a versão do runtime, o que não importa com o
venv próprio.
