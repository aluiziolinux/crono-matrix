# MCP Loop (opcional)

O MCP Loop conecta o servidor externo LOOPENGT ao llama-server por stdio.
É independente do MCP privado do Crono Matrix, das ferramentas nativas do
llama.cpp e da opção de compatibilidade universal. Não modifica o modelo,
sampling, contexto ou distribuição CPU/GPU. Não precisa de uma porta própria.

## Instalação e uso

Instale explicitamente o ambiente opcional, com rede e Python 3.11+:

```sh
python scripts/setup_mcp_loop.py
```

O instalador cria `mcp-loop/.venv`. No Windows use `py` ou o caminho do seu
Python. O suporte Windows do instalador é previsto no código, mas ainda não
foi validado em uma máquina Windows.

Na página **07 MCP LOOP** do menu lateral do desktop, ou nos parâmetros do painel web:

1. Localize **MCP LOOP · OPCIONAL**.
2. Confira o Python do ambiente e escolha a pasta dos planos.
3. Clique em **TESTAR CONEXÃO**. O teste inicializa um subprocesso temporário,
   lista as ferramentas e chama `list_runs`; ele encerra esse subprocesso.
4. Ative e clique em **SALVAR MCP LOOP**.
5. Reinicie o llama-server pela interface para aplicar. Desativar e salvar
   também exige reinicialização; não há alteração silenciosa do processo ativo.

Uma instalação pronta opera localmente, inclusive no desktop offline. A
instalação das dependências exige rede; não acontece ao selecionar um modelo.
O caminho do ambiente pode apontar para uma instalação existente. O diagnóstico
funciona mesmo com a opção desativada. No painel web os controles ficam junto
dos parâmetros, disponíveis após selecionar um modelo.

## Agentes externos e modo universal

Com o MCP Loop habilitado, inicie o modelo e ative o modo universal. O perfil
é publicado após a confirmação do runtime, mantendo contexto, modalidades,
reasoning e tool calling do modelo separados da conexão MCP.

- **OpenCode:** o adaptador global registra `mcp.crono_loop` com transporte
  local, argumentos separados e timeout de 25 segundos. O provider `crono`
  continua recebendo as capacidades do modelo efetivamente carregado.
- **Outros clientes MCP:** importe a entrada `loopengt` de
  `.crono-agent/mcp-servers.json`, adaptando ao formato do cliente se necessário.
  Esses caminhos são locais: um agente em outro computador não pode usar
  diretamente o executável desta máquina.
- `.crono-agent/opencode-mcp.json` contém o fragmento específico do OpenCode.
  `.crono-agent/agent-local.json` contém as capacidades do modelo e a conexão
  MCP; o arquivo de ambiente informa seu caminho em `CRONO_MCP_CONFIG`.

Reabra o cliente depois da sincronização. Somente configurar a URL da API
OpenAI-compatible não instala ferramentas nem garante descoberta de capacidades
por qualquer harness. O cliente também precisa suportar os tipos de entrada,
os campos de reasoning e MCP. Não anunciamos uma ferramenta como capacidade
intrínseca do modelo, nem transformamos um modelo sem visão em multimodal.

Outros MCPs são preservados. Uma entrada `crono_loop` editada externamente gera
um erro explícito; não é sobrescrita. Desativar o Loop e reiniciar o servidor
retira a entrada gerenciada na próxima sincronização; reabra o OpenCode para
encerrar sua conexão antiga. Desativar o modo universal restaura a configuração
gerenciada anterior. Arquivos exportados não reconfiguram outros clientes sozinhos.

Formato do adaptador verificado na [documentação oficial do OpenCode](https://opencode.ai/docs/mcp-servers/).

Os caminhos são enviados como argumentos separados, incluindo espaços. O
launcher preserva outros servidores MCP e rejeita um `loopengt` duplicado.
O campo de JSON manual não é alterado pela ativação automática. O diagnóstico
não usa a pasta real dos planos; a execução pelo llama-server usa a escolhida.
Essa pasta é um diretório de trabalho, não uma sandbox: as ferramentas de
consulta do pacote externo recebem caminhos. Use somente com agentes e
clientes confiáveis, em loopback.

## Capacidades efetivamente expostas

| Ferramenta | Comportamento |
| --- | --- |
| `create_loop` | Gera uma especificação baseada em template e um documento para o harness executar. Cada plano tem uma pasta exclusiva. Não chama um LLM. |
| `list_runs` | Lista registros existentes; não transforma planos em execuções. |
| `inspect_trace` | Lê um registro existente ou retorna erro de arquivo ausente. |
| `evaluate_run` | Calcula as métricas implementadas pelo LOOPENGT sobre um registro existente; não comprova qualidade de código nem execução real. |

Os registros dessas últimas ferramentas devem ser produzidos por uma execução
externa compatível. `create_loop` retorna `planned` e `executed=false`.
Um exemplo de pedido ao agente: “Use create_loop para planejar a revisão deste
projeto, leia o plano e execute as etapas com suas ferramentas, apresentando
evidências dos testes”. O harness precisa ter acesso à pasta escolhida.

LOOPENGT 0.1.0 contém um fallback que retorna sucesso simulado quando falta
o cliente LLM. `resume_loop` também retorna `resumed` sem carregar checkpoint.
Por isso, `run_loop` e `resume_loop` **não são anunciados por este adaptador**.
Execução autônoma/retomada completa ainda não estão integradas. Chamadas
recursivas ao mesmo llama-server com um slot podem bloquear o pedido original.

## Dependências e licenças

O ambiente opcional usa `loopengt==0.1.0` e `fastmcp==4.0.3`. O pacote
LOOPENGT instalado declara `GPL-3.0-or-later` em seus metadados. Seu código
e seu ambiente não são copiados para a distribuição Apache do launcher;
o instalador obtém o pacote externo, que mantém sua licença própria.
Fonte declarada pelo pacote: https://github.com/Sriramdayal/LOOPENGT.

Nenhum modelo, MCP privado, credencial, plano do usuário ou `.venv` deve ser
incluído em commits do produto.

## Verificação

```sh
python -m unittest tests.test_mcp_loop -v
CRONO_TEST_LOOP_PYTHON="$PWD/mcp-loop/.venv/bin/python" python -m unittest tests.test_mcp_loop.RealLoopTests -v
```

O primeiro comando testa composição e persistência; o teste de subprocesso
é explicitamente pulado quando `CRONO_TEST_LOOP_PYTHON` não está definido.
O segundo testa MCP real, criação de dois planos sem sobrescrita, consultas,
erros de registro ausente e encerramento do subprocesso. Não é benchmark de
inferência, nem teste de geração do modelo via UI.

### Validação local — 2026-09-07

Executados no diretório do produto, usando seu próprio `mcp-loop/.venv`:

```sh
CRONO_TEST_LOOP_PYTHON="$PWD/mcp-loop/.venv/bin/python" .venv/bin/python -m unittest tests.test_mcp_loop tests.test_launcher_runtime tests.test_desktop_gui tests.test_modern_desktop tests.test_product_packaging -q
```

Resultado após a correção de callbacks: **110 testes executados, sem falhas e sem testes pulados**.
Inclui testes unitários e de integração; não significa 110 testes de inferência.
A comunicação stdio, criação de planos em disco e encerramento do MCP foram
reais. A rota web foi chamada via ASGI, com configurações temporárias. A montagem
do comando usou metadados de teste; nenhum GGUF foi carregado nessa validação.

Validação visual adicional: Chromium headless em larguras de 1434, 800 e 390 px,
sem overflow horizontal e botões de aproximadamente 34 px. Janela CustomTkinter
real aberta em 1040×760, menu **07 MCP LOOP** e campos visíveis sem modelo.
O comando real `opencode mcp list`, com configuração e diretórios XDG temporários,
retornou **crono_loop connected**. Não alterou a configuração pessoal do usuário.

**NÃO VERIFICADO:** chamada pelo modelo através do llama-server e execução em
Windows. A porta 8080 recusou a conexão durante esta validação; nenhum modelo
foi iniciado. O desempenho de inferência não foi medido. Os testes emitiram
um aviso preexistente sobre `FastAPI.on_event`; não houve migração de framework.

### Regressão gráfica: recursão ao redimensionar

Os callbacks anteriores de `<Configure>` modificavam o `wraplength` do próprio
CTkLabel. O bind desse widget é aplicado ao texto e ao canvas, e usava pixels
físicos como se fossem lógicos; a geometria realimentava o próprio callback.
O ajuste agora mede o contêiner, converte a escala, agrupa eventos com um atraso
de 80 ms e não redesenha valores iguais. Destruir o painel cancela o trabalho
pendente. Nenhuma biblioteca instalada ou parâmetro de inferência foi alterado.

Teste gráfico real, opcional e sem carregar modelo:

```sh
CRONO_TEST_DESKTOP_LAYOUT=1 .venv/bin/python -m unittest tests.test_desktop_loop_layout -v
```

Na comparação controlada, os callbacks antigos excederam 150 atualizações de
quebra de texto e acionaram a proteção do teste. A versão corrigida completou
16 etapas (páginas, dimensões, textos e escalas 0,78 / 0,86 / 1,0 / 1,2) com
16 atualizações e nenhuma exceção de callback. O teste tem watchdog e registra
exceções do Tk como falha, em vez de tratar somente o encerramento da janela
como sucesso. A varredura de hardware/rede foi desabilitada nesse teste de layout.
