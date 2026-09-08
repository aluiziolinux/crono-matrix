# Hugging Face no Crono Matrix

Descubra modelos, leia a documentação antes de baixar e consulte pequenas
amostras de datasets sem sair do launcher. O explorador usa o
[MCP oficial do Hugging Face](https://huggingface.co/docs/hub/en/agents-mcp),
em `https://huggingface.co/mcp`. As duas interfaces compartilham o mesmo serviço.

## Onde abrir

- **Web:** Radar Hugging Face → **Explorar modelos e datasets**. Endereço local:
  `/huggingface` na porta do launcher, normalmente `http://127.0.0.1:7860`.
- **Desktop:** **06 Radar · Online → Explorador · MCP**.
- A aba **Lançamentos e GGUF** preserva o radar, as preferências de avisos,
  a descoberta de conversões e os downloads existentes.

Não há instalação de SDK adicional. O cliente e o adaptador MCP usam a
biblioteca padrão do Python. O desktop continua independente do FastAPI e
do navegador. Abrir o explorador não dispara consultas remotas; pesquisar,
ler uma ficha ou testar a conexão são ações explícitas.

## Descobrir e conhecer

1. Escolha **Modelos**, **Datasets** ou **Spaces**.
2. Digite um nome/tema, ou deixe vazio para os destaques. Ordene por em alta,
   lançamento, atualização, downloads ou curtidas.
3. Abra a ficha. Ela mostra o conteúdo fornecido pelo Hub, incluindo metadados
   e licença quando disponíveis. **Ler README** consulta a documentação original.
4. Para modelos, **Localizar GGUF** na Web / **GGUF ↓** no desktop usa o fluxo
   existente de conversão exata e seleção de arquivo. Só o botão de download
   inicia a transferência; abrir uma ficha não baixa pesos.

As buscas retornam até 12 resultados. Busca e ficha têm cache em memória de
três minutos, com fonte e horário de consulta. README tem limite de 20 KB.
Falhas de conexão/permissão são exibidas; não são substituídas por dados falsos.
Popularidade e descrição do Hub não comprovam qualidade ou compatibilidade
com o seu build do llama.cpp. A leitura real do GGUF continua sendo necessária.

## Consultar o modelo em execução

**Consultar modelo em execução/no Hub** lê o estado confirmado pelo launcher.
Se existir a origem registrada pelo download do Crono (`.crono-origin.json`),
abre esse repositório. Sem origem, pesquisa pelo nome e identifica os resultados
como **candidatos**, nunca como correspondência comprovada.

A consulta não muda contexto, KV, temperatura, offload ou o arquivo carregado.
Os metadados do Hub não substituem as capacidades confirmadas pelo runtime.

## Datasets: estrutura antes das linhas

Abra um dataset para descobrir as **configs**, **splits**, colunas e tipos
informados pelo Hub. Preencha os nomes exatos de config e split para consultar
**cinco linhas**. Na Web, offset permite selecionar outra amostra.

Exemplo público pequeno: `lhoestq/demo1`, config `default`, split `train`.

Isso dá dados ao contexto do agente para análise e avaliação; **não treina o
modelo**, não modifica seus pesos e não cria um banco/RAG persistente.
Não há execução de scripts do repositório nem download integral automático.
Confira a licença e eventuais dados pessoais antes de reutilizar ou publicar
amostras. Datasets privados/restritos podem exigir autorização adicional.

## Ferramentas para o modelo e agentes externos

Ative **Hugging Face para os agentes** (desktop) ou **Disponibilizar Hugging
Face aos agentes**, seguido de **Salvar integração** (Web).

O adaptador local `crono_huggingface` fornece cinco ferramentas de leitura:

| Ferramenta | Uso |
| --- | --- |
| `hf_search` | Buscar modelos, datasets e Spaces ou explorar destaques |
| `hf_details` | Ler ficha; descobrir estrutura de datasets |
| `hf_read_card` | Ler README limitado a 20 KB |
| `hf_dataset_preview` | Consultar cinco linhas por config/split/offset |
| `hf_active_model` | Ler o último perfil universal publicado e sua origem conhecida |

`hf_active_model` identifica explicitamente um **perfil publicado**, não um
teste ao vivo de saúde do servidor. O agente deve consultar `/health` se
precisar confirmar que a inferência continua disponível.

- **llama-server nativo:** a configuração é composta em um único
  `--mcp-servers-json`, preservando os MCPs independentes. Requer build com
  suporte a MCP stdio; reinicie o servidor para registrar/remover as ferramentas.
- **Modo universal:** publica `.crono-agent/mcp-servers.json` (formato genérico)
  e `.crono-agent/opencode-mcp.json` (formato OpenCode). As ferramentas são
  separadas das modalidades e capacidades intrínsecas do modelo.
- **OpenCode global:** com modo universal/global ativo, sincroniza a entrada
  gerenciada `crono_huggingface`, preservando Blender e outros MCPs. Mudanças
  externas conflitantes não são sobrescritas. Reabra o harness para reler config.
- **Outros harnesses:** importe a configuração MCP publicada. Um cliente
  somente OpenAI-compatible **não recebe MCP automaticamente**; precisa
  suportar MCP ou oferecer sua própria ponte de ferramentas.

Ativar com um modelo já confirmado republica o perfil universal; não reinicia
a inferência automaticamente. Desativar também bloqueia novas chamadas em
adaptadores já conectados (uma consulta em andamento pode terminar).

Exemplo para pedir ao agente:

> Pesquise datasets públicos de código em português no Hugging Face. Confira
> a licença e a estrutura antes de escolher um. Leia apenas cinco exemplos e
> proponha uma avaliação para o modelo local, sem baixar a base inteira.

As ferramentas ficam disponíveis, mas o modelo/harness ainda precisa decidir
chamá-las corretamente. Não é uma garantia de capacidade de tool calling.

## Privacidade, custos e limites

- Consultas públicas funcionam sem token. Opcionalmente defina `HF_TOKEN` no
  ambiente do launcher e do cliente MCP; ele não é gravado nem exportado nas
  configurações geradas. Não coloque tokens no Git ou em capturas de tela.
- Consultas enviam ao Hugging Face o texto pesquisado, IDs dos repositórios e
  seleções de dados. Não enviam automaticamente conversas, GGUFs ou documentos
  locais. A busca do modelo envia seu nome/origem quando solicitada.
- O explorador é leitura: não expõe Jobs pagos, upload, escrita ou execução de
  Spaces. Ele não substitui o MCP Loop nem o MCP separado do Crono Matrix.
- Conteúdo remoto é dado não confiável. A Web não executa HTML/scripts de
  model cards nem carrega imagens remotas dos READMEs.
- Respostas limitadas a 2 MiB, timeout de rede e cache de até 32 consultas.
  Limites do provedor (429), falta de rede e acesso negado têm mensagens claras.
- Avisos automáticos de lançamentos continuam governados pela preferência
  própria do radar, separada da chave de ferramentas para agentes.

## Validação reproduzível

Contratos locais (incluem fixtures, não demonstram disponibilidade remota):

```bash
./.venv/bin/python -m unittest tests.test_hf_mcp -v
```

Integração **real**, opt-in, com o MCP oficial e o adaptador stdio externo:

```bash
CRONO_TEST_HF_LIVE=1 ./.venv/bin/python -m unittest tests.test_hf_mcp.HuggingFaceLive -v
```

Desktop real, requer sessão gráfica e rede; usa configuração temporária,
não carrega modelos nem modifica a configuração pessoal:

```bash
CRONO_TEST_HF_DESKTOP=1 ./.venv/bin/python -m unittest tests.test_hf_desktop_live -v
```

Nesta integração foram exercitados: busca de modelos/datasets/Spaces, ficha,
README, amostra de cinco linhas e chamada por stdio. Navegador real validou
busca → ficha → dataset → amostra, sem erros JavaScript ou overflow horizontal
em 1440/1024/390 px. Tk real validou busca, ficha e amostra com redimensionamento.
Isso não é benchmark de inferência nem comprova chamadas autônomas por todos
os modelos/harnesses; essas dependem da próxima sessão com a integração ativa.

Em 08/09/2026, `opencode mcp list --pure` também confirmou
`crono_huggingface connected`, com configuração e diretórios XDG temporários.
A suíte completa (`python -m unittest discover -s tests -q`) executou 127 testes
sem falhas, separando quatro testes opt-in. Conexão MCP não equivale a um
modelo ter feito uma chamada autônoma de ferramenta.
