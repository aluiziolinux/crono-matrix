# Fidelidade do adaptador v3.1 no Bonsai convencional

O controle é o T3 ω=.10 da [calibração de regressões](AUDITORIA_REGRESSOES_LOOPCD.md#resultado-da-matriz). O X99 original e esse T3 são reutilizados pelo hash de seus escores selados. A comparação mantém janela 40.960, teto 32.768, mesmos prompts, samplers, seeds, esforços, ferramentas e oráculos. O GGUF autocontido e seus 851 tensores originais ficam byte a byte iguais.

| Braço novo | Única alteração sobre o T3 da calibração | Execuções |
|---|---|---:|
| Epsilon | RMSNorm aprendida da WorkspaceEntry e do CrossPassMixer: `1e-6 → 1e-5` | 6 |
| Pensamento | LoopCD só entre os delimitadores de pensamento; ε anterior e guarda desativada | 4 |
| Outliers | Guarda de canais da referência vLLM (limiar `8 × RMS`); ε anterior e LoopCD sem máscara de pensamento | 4 |

Os braços de orientação usam os dois C++17 e dois causais da seleção congelada. Nenhuma configuração soma a correção de ε e os novos mecanismos. A combinação dos dois mecanismos aparece somente na sonda matemática sintética, sem geração cognitiva.

## Epsilon

No build experimental, só `recurrent_graph.cpp` muda: os três usos de normalização aprendida (estado e âncora da WorkspaceEntry, mensagem do CrossPassMixer) usam `1e-5`. RMS Match da âncora e de LoopCD continuam em `1e-6`; nenhuma norma do backbone foi editada. O `llama-server` e as demais bibliotecas do T3 anterior são iguais por SHA-256. A troca da biblioteca efetivamente carregada foi conferida pelo mapa do PID.

Nos três prefixos fixos, em ambas as passagens adicionais, as saídas da WorkspaceEntry e de todos os mixers no **forward completo** concordaram com o oráculo F64 dos pesos v3.1 a erro L2 relativo de até **`8,40 × 10⁻⁸`**. Na mesma geometria, o restore a 40.960 repetiu integralmente logits e estado. A primeira tentativa de validação falhou porque o symlink do SONAME ainda levava ao T3 anterior; ela foi separada das evidências do build corrigido. O arquivo `adapter-fidelity-v1/epsilon-gate.json` identifica as provas válidas.

**Resultados dos seis casos, executados uma única vez com ε corrigido:**

| Configuração | Semântica | Operação | Evidência causal | Tokens de raciocínio | s/acerto operacional | Prefill / decode (tok/s) | Pico do PID |
|---|---:|---:|---:|---:|---:|---:|---:|
| X99/T1 reutilizado | 6/6 | 5/6 | 1/2 | 25.402 | 131,5 | 431,4 / 43,0 | 7.526 MiB |
| T3 .10 anterior | 5/6 | 4/6 | 2/2 | 18.518 | 216,7 | 274,4 / 24,7 | 9.214 MiB |
| T3 .10, ε corrigido | 6/6 | 4/6 | 2/2 | 21.461 | 249,4 | 269,0 / 24,2 | 9.214 MiB |

O C++17/1201 XHigh passou a compilar e terminar corretamente nos testes; antes, o verificador expirava porque os mutexes permaneciam ocupados. Com a correção, os dois C++17 ainda entregaram código cercado por Markdown, falhando a instrução de entregar só o fonte. Os dois C99 e os dois causais preservaram os acertos. O pico do PID ocorreu com **880 MiB externos** na mesma amostra. Nenhum dos seis casos atingiu o teto.

## Máscara por token e guarda de outliers

O plugin de referência vLLM aceita uma máscara de pensamento explícita; seu fallback sem informações do prefixo desativa orientação em slices que não contêm tags. O porte usa a semântica da **máscara explícita**, mantendo o estado causal entre microbatches. Os delimitadores vêm do tokenizer do GGUF (`<think>` = 248068 e `</think>` = 248069), conferidos contra o template de chat real. A abertura está ativa; o fechamento já está inativo (`include_end_token=false`). Um token fora desses trechos recebe a saída recorrente sem extrapolação. A terceira passagem, os estados KV/GDN/conv e as LoRAs da coda continuam ativos.

A máscara é calculada por posição no contexto textual único. Somente os bits da fase acompanham o checkpoint, enquanto os estados de inferência continuam no dispositivo. Restore recoloca os bits do prefixo, e o sufixo recalculado pode seguir outra sequência de tags. Posição zero começa fora de pensamento. O modo de máscara nesta etapa é limitado a texto, pois as posições M-RoPE de mídia não obedecem à mesma correspondência token–posição.

A guarda vLLM determina `keep = |f| ≤ 8 × RMS(f)` em cada linha, com ε `1e-6`. O padrão do plugin é guarda desligada; **8** vem do valor padrão da função de referência, usado aqui como intervenção isolada. Somente canais `keep` entram na extrapolação e na escala de RMS Match; o divisor da média é a quantidade de canais mantidos. Os demais canais são preservados exatamente. Todos os cálculos neurais usam operadores CUDA existentes. Nos seis prefixos arquivados do T3, a guarda excluiria apenas 1 a 3 dentre 5.120 canais, que concentram aproximadamente 13% a 58% da norma quadrática da linha.

Na sonda sintética, os erros máximos absolutos contra o oráculo F64 foram `3,11 × 10⁻⁸` para máscara, `2,80 × 10⁻⁸` para guarda e `1,78 × 10⁻⁸` para a composição; os canais fora da orientação foram preservados exatamente. Desligar as duas intervenções na nova árvore reproduziu as impressões digitais de logits e estado do T3 anterior.

No modelo completo, as sondas dos dois perfis reproduziram logits e estado KV/GDN/convolucional byte a byte após restaurar um checkpoint e abandonar o ramo alternativo, dentro do raciocínio e na fronteira de fechamento. O teste HTTP revisado executou dois pedidos frios e dois ramos quentes: ambos restauraram dentro de `<think>`, com **3.336 tokens reutilizados**, e produziram IDs e logprobs iguais entre si. Em **22 lotes**, os bits auditados corresponderam às posições reais do template; no fechamento, a orientação passou a zero. Evidências no diretório indicado por `thinking-gate.json` e `outliers-gate.json`.

**Resultados dos quatro casos em cada braço isolado:**

| Configuração | Semântica | Operação | Evidência causal | Tokens de raciocínio | s/acerto operacional | Prefill / decode (tok/s) | PID / externa (MiB no pico) |
|---|---:|---:|---:|---:|---:|---:|---:|
| X99/T1 reutilizado | 4/4 | 3/4 | 1/2 | 15.899 | 141,6 | 429,6 / 43,3 | 7.526 / 899 |
| T3 .10 anterior | 3/4 | 2/4 | 2/2 | 14.470 | 344,2 | 275,3 / 24,6 | 9.214 / 886 |
| T3 .10, só pensamento | 4/4 | 2/4 | 2/2 | 23.154 | 550,3 | 273,1 / 23,4 | 9.214 / 899 |
| T3 .10, só guarda de outliers | 4/4 | 3/4 | 2/2 | 22.858 | 357,8 | 280,2 / 23,8 | 9.212 / 882 |

As duas variantes corrigiram a execução do C++17/1201 XHigh, ainda com cerca Markdown. A guarda também recuperou o C++17/773 XHigh: foi o único braço novo que entregou fonte sem cercas e passou o verificador nesse caso. Os dois causais mantiveram cobertura e conclusão corretas em ambas as variantes. Nenhuma execução alcançou o teto.

**Conclusão:** a correção de ε melhorou a fidelidade numérica e recuperou um acerto semântico; a guarda de outliers foi a única intervenção que recuperou também um acerto operacional. A máscara recuperou semântica, sem ganho operacional, e produziu mais tokens de raciocínio. A guarda empatou com o X99 em operação no recorte de quatro casos, com acertos em casos diferentes, e levou mais tempo por acerto. Esses resultados não demonstram superioridade geral. As **14 novas execuções** fecharam a etapa; os braços não foram combinados, promovidos ou ampliados.

Os manifestos, patches, resultados progressivos e logs estão em `.crono-runtime/experiments/caare-conventional-depth-20261203/adapter-fidelity-v1/`.
