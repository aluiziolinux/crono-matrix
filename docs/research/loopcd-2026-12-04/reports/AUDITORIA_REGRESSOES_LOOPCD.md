# Regressões do LoopCD no Bonsai convencional

## Trajetórias do piloto

A auditoria lê os 24 cenários a 32.768 tokens: **48 respostas finais e 118 streams SSE**, incluindo o raciocínio, os pedidos e os retornos de ferramentas nas rodadas intermediárias. `regression-calibration-v1/behavior-audit.json` registra os hashes dos pedidos, streams e escores, além de diagnósticos, chamadas e janelas repetidas de 12 palavras. O executor e os oráculos originais permanecem congelados.

Na tabela, cada célula mostra semântica/operação. Um acerto semântico em C++ pode compilar e passar o driver mesmo quando a presença de Markdown ou explicações impede o uso direto como fonte.

| Família | Seed | Esforço | X99/T1 | T2 .10 | Observação |
|---|---:|---|---|---|---|
| C99 | 171 | Medium | ✓/✓ | ✓/✓ | Ambos entregam fonte válida; T2 encurta o raciocínio. |
| C99 | 171 | XHigh | ✓/✓ | ✓/✓ | T2 usa 9.737 tokens de raciocínio contra 4.287 do T1. |
| C99 | 773 | Medium | ✓/✓ | ✗/✗ | T2 emite `NULL` sem `<stddef.h>`; não compila. |
| C99 | 773 | XHigh | ✓/✓ | ✓/✓ | Ambos corretos apesar de raciocínio longo e repetido. |
| C99 | 1201 | Medium | ✗/✗ | ✓/✓ | `NULL` sem `<stddef.h>` também ocorre no T1. T2 resolve. |
| C99 | 1201 | XHigh | ✓/✓ | ✗/✗ | T2 volta a emitir `NULL` sem `<stddef.h>`. |
| C++17 | 171 | Medium | ✗/✗ | ✓/✗ | T1 usa mutex por ponteiro `const`; T2 passa o driver, mas emite cercas. |
| C++17 | 171 | XHigh | ✓/✓ | ✓/✓ | Ambos entregam apenas fonte funcional. |
| C++17 | 773 | Medium | ✓/✗ | ✓/✗ | Ambos emitem Markdown; T1 agrega explicação. T2 redefine `Account` no arquivo que o driver compila separadamente. |
| C++17 | 773 | XHigh | ✓/✓ | ✓/✗ | T2 raciocina mais, repete o código e escolhe explicitamente a cerca; o driver passa. |
| C++17 | 1201 | Medium | ✓/✗ | ✓/✗ | Ambos emitem cercas; T1 agrega explicação. |
| C++17 | 1201 | XHigh | ✓/✓ | ✗/✗ | T2 compila, mas o teste expira: `std::lock` adquire dois mutexes sem RAII nem `unlock`, inclusive com retornos antecipados. Também emite cerca. |
| Causal | 171 | Medium | ✓/✗ | ✗/✗ | T1 tem conclusão correta, cobertura incompleta. T2 cobre os testes, preenche `cause` com os valores. |
| Causal | 171 | XHigh | ✓/✓ | ✗/✗ | T2 cobre os testes, considera `["load","table"]` e escolhe explicitamente `[58,"legacy"]`. |
| Causal | 773 | Medium | ✗/✗ | ✗/✗ | T1 também usa `[58,"legacy"]`. T2 acrescenta `false` apesar de rejeitar `warm` no próprio raciocínio. |
| Causal | 773 | XHigh | ✓/✓ | ✓/✓ | Ambos identificam os fatores, limiar 58 e a intervenção. |
| Causal | 1201 | Medium | ✓/✓ | ✓/✓ | Ambos corretos com limiar 36; T2 usa 5.303 tokens de raciocínio contra 1.887. |
| Causal | 1201 | XHigh | ✓/✓ | ✓/✓ | Ambos corretos com limiar 36. |
| Autonomia | 171 | Medium | ✓/✓ | ✓/✓ | Ambos completam as cinco ações exigidas. |
| Autonomia | 171 | XHigh | ✓/✓ | ✓/✓ | Idem. |
| Autonomia | 773 | Medium | ✓/✓ | ✓/✓ | Idem. |
| Autonomia | 773 | XHigh | ✓/✓ | ✓/✓ | Idem. |
| Autonomia | 1201 | Medium | ✓/✓ | ✓/✓ | Idem. |
| Autonomia | 1201 | XHigh | ✓/✓ | ✓/✓ | Idem. |

**O que foi perdido.** Dos seis cenários selecionados, cinco perderam semântica e cinco operação, com sobreposição. O T2 ganhou semântica no C99/1201 Medium e no C++17/171 Medium. Só o primeiro foi ganho operacional.

**Fatores versus valores.** Nas duas perdas causais, o T2 escreveu no raciocínio que a perda ocorre com `load >= 58` e tabela `legacy`, que `warm` não altera o resultado e que `suppress_replay` resolve. Os outros três campos do JSON final conferem. Em 171/XHigh, a própria trajetória considera os nomes e os rejeita em favor dos valores. Em 773/Medium há uma contradição adicional: o candidato exclui `warm` da explicação, mas o introduz no JSON como `false`, criando um terceiro elemento. Esse caso não entra na calibração porque o T1 já falhava.

**Encerramento e repetições.** Todos os cenários terminaram com `stop`; nenhum consumiu o teto. No C++17/1201 XHigh, o T2 encerra após 889 tokens de raciocínio contra 5.742 no T1 e declara “atômico sob lock” após só verificar a aquisição. Nos dois C99 regredidos, ele revisa a aritmética e afirma conformidade C99 sem revisar a declaração de `NULL`. Isso documenta ausência de uma etapa de revisão, sem demonstrar que uma mudança da probabilidade de EOS a causou. C++17/773 XHigh tem o padrão oposto: 6.584 tokens de raciocínio e 226 janelas de 12 palavras repetidas no T2 contra 4.385 e 120 no T1, com duas versões essencialmente iguais do código próximas do fim. Não houve chamadas idênticas de ferramenta repetidas no mesmo cenário nem erros do broker; os ensaios causais variam a combinação de fatores.

## Implementação

Referências locais: `references/loopedqwen/looped_qwen38.py` e `vllm_looped_qwen38/vllm_looped_qwen38/{layers.py,modeling_looped_qwen3_5.py,loop_guards.py}` do laboratório anterior. O alvo é o fork `prism-source` derivado do X99.

| Controle | Verificação |
|---|---|
| Ordem e estados | Prelúdio L0–23 → core congelado L24–39 → entrada recorrente e mixer **antes** de cada bloco adicional → LoopCD → coda L40–63 → norm final e logits. A entrada é ancorada na saída da L23; todos os mixers de uma passagem leem a mesma saída da passagem anterior. O estado é endereçado por passagem e camada: slots originais para pass 0; 64–79 para pass 1; 80–95 para pass 2. As projeções continuam lendo os pesos originais de L24–39. |
| Workspace e Mixer | A referência usa `anchor + tanh(gs)*(rms_match(norm_s(prev),anchor)-anchor) + gm*B*A([norm_s(prev),norm_a(anchor)])`. Mixer: `x + dk*x + gamma*B*A(norm(prev))`. Os gates aprendidos somam base, passagem e restante. A ordem bate; a normalização aprendida diverge em ε: GGML usa `1e-6`, MLX/vLLM usam `1e-5`. O RMS **match** usa `1e-6` nos dois. |
| Índices, LoRA e coda | T2 usa `(pass,remaining)=(0,0)`; T3 usa `(0,1),(1,0)`. A recorrência testa `2*B[(A*x)*(1+pass+remaining)]` (α/r = 32/16). Os 16 blocos extras têm 6 projeções por bloco; o pass 0 não aplica esses deltas. L40–51 têm 72 LoRAs sem índices; L52–63 e a projeção vocabular não recebem LoRA v3.1. |
| PTQ1_0 e GDN | O caminho ternário usa o Hadamard da projeção base; a LoRA vê o primal, nunca o tensor rotacionado. A carga aplica a conversão grouped→tiled uma vez em 84 tensores: Q/K não mudam, V e os gates usam `3*(h%16)+h/16`; a projeção de saída remapeia as colunas de A para a entrada primal já tiled. Q4_0 no KV e kernels/normas GDN do X99 são mantidos; não são a mesma aritmética BF16 do Qwen denso usado na referência. |
| LoopCD | `g = f + ω(f−r)`; `r` é o penúltimo estado completo do core. A escala é `RMS(f)/RMS(g)` por token, com ε `1e-6`. O sinal é extrapolativo, ω positivo. `ω=0` não adiciona orientação. Esse é o caminho de referência **sem máscara e sem guarda de outliers**. A implementação vLLM também oferece máscara por token pensando e guarda de outliers. Neste porte, ω é global ao contexto e atua também no prefill e na resposta final; uma comparação com o perfil mascarado exige outro diagnóstico. |

Igualdade do arquivo embutido com o overlay e repetibilidade do checkpoint provam as propriedades correspondentes do porte. Ambas as rotas compartilham o grafo; essas comparações não detectam um erro matemático comum. As sondas usam os logits integrais e tensores do **forward do modelo completo** em prefixos fixos, com identificação de camada, passagem e fase. A auditoria offline recompõe WorkspaceEntry, os 16 mixers por passagem, o LoopCD e LoRAs amostradas com o checkpoint original; uma variante exclusiva da sonda troca somente ε da normalização aprendida. A comparação é condicionada aos estados do próprio backbone ternário; não equivale a reproduzir integralmente o Qwen BF16 no vLLM.

## Calibração

Os seis cenários selecionados são C99/773 Medium, C99/1201 XHigh, C++17/773 XHigh, C++17/1201 XHigh, causal/171 Medium e causal/171 XHigh. Em todos, usa-se a janela de 40.960, teto de 32.768, o mesmo X99 derivado, samplers, pedidos, seeds, esforços e oráculos congelados. A seleção registra **12 células reutilizadas + 18 novas de T2 + 24 novas de T3 = 54 células**. T3 depende do gate técnico no arquivo convencional. Os resultados parciais ficam em `.crono-runtime/experiments/caare-conventional-depth-20261203/regression-calibration-v1/results.json`.

Trata-se de uma amostra condicionada a perdas de T2 .10. A recuperação é evidência diagnóstica nestes casos; não estima ganho global nem generalização. Um melhor resultado na matriz só é elegível para avaliação inédita após autorização separada.

### Resultado da matriz

As **42 novas execuções** terminaram às **19h11 de 03/12**. Com as 12 reutilizadas, há 54 células completas, exclusivamente nos seis casos selecionados. As colunas de recuperação contam apenas os cinco acertos semânticos e os cinco operacionais que o T2 .10 havia perdido.

| Configuração | Semântica / operação (de 6) | Recuperados: sem./oper. (de 5) | Evidência causal (de 2) | Tokens de raciocínio | s/acerto operacional | Prefill / decode (tok/s) | PID / externa (MiB no pico do PID) |
|---|---:|---:|---:|---:|---:|---:|---:|
| X99/T1 | 6 / 5 | 5 / 5 | 1 | 25.402 | 132 | 431 / 43,0 | 7.526 / 899 |
| T2 .00 | 4 / 3 | 4 / 2 | 2 | 56.994 | 756 | 331 / 26,5 | 8.858 / 1.006 |
| T2 .05 | 3 / 2 | 2 / 2 | 2 | 22.469 | 417 | 329 / 30,1 | 8.858 / 938 |
| T2 .10 | 1 / 0 | 0 / 0 | 2 | 18.323 | — | 339 / 30,4 | 8.858 / 878 |
| T2 .15 | 3 / 2 | 2 / 2 | 1 | 19.195 | 358 | 334 / 30,1 | 8.858 / 930 |
| T3 .00 | 4 / 3 | 3 / 2 | 2 | 31.004 | 493 | 324 / 23,5 | 9.212 / 888 |
| T3 .05 | 4 / 3 | 4 / 2 | 2 | 20.327 | 319 | 281 / 24,5 | 9.214 / 882 |
| **T3 .10** | **5 / 4** | **4 / 3** | **2** | **18.518** | **217** | **274 / 24,7** | **9.214 / 886** |
| T3 .15 | 5 / 3 | 4 / 2 | 2 | 19.633 | 307 | 278 / 24,5 | 9.214 / 862 |

Tempo por acerto inclui todas as seis execuções, inclusive erros. Uma execução de T2 .00 alcançou o teto. **T3 .10 é o melhor recorrente neste recorte.** Corrigiu os dois C99 e ambas as conclusões causais, incluindo a causal/171 Medium que o T1 acertou semanticamente com cobertura incompleta. Ainda falhou operacionalmente nos dois C++17. T3 .00 e T2 .05 fornecem controles úteis: cada um resolve um dos dois C++17, em cenários diferentes. Variar ω na mesma profundidade recuperou parte das perdas, e passar de T2 .10 para T3 .10 recuperou outras; o resultado não isola profundidade dos índices de condicionamento que a acompanham. Nenhuma configuração recorrente igualou o X99 no agregado.

### Sondas neurais

Os seis prefixos fixos cobrem ferramenta, encerramento do raciocínio e pontos de escolha no JSON e no código (`neural-1796336148358020864/neural-metrics.json`). Após as evidências causais, em T2 .10, as normas L2 dos estados do core foram **80,48 e 82,64**, cosseno **0,99485**, correção contrastiva efetiva L2 **0,813** e contribuições LoRA entre **0,059 e 7,758**. T3 .10 deu cossenos **0,99508 e 0,99725** e correção efetiva **0,615**. O oráculo F64 confirmou sinal e escala do LoopCD a erro relativo de ordem `1e-7` nesses pontos. As ativações foram coletadas do forward integral e as distribuições reportadas vêm da versão sem os taps ativos, pois ligar o callback também modifica a segmentação e os logits.

No prefixo **da trajetória que já havia escolhido escrever valores**, o primeiro token divergente rumo a `58` tem mais de **99,9%** de probabilidade nos dois braços e nas ablações; a alternativa rumo a `"load"` tem menos de **0,07%**. Isso localiza a falha **antes dessa escolha de token**, sem mostrar que o T1 adota os valores em sua própria trajetória. Após o último retorno da ferramenta, antes desse raciocínio final, a KL de T2 .10 para T2 .00 no prefixo fixo foi `0,000324` nat. Na abertura do C++ com a trajetória regredida, o início da cerca foi mais provável que `#include` em todos os braços. A sonda não demonstra uma regra geral de redução de entropia ou aumento de EOS que explique a regressão.

Corrigir o ε da normalização aprendida para `1e-5` em cópia separada aproxima as ativações medidas do oráculo nessa convenção. Os logits do forward mudam (`0,319` de diferença máxima na primeira posição após evidências para T2 .10), mas a escolha condicional no campo `cause` continua favorecendo o valor. O desvio de ε é real; seu efeito sobre os escores não foi isolado por este teste. Nenhum resultado foi reclassificado ou repetido com essa correção.
