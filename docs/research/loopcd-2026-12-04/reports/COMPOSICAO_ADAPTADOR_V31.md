# Composição controlada do adaptador v3.1

O estudo compara três braços do Bonsai convencional PTQ1_0, em T3, ω=.10, com o adaptador v3.1 F32. A janela é 40.960 e o teto de geração é 32.768. O GGUF autocontido, os 851 tensores originais e o projetor são os mesmos da [calibração anterior](AUDITORIA_REGRESSOES_LOOPCD.md). O ε do RMS Match e as normalizações do backbone permanecem intactos.

| Braço | ε da normalização aprendida | Guarda `8 × RMS` | Máscara de pensamento |
|---|---:|:---:|:---:|
| A | `1e-5` | Sim | Não |
| B | `1e-5` | Não | Sim |
| C | `1e-5` | Sim | Sim |

São quatro cenários por braço: C++17 XHigh (773 e 1201), causalidade 171 (Medium e XHigh). Os escores de X99/T1, T3 sem correções e das três [intervenções isoladas](FIDELIDADE_ADAPTADOR_V31.md) foram verificados pelo SHA-256 e reutilizados. O executor e os oráculos são os mesmos; o resultado é pontuado tal como foi gerado.

## Validação anterior à pontuação

O build de composição deriva da cópia de orientação. Leva apenas a correção de ε já validada e a combinação explícita da máscara e da guarda no seletor. Com as duas desabilitadas, deve produzir as mesmas impressões digitais de logits e estado que o braço ε isolado.

Em cada braço, são observados tensores do forward completo nos prefixos históricos após coleta causal, após o fechamento no JSON, na decisão de locking do C++17 e exatamente em `</think>`. O oráculo recompõe em F64 as duas WorkspaceEntry, os 32 mixers e a orientação antes da coda. Com máscara ativa no perfil, a abertura inclui o token `<think>`; o próprio `</think>` e os tokens posteriores recebem a saída T3 sem orientação. Na guarda, os canais excluídos não entram na média do RMS Match. Aos canais inativos, exige-se igualdade **dos bits F32**, além da tolerância numérica para os canais orientados.

As sondas verificam a igualdade dos logits e do estado lógico KV/GDN/convolucional após restore na mesma partição, abandonando uma trajetória alternativa. Para B e C, o servidor também verifica as tags do template real e faz dois restores dentro do pensamento, comparando os bits da máscara a frio e a quente. Não há reconfiguração de samplers, alteração de tokens gerados ou reclassificação dos escores.

Os manifestos, logs, evidências dos gates e comparações por cenário ficam em `crono-matrix-product/.crono-runtime/experiments/caare-conventional-depth-20261203/adapter-composition-v1/`.

## Resultado — 4 de dezembro de 2026

**12 de 12 execuções novas concluídas**, sem truncamentos, às 00h24. Os SHA-256 dos controles e resultados conferiram. As 12 requisições iniciais foram iguais às dos controles, cada uma no seu cenário. O GGUF manteve SHA-256 `fb725d1cad1a795944edf4237ba3cf48345220c74b006d09ac3793f85d78e566`. A porta de laboratório foi liberada ao término.

O build com máscara e guarda desligadas reproduziu os fingerprints de logits e estado do ε isolado. No forward completo, os erros relativos L2 máximos da orientação contra F64 foram **`5,32 × 10⁻⁸` em A e C** e **`1,22 × 10⁻⁷` em B**. A preservou de 1 a 7 canais protegidos por linha nas quatro sondas; C preservou o canal protegido na linha ainda em pensamento. B e C preservaram os **5.120 canais bit a bit** no próprio `</think>` e nas duas linhas da resposta final. Os três braços restauraram logits e KV/GDN/convolução exatamente com a mesma geometria. Os testes HTTP de B e C recuperaram **3.336 tokens** em cada uma das duas retomadas e verificaram a máscara em **22 lotes** por braço.

| Configuração | Semântica | Operação | Cobertura causal | Tokens de raciocínio | s/acerto operacional |
|---|---:|---:|---:|---:|---:|
| X99/T1 original | 4/4 | 3/4 | 1/2 | 15.899 | 141,6 |
| T3 .10 anterior | 3/4 | 2/4 | 2/2 | 14.470 | 344,2 |
| Só ε corrigido | 4/4 | 2/4 | 2/2 | 17.414 | 409,0 |
| Só máscara | 4/4 | 2/4 | 2/2 | 23.154 | 550,3 |
| Só guarda | 4/4 | 3/4 | 2/2 | 22.858 | 357,8 |
| **A — ε + guarda** | **4/4** | **3/4** | **2/2** | **14.420** | **232,0** |
| B — ε + máscara | 4/4 | 2/4 | 2/2 | 12.518 | 307,3 |
| C — ε + guarda + máscara | 4/4 | 2/4 | 1/2 | 13.949 | 333,3 |

O tempo por acerto inclui o tempo de todas as execuções, inclusive as que falharam. Prefill/decode (tok/s): A **279,3/24,4**; B **275,0/24,5**; C **277,2/24,5**. Pico amostrado do PID e uso externo na mesma amostra: A **9.212/866 MiB**; B **9.214/861 MiB**; C **9.212/861 MiB**.

| Cenário | A | B | C |
|---|---|---|---|
| C++17 / 773 / XHigh | Acerto | Formato: cercas Markdown | Acerto |
| C++17 / 1201 / XHigh | Formato: cercas Markdown | Formato: cercas Markdown | Formato: cercas Markdown |
| Causal / 171 / Medium | Acerto | Acerto | Acerto |
| Causal / 171 / XHigh | Acerto | Acerto | Cobertura incompleta; conclusão correta |

Não houve falhas de compilação, execução ou lógica nos três braços. No Causal XHigh, C identificou `load` e `table`, o limiar 58 e `suppress_replay`, mas não completou o conjunto de intervenções pareadas exigido pelo oráculo. Com `warm=false`, faltou verificar a correção em carga 58; com `warm=true`, faltou a medição de carga baixa (12) sob as demais condições iguais. A correção foi testada em carga 71 nos dois estados de `warm` e em 58 com `warm=true`.

**A é a composição mais promissora neste recorte.** Comparada à guarda isolada, preservou os quatro escores semânticos, os três operacionais e toda a cobertura causal, com **36,9% menos tokens de raciocínio** e **35,2% menos tempo por acerto operacional**. Empatou em operação com X99/T1, em casos diferentes, e permaneceu mais lenta por acerto. B gerou o menor total de raciocínio, mas não recuperou nenhuma das duas entregas C++17. Em C, acrescentar a máscara a A removeu o acerto operacional de causalidade XHigh sem resolver C++17/1201. A etapa encerrou sem promoção, T4 ou outra bateria.
