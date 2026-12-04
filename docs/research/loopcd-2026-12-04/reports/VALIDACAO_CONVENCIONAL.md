# CAARE recorrente no Bonsai convencional — 03/12/2026

O alvo desta etapa é melhorar o **Bonsai original PTQ1_0 convencional**. O experimento usa os 64 blocos de `Ternary-Bonsai-2.5-27B-PTQ1_0.gguf` e a base do motor Prism X99 homologado, sem cabeça MTP. A produção Build B/D2 continua independente.

## Origem verificada

| Artefato | Identidade |
|---|---|
| GGUF convencional | 5.993.834.848 B; 851 tensores; SHA-256 `929560ec9d37cf3cadd4b00cc87b51c570082a628dd830b4692dc0b2ed18dbbe` |
| Sidecar convencional | modo `0644`; SHA-256 `ff499fa0b56505260476b52f01da607238a894bfad7ae7ca84cc2af6d15be70c` |
| Motor convencional | Prism X99 `910442b0ce1128ef85d7730cbcae835cce60cdd4`, patch Native Chat homologado; cópia das bibliotecas GGML do X99 com os mesmos hashes |
| GGUF experimental | `Bonsai-2.5-PTQ1_0-v31.experimental.gguf`, 6.245.317.664 B; 1.533 tensores; SHA-256 `fb725d1cad1a795944edf4237ba3cf48345220c74b006d09ac3793f85d78e566` |

Ver [homologação X99](../../docs/BONSAI_25_PQ2_PRISM_X99.md), [sidecars restauradas](../../docs/BONSAI_25_MTP_ENCERRAMENTO_2026-12-03.md) e `launcher-validation.json` do encerramento. O empacotador verificou os 851 descritores e hashes originais, igualdade byte a byte de toda a região de dados original (inclusive preenchimento) e os 682 payloads F32. O GGUF novo não contém bloco 64 de pesos, tensores `nextn`/MTP ou metadados de especulação.

O laboratório `caare-conventional-depth-20261203/` tem clone próprio do X99, com o patch de UI homologado. O motor experimental reutiliza as bibliotecas CUDA do X99, verificadas byte a byte. Foram transferidos os operadores WorkspaceEntry, CrossPassMixer, Gated Workspace, LoRA, T2 e LoopCD-Hidden e o suporte ao checkpoint **do alvo** em CUDA. Os slots adicionais 64–79 são KV/GDN/convolução do core recorrente, não blocos de pesos. O loader Qwen35 convencional rejeita tensores/metadados NextN, o servidor experimental rejeita configuração de drafter, e nenhum carrier ou contexto MTP foi transferido. O controle T1 usa só o fluxo e os pesos convencionais.

## Gates e critérios de reutilização

- O oráculo de operadores, compilado contra os fontes transferidos e a CUDA do X99, deu erro absoluto máximo `9,53674e-7` em Workspace/Mixer/LoRA e `3,98129e-7` para LoopCD ω=.10 contra a referência F64. Foram carregados 682 tensores (251.426.816 B na CUDA), convertidas 84 projeções GDN na carga e verificadas 16 chamadas à passagem adicional.
- Em 4.096 e 40.960, o X99 homologado e a derivação em T1 produziram impressões digitais idênticas dos logits íntegros e bytes do estado, em prefill de 1.567 tokens e no decode subsequente. Em T2, restaurar checkpoint com idêntico particionamento reproduziu os logits e bytes de estado. A mudança de particionamento manteve o argmax nesse diagnóstico, com RMS de `0,03866` nos logits; não foi usada como critério de identidade byte a byte.
- O gate em 40.960 passou: X99/base e T1 empacotado coincidiram em IDs, top logprobs e impressões digitais dos logits e do estado; T2/base+overlay e T2 empacotado também coincidiram. No teste quente, os quatro modos restauraram checkpoint e reutilizaram 1.383 tokens. O grafo recorrente auditado ficou todo em CUDA; os quatro modos registraram 65/65 camadas em offload e zero planos de rollback especulativo. Evidências em `cuda-validation-1796316416448703182/`. O pico amostrado do PID foi 7.522 MiB no X99 e 8.884 MiB no T2 empacotado; o uso externo nessas mesmas amostras foi 861 e 855 MiB, respectivamente.
- Os inventários anteriores mostram igualdade de payload dos 851 tensores compartilhados entre os GGUFs base e MTP. A contagem de blocos e os metadados NextN diferem. Igualdade de peso compartilhado não certifica equivalência das requisições e da trajetória de inferência no Build B/OFF. **Nenhum dos 48 escores OFF daquele arquivo foi incorporado.** Os resultados históricos convencionais permanecem referência externa quando a janela, as tarefas ou o contrato não forem os deste piloto.

## Avaliação cognitiva

O confronto congelado conserva os 48 casos por braço, a mesma janela **40.960** e os mesmos prompts, seeds 171/773/1201, esforços Medium/XHigh, tetos 24.576/32.768 e oráculos CAARE. O braço A roda o X99 homologado com o GGUF convencional; B roda T2 com Gated Workspace, v3.1 F32 e LoopCD-Hidden ω=.10 num único GGUF convencional. A avaliação usa o broker sintético congelado e não conecta ferramentas de produção. Os relatórios progressivos ficam em `caare-conventional-depth-20261203/evaluation/results.json` e registram semântica, formato, operação, autonomia/causalidade, recuperação de chamadas, tokens de raciocínio, TTFT, prefill, decode e VRAM do processo e do sistema na mesma amostra.

A matriz de 288 e o comparativo D2 estão suspensos. O inventário `prior-d2-suspension.json` conserva 6 escores do braço A, 5 do B e a tentativa parcial do B, com SHA-256 dos arquivos. Nenhum desses resultados foi reclassificado. Nenhuma promoção foi autorizada.

O protocolo convencional ficou selado como `62155eb38866b8c39ba7b1dcf639cfa88f0a82d29dbb8136b5011e44f4c8c3fe`. O primeiro bloco iniciou após o gate CUDA. O diff reproduzível do núcleo (`conventional-recurrence.patch`) e o manifesto de fontes ficam no laboratório, separados do patch Native Chat homologado.

### Resultado final

Às 16:26 de 03/12, foram concluídas **96/96 execuções, 48/48 pares**, sem erro de infraestrutura ou truncamento. Em cada braço, os dois tetos produziram as mesmas respostas, chamadas e escores nos 24 cenários de família × seed × esforço. Os 48 pares de execução não representam 48 cenários independentes.

| Resultado | X99/T1 original | T2 + LoopCD-Hidden |
|---|---:|---:|
| Semântica | 42/48 | 36/48 |
| Operação | 36/48 | 28/48 |
| Operação C99 | 10/12 | 8/12 |
| Operação C++17 | 6/12 | 2/12 |
| Operação causalidade | 8/12 | 6/12 |
| Evidência de investigação causal | 8/12 | 12/12 |
| Operação autonomia | 12/12 | 12/12 |
| Tokens de raciocínio | 156.898 | 130.410 (−16,9%) |
| Tokens totais de saída por acerto operacional, incluindo falhas | 4.886 | 5.318 (+8,9%) |
| Tempo por acerto operacional, incluindo falhas | 116,3 s | 180,1 s (+54,8%) |
| TTFT mediana por requisição | 0,391 s | 0,468 s |
| Prefill / decode | 405,1 / 42,7 t/s | 325,8 / 30,3 t/s |
| Pico amostrado do PID / VRAM externa na mesma amostra | 7.540 / 914 MiB | 8.858 / 909 MiB |

Nos 26 pares com acerto operacional dos dois lados, T2 usou 5,9% menos tokens totais, mas levou 31,7% mais tempo. No oráculo causal, o candidato fez todos os experimentos exigidos com maior frequência e mesmo assim errou mais respostas finais; em três cenários distintos, `cause` continha valores como `58` e `legacy` em vez dos nomes dos fatores `load` e `table`. A tarefa de autonomia empatou; não houve retornos de erro do broker nos dois braços, portanto esse piloto não mede recuperação após falha de ferramenta. O resultado global favorece o X99 convencional nesta bateria. A evidência específica de investigação pode orientar uma ablação dirigida, separada desta campanha.
