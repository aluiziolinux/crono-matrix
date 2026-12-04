# Bonsai v3.1: F32 versus F16/F32 na RTX 3060

Comparação com o braço A da [composição](COMPOSICAO_ADAPTADOR_V31.md): Bonsai PTQ1_0 convencional, T3, LoopCD-Hidden ω=.10, ε aprendido `1e-5`, guarda `8 × RMS`, sem máscara. O GGUF continua com os 851 tensores Bonsai e os 682 tensores F32 do adaptador intactos. A variante converte os pesos elegíveis uma vez, durante a carga, e envia somente o resultado à GPU. O runtime separado é acionado por `CRONO_RD_PRECISION=f16`.

## Auditoria CUDA

No mesmo ambiente RTX 3060 GA106 (SM 8.6), as sondas usaram janela de 40.960, batch 2.024, ubatch 512, KV Q4_0, prefill fixo de 1.536 tokens e decode forçado de 96 tokens. A atribuição por operador usa um ubatch de 512 e um token de decode, com sincronização diagnóstica para separar os kernels. As taxas e a energia foram medidas separadamente, sem CUPTI nem sincronização por operador, pela mediana das três voltas depois do aquecimento.

| GPU — tempo somado dos kernels atribuídos | F32 prefill (512) | F16/F32 prefill (512) | F32 decode (1) | F16/F32 decode (1) |
|---|---:|---:|---:|---:|
| Projeções LoRA do núcleo | 23,068 ms | 27,497 ms | 3,219 ms | 3,133 ms |
| WorkspaceEntry, total atribuído | 2,010 ms | 2,054 ms | 0,126 ms | 0,110 ms |
| CrossPassMixer, total atribuído | 14,461 ms | 14,660 ms | 1,164 ms | 1,005 ms |
| Projeções LoRA da coda | 8,676 ms | 10,346 ms | 1,221 ms | 1,189 ms |
| Escalas e resíduos das LoRAs da coda | 14,869 ms | 14,889 ms | 0,196 ms | 0,196 ms |
| LoopCD e guarda | 1,575 ms | 1,576 ms | 0,041 ms | 0,041 ms |
| Prelúdio | 329,49 ms | 328,98 ms | 9,07 ms | 9,05 ms |
| Primeira passagem | 219,91 ms | 218,29 ms | 6,03 ms | 6,03 ms |
| Segunda passagem | 262,06 ms | 262,61 ms | 8,98 ms | 8,86 ms |
| Terceira passagem | 260,14 ms | 263,93 ms | 8,98 ms | 8,86 ms |
| Coda + cabeça | 345,24 ms | 345,72 ms | 11,28 ms | 11,25 ms |

No prefill F32, CUPTI registrou 420 GEMMs Tensor Core e 176 SGEMMs CUDA Core, mais reduções auxiliares. Na variante, os 596 GEMMs foram despachados para kernels Tensor Core com operandos F16, acumulação e saída F32 ([`cublasGemmEx`](https://docs.nvidia.com/cuda/cublas/)). O disassembly dos módulos carregados encontrou as sete assinaturas do braço F32 e as seis da variante (`loaded-kernels-sass.json`): `HMMA` nos 420 lançamentos F32 e `HMMA.*.F32` nos 596 mistos; `FFMA` sem `HMMA` nos 176 SGEMMs. As 596 conversões de operandos naquele ubatch custaram **20,00 ms** e representaram **6,54 GB lógicos** de leituras F32 e escritas F16. Eram 508 entradas distintas: algumas ativações foram convertidas mais de uma vez no prefill. No decode, os 596 GEMVs usaram CUDA Cores em ambos os braços. Na variante, a expansão do peso ocorre no registrador e a ativação segue F32; não há kernel de conversão nem staging de ativação por token. O GEMV F16/F32 observado também foi confirmado por `FFMA` no binário SM 8.6.

Na captura com geometria normal, prefill F32 → misto: **16.201 → 17.887 kernels**, 7 sincronizações em ambos; janela de 16 tokens de decode: **64.176 → 64.176 kernels**, 64 sincronizações em ambos. Os bytes observados em cópias CUDA foram iguais: prefill 35.512.336 H→D e 993.280 D→H; decode 4.842.368 H→D e 15.892.480 D→H. Esses contadores incluem os insumos do grafo e a leitura dos logits pela sonda; os intermediários neurais ficaram na GPU. Os pesos referenciados pelas 596 projeções somaram 397,94 → 198,97 MiB por passagem completa do grafo, contando reuso. Isso equivale a aproximadamente 79,7 → 42,0 GB/s de **payload de pesos por tempo de projeção** no token atribuído. São estimativas lógicas, que não incluem coalescência, caches ou reuso dentro do kernel. A consulta de contadores de DRAM e das unidades de execução foi bloqueada pelo driver (`CUPTI_ERROR_INSUFFICIENT_PRIVILEGES`); utilização percentual e largura de banda física não foram medidas.

## Desempenho fim a fim

| Métrica da trajetória fixa | Braço A F32 | F16/F32 |
|---|---:|---:|
| Prefill (tok/s) | 367,69 | 365,15 |
| Latência do prefill (1.536 tokens) | 4,177 s | 4,207 s |
| Decode (tok/s) | 24,85 | 24,76 |
| Latência por token de decode | 40,24 ms | 40,38 ms |
| Energia da placa, prefill | 706,5 J | 711,5 J |
| Energia da placa, 96 tokens de decode | 649,9 J | 653,1 J |
| VRAM do PID no pico | 8.050 MiB | 7.950 MiB |
| VRAM externa, na mesma amostra | 881 MiB | 861 MiB |
| Buffer residente do adaptador | 239,78 MiB | 125,09 MiB |

Energia aproximada pela potência total da placa via NVML, sem subtrair o consumo externo. O ganho direto de memória residente do adaptador foi **114,69 MiB**; o pico total do PID caiu **100 MiB**. A variante reduziu de 5,235 para 4,973 ms o tempo atribuído às projeções no decode (`−5,0%`), sem acelerar o decode completo. No prefill as projeções passaram de 35,98 para 42,31 ms. A precisão F32 das matrizes não apareceu como gargalo dominante: as projeções eram cerca de 2,5% do tempo de kernels atribuído no prefill e 11,8% no token de decode.

## Inventário e validação

São 370 matrizes F16: 192 A/B do núcleo, 144 A/B da coda, 2 de WorkspaceEntry e 32 de CrossPassMixer. Os outros 312 tensores do adaptador permanecem F32, incluindo tabelas de passe, gates e pesos de normalização. Os estados, RMS Match, LoopCD e guarda seguem F32 onde já usavam essa precisão; o KV continua Q4_0. O seletor novo afeta somente projeções do adaptador. O runtime e os artefatos estão em `crono-matrix-product/.crono-runtime/experiments/caare-conventional-depth-20261203/adapter-precision-v1/`.

O inventário `conversion.json` lista cada alias GGUF, nome original, forma, tipo na GPU e estatísticas. Os **60.128.768 coeficientes** residentes em F16 foram lidos da GPU pela sonda e comparados bit a bit à conversão independente após a reordenação dos heads GDN. Zero não finitos ou overflows; **289** valores não nulos foram arredondados a zero, **593.588** ficaram subnormais. Erro absoluto máximo `3,05 × 10⁻⁵`; erro relativo L2 máximo por matriz `2,18 × 10⁻⁴`. Nos 6.390.912 valores amostrados dos operandos de prefill, o maior módulo foi 65,33, sem overflows, com 9 arredondamentos a zero e 8.277 subnormais.

| Erro máximo por linha, isolado pelo oráculo F64 | Prefill: absoluto / L2 relativo | Decode: absoluto / L2 relativo |
|---|---:|---:|
| Conversão dos pesos | `8,92e-4` / `4,86e-4` | `8,27e-4` / `4,47e-4` |
| Conversão das ativações | `9,52e-4` / `6,17e-4` | 0 / 0 |
| CUDA contra o oráculo com os operandos efetivos | `4,06e-5` / `1,00e-5` | `5,24e-7` / `2,55e-7` |

O oráculo foi aplicado a 1.788 linhas de prefill (três por projeção) e 596 de decode. Na comparação de ponta a ponta, a primeira passagem foi idêntica nas quatro sondas. Nos demais estados ocultos, cosseno mínimo **0,999218** e maiores desvios absoluto e relativo L2 de **1,4282** e **3,96%**. As 1.056 contribuições LoRA registradas tiveram mediana L2 **0,37052 → 0,37011**; a mediana da variação relativa individual foi **0,38%** (máximo 7,96%). Em **101** vetores de logits, o argmax permaneceu igual; KL máxima **`5,00 × 10⁻⁴` nats**, desvio absoluto máximo **2,476**. No prefixo de maior KL, a margem de probabilidade entre os dois primeiros caiu de **0,2260** para **0,2092**.

As quatro máscaras da guarda selecionaram os mesmos canais em F32 e no runtime misto. Cada braço preservou os 1–7 canais protegidos exatamente em relação ao seu estado de entrada na guarda. Os logits e o estado KV/GDN/convolucional do runtime misto foram restaurados byte a byte após abandonar um ramo alternativo, com a mesma partição. O runtime novo com a precisão mista desligada também igualou as impressões digitais do braço A selado. Esses resultados aprovaram o início dos quatro casos cognitivos.

## Avaliação cognitiva e decisão

As quatro execuções novas foram concluídas em 4 de dezembro de 2026. As requisições iniciais foram idênticas às do braço A F32 arquivado, com os mesmos samplers, esforços, seeds, prompts e teto de 32.768. Os manifestos de execução, escores, evidências técnicas e referências reutilizadas conferiram. O GGUF permaneceu com SHA-256 `fb725d1cad1a795944edf4237ba3cf48345220c74b006d09ac3793f85d78e566`; o verificador de identidade também conferiu pesos, projetor e configuração de produção antes e depois. O PID do servidor mapeou o runtime do laboratório e reportou offload de 65/65 camadas.

| Métrica | A F32, reutilizado | A F16/F32, novo |
|---|---:|---:|
| Semântica | 4/4 | 4/4 |
| Operação | 3/4 | 3/4 |
| Cobertura investigativa causal | 2/2 | 2/2 |
| Tokens de raciocínio | 14.420 | 16.547 |
| Tempo por acerto operacional | 232,0 s | 264,1 s |
| Prefill / decode | 279,32 / 24,43 tok/s | 279,54 / 24,21 tok/s |
| VRAM do PID / externa no pico | 9.212 / 865,5 MiB | 9.102 / 856,1 MiB |

| Cenário | Resultado nos dois braços | Tempo F32 → F16/F32 | Raciocínio F32 → F16/F32 |
|---|---|---:|---:|
| C++17 / 773 / XHigh | Acerto | 299,0 → 226,6 s | 6.973 → 5.310 |
| C++17 / 1201 / XHigh | Falha de formato: cercas Markdown | 113,8 → 49,6 s | 2.605 → 1.092 |
| Causalidade / 171 / Medium | Acerto, cobertura completa | 128,1 → 198,5 s | 2.038 → 3.733 |
| Causalidade / 171 / XHigh | Acerto, cobertura completa | 155,1 → 317,6 s | 2.804 → 6.412 |

Os dois C++17 compilaram e passaram nos testes de execução; só o 1201 descumpriu a instrução de formato. Os dois casos causais acertaram a conclusão e completaram as verificações exigidas. Não houve falhas de lógica, compilação, execução ou truncamento.

**O ganho confirmado é de VRAM: 100 MiB na trajetória fixa e 110 MiB na avaliação com o servidor.** A qualidade do braço A foi preservada caso a caso. O desempenho fixo não melhorou, e as trajetórias cognitivas acumularam **14,8% mais raciocínio e 13,8% mais tempo por acerto operacional**. O caso causal XHigh foi o principal responsável pelo aumento. A etapa está encerrada com o braço A F32 como referência e a variante mista em laboratório, sem promoção.
