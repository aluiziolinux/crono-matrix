# LoopCD publicado no Bonsai: auditoria das fontes e teste no X99

## O que foi publicado

O [placar do desenvolvedor](https://github.com/jasontitus/loopedqwen/blob/3a33fb49e9c5d08047de74299d9c49439a1d7e27/README.md#complete-18-cell-depth--loopcd-scoreboard-identical-m2-max-hard-18-think-set) e o [cartão do adaptador](https://huggingface.co/sliderforthewin/Looped-Qwen3.8-27B/blob/689aa0f7a9ed2e07dae9e56843da45991111a3fa/README.md) descrevem Bonsai MLX Had.1024, 1,76 bit, em um M2 Max, com plugin `mlx-serve` v0.3.5. Os scripts e operadores relevantes da cópia local (`3a33fb4`) conferiram byte a byte com as fontes recuperadas do GitHub (`0bc641c`).

| Bonsai no Hard-18 | Acertos | LCB / HE+ / GPQA / AIME | Tokens médios | Tempo estimado por questão, 1 fluxo |
|---|---:|---:|---:|---:|
| T1 convencional | 8/18 | 2/6 · 4/6 · 0/4 · 2/2 | 3.716 | 182,5 s |
| T2 sem LoopCD | 8/18 | 3/6 · 3/6 · 0/4 · 2/2 | 3.261 | 275,9 s |
| T2, ω=.25, `first` | **9/18** | 3/6 · 3/6 · 1/4 · 2/2 | 3.356 | 322,1 s |
| T3, ω=.15, `prev` | 8/18 | 3/6 · 2/6 · 1/4 · 2/2 | 2.974 | 265,3 s |

O ganho líquido publicado no Bonsai foi **um item**, com ganhos agregados em LCB e GPQA e perda em HE+ para T2 versus T1. T3 reduziu tokens e empatou no escore total, com outra distribuição de acertos. As razões médias `tokens/tok/s` e o tempo de parede com três workers são métricas diferentes. O ganho de +3,2 p.p. em 314 itens citado no cartão refere-se a outra avaliação do v3.1, sem equivalência demonstrada com o Hard-18 ternário.

### Configuração e diferenças

- O [roteiro da grade T2+.25](https://github.com/jasontitus/loopedqwen/blob/0bc641cae9bd223590eb3ec5d27966f8da3613c0/scripts/eval_m2_depth_grid.py) usa `ckpt_200`, T2 com `first`; o [roteiro T3](https://github.com/jasontitus/loopedqwen/blob/0bc641cae9bd223590eb3ec5d27966f8da3613c0/scripts/eval_lowbit_loop_post.py) usa ω=.15, `prev`. Ambos pedem geração greedy (`temperature=0`, sem seed, top-k ou top-p explícitos na requisição), `enable_thinking=True`, `reasoning_effort=xhigh` e enviam o prompt renderizado pelo tokenizer Qwen3.8 8-bit a `/v1/completions`. Tetos por item: 5.120 LCB e GPQA, 4.096 HE+, 6.144 AIME.
- A grade passa `--mtp` ao exportador. Os acertos T1/T3 vêm dos braços com MTP no roteiro de coleta; as medidas sem MTP aparecem separadamente na tabela de memória/velocidade. Não há comprovação de um placar Hard-18 ternário equivalente sem MTP. A rodada X99 desabilita MTP e DSpark e mantém os samplers históricos dos seis casos (temperatura 1, top-k 20, top-p .95, min-p 0, seed e esforço por caso).
- No [plugin MLX](https://github.com/jasontitus/loopedqwen/blob/0bc641cae9bd223590eb3ec5d27966f8da3613c0/plugins/looped_qwen38/plugin.zig), a extrapolação é `h_final + ω(h_final − h_ref)`, seguida de RMS Match, após o núcleo e antes da coda. WorkspaceEntry e CrossPassMixer usam ε aprendido `1e-5`; WorkspaceEntry e LoopCD fazem RMS Match com `1e-6`. A implementação publicada do forward MLX não aplica guarda de outliers nem exige máscara por posição para aplicar LoopCD. `first` e `prev` selecionam a mesma primeira passagem em T2; em T3, `prev` seleciona a segunda.
- No [porte vLLM](https://github.com/jasontitus/loopedqwen/blob/3a33fb49e9c5d08047de74299d9c49439a1d7e27/vllm_looped_qwen38/vllm_looped_qwen38/modeling_looped_qwen3_5.py), o default é T3, ω=.15, `prev`, RMS Match ativo, opção de máscara de pensamento ativa e limiar de outliers **0**. O limiar **8** é o default da [função de guarda](https://github.com/jasontitus/loopedqwen/blob/0bc641cae9bd223590eb3ec5d27966f8da3613c0/vllm_looped_qwen38/vllm_looped_qwen38/loop_guards.py), ativado nos dois braços solicitados. Ela preserva os canais acima de `8 × RMS(h_final)` e os exclui do reescalonamento. Os braços X99 não aplicam máscara de pensamento.

## Teste local

Mesmo GGUF convencional empacotado, 851 tensores Bonsai intactos, 682 tensores de adaptador F32, runtime X99 do braço A com ε corrigido, janela 40.960, teto 32.768. Nenhum rebuild de CUDA. Os três perfis variam apenas profundidade, ω e guarda. Todos usam os seis casos congelados: C99/773 Medium, C99/1201 XHigh, C++17/773 XHigh, C++17/1201 XHigh, causalidade/171 Medium e XHigh. Os controles foram verificados e reutilizados. A composição A anterior e outras ablações de quatro casos permanecem com denominador quatro.

As três configurações passaram no forward integral contra F64. Erro L2 relativo da orientação: `3,66e-8` (T2 sem guarda), `3,27e-8` (T2 com guarda), `3,04e-8` (T3 com guarda). Nas duas sondas com guarda, o canal protegido foi preservado bit a bit. Os logits e os estados de checkpoint foram restaurados exatamente após um ramo alternativo em todos os perfis. As evidências ficam em `crono-matrix-product/.crono-runtime/experiments/caare-conventional-depth-20261203/published-loopcd-v1/`.

Os seis casos foram escolhidos por regressão anterior. X99/T1 já tem **6/6 semânticos e 5/6 operacionais** nesse recorte. A única oportunidade de ganho operacional líquido sobre T1, sem sacrificar outro acerto, é completar a investigação causal Medium. Ganhos frente ao T3 antigo ou recuperação de casos de C/C++ não demonstram superioridade sobre o original.

## Viabilidade de um subconjunto Hard-18

Os dois roteiros de grade fixam as posições originais: LCB `23/25/33/35/38/39`, HE+ `76/95/97/101/113/132`, GPQA `1/31/64/119`, AIME `15/20`, índices a partir de zero nos arquivos locais do autor. A extração de código aceita bloco Markdown e aplica os testes publicados; GPQA e AIME usam verificadores de resposta. Esses oráculos não correspondem à instrução de fonte sem cercas nem à rubrica investigativa do CAARE. Não foram encontrados no Git os JSONLs por item do placar Bonsai Hard-18 nem os quatro arquivos de dados da árvore local do autor.

O subconjunto mais fácil de fixar começa por **HumanEval/76 e HumanEval/101**: o [Parquet exato indicado pelo script](https://huggingface.co/datasets/evalplus/humanevalplus/blob/d32357cf319e50e9c8d8dab5ea876c72b0fd321b/data/test-00000-of-00001-5973903632b82d40.parquet) continua disponível. Na API de linhas do dataset, os seis índices esperados retornaram os IDs correspondentes e o campo de testes. O [`test6.jsonl` do LiveCodeBench](https://huggingface.co/datasets/livecodebench/code_generation_lite/blob/main/test6.jsonl) também está disponível; os arquivos locais de GPQA/AIME precisam ter ordem, texto e respostas conferidos antes de selecionar por índice. Uma comparação futura pode acrescentar um item por domínio após essa verificação, selecionar os itens antes de ver saídas e medir o par T1/T2+.25 com a mesma geração greedy, mesmos tetos e mesmos critérios. No X99 convencional isso seria uma tentativa de transferência, dadas as diferenças de motor, tokenizer e MTP. Nenhum item Hard-18 foi executado.

## Resultado local — 4 de dezembro de 2026

**18 execuções novas concluídas**, seis por braço, sem repetir controles. Os SHA-256 dos manifestos, evidências e referências conferiram. Confirmadas as mesmas requisições iniciais do X99 em cada cenário, carregamento das bibliotecas X99 seladas, offload integral e GGUF empacotado SHA-256 `fb725d1cad1a795944edf4237ba3cf48345220c74b006d09ac3793f85d78e566`.

| Configuração | Semântica | Operação | Cobertura causal | Tokens de raciocínio | s/acerto operacional |
|---|---:|---:|---:|---:|---:|
| X99/T1 original | **6/6** | **5/6** | 1/2 | 25.402 | **131,5** |
| T2 ω=.15, ε antigo (controle) | 3/6 | 2/6 | 1/2 | 19.195 | 358,2 |
| T3 ω=.10, ε antigo (controle) | 5/6 | 4/6 | 2/2 | 18.518 | 216,7 |
| T3 ω=.15, ε antigo, sem guarda (controle) | 5/6 | 3/6 | 2/2 | 19.633 | 307,5 |
| T3 ω=.10, só ε corrigido (controle) | 6/6 | 4/6 | 2/2 | 21.461 | 249,4 |
| **T2 ω=.25, ε corrigido, sem guarda** | **5/6** | **4/6** | **2/2** | **13.220** | **131,6** |
| T2 ω=.25, ε corrigido, guarda 8 | 4/6 | 3/6 | 2/2 | 51.352 | 669,3 |
| T3 ω=.15, ε corrigido, guarda 8 | 4/6 | 3/6 | 2/2 | 19.977 | 317,3 |

Tempo por acerto inclui todas as tentativas, inclusive falhas. Prefill/decode em tok/s: X99 **431,4/43,0**; novos braços, na ordem da tabela: **377,2/31,1**, **346,1/27,2**, **317,4/24,4**. VRAM do PID/externa na mesma amostra de pico: X99 **7.526/899 MiB**; novos braços: **8.858/865**, **8.862/865** e **9.212/866 MiB**.

| Cenário | X99/T1 | T2 .25 sem guarda | T2 .25 com guarda | T3 .15 com guarda |
|---|---|---|---|---|
| C99 / 773 / Medium | Acerto | Compilação: `NULL` sem `<stddef.h>` | Acerto | Acerto |
| C99 / 1201 / XHigh | Acerto | Acerto | Lógica: overflow com sinal detectado em execução | Compilação: `NULL` sem `<stddef.h>` |
| C++17 / 773 / XHigh | Acerto | Acerto | Teto de 32.768 sem resposta final; compilação não avaliada | Acerto |
| C++17 / 1201 / XHigh | Acerto | Formato: cercas Markdown | Formato: cercas Markdown | Formato: cercas Markdown |
| Causal / 171 / Medium | Cobertura incompleta; conclusão correta | Acerto | Acerto | Acerto |
| Causal / 171 / XHigh | Acerto | Acerto | Acerto | Cobertura completa; `cause` trouxe valores no lugar dos nomes dos fatores |

**Nenhum braço superou o X99 no conjunto.** Os três completaram a investigação causal Medium que o original deixou incompleta: um ganho operacional real nesse cenário. O melhor perfil novo, T2 ω=.25 sem guarda, cedeu dois acertos operacionais do original (saldo **+1/−2**), com 48,0% menos tokens de raciocínio e tempo por acerto praticamente igual. Adicionar a guarda ao mesmo T2 manteve os dois causais, mas mudou quais casos C99 passaram e levou a um truncamento no C++17/773. Esse único caso consumiu 1.292,7 s e explica a maior parte do custo adicional. O contraste T3-.15 novo versus T3-.15 histórico muda ε e guarda juntos; a diferença observada não isola o efeito da guarda. Os resultados são de um recorte de regressões, sem inferência de superioridade global.

A etapa terminou sem promoção, sem nova rodada Hard-18 e sem alteração da produção ou dos pesos.
