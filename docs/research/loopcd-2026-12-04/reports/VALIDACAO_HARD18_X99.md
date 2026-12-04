# Hard-18: validação independente de transferência para X99

## Pré-seleção, anterior a qualquer geração

A [grade publicada](https://github.com/jasontitus/loopedqwen/blob/0bc641cae9bd223590eb3ec5d27966f8da3613c0/scripts/eval_m2_depth_grid.py#L122-L158) identifica GPQA e AIME por índices nos arquivos locais `gpqa_diamond.jsonl` e `aime_2025.jsonl`. Esses arquivos não constam do histórico Git consultado nem da árvore pública atual. O GPQA canônico é distribuído como CSV com acesso condicionado e não confirma a ordem nem a permutação das alternativas do JSONL. As distribuições públicas de AIME 2025 têm os enunciados e gabaritos, mas não estabelecem a ordem ou a versão do arquivo usado pelo autor. Os arquivos de resultados de outras campanhas não contêm os enunciados e gabaritos correspondentes. Portanto, GPQA e AIME não entram nesta etapa.

Regra congelada: usar os dois primeiros índices publicados de cada domínio verificável; substituir GPQA pelo próximo LCB da lista publicada, e AIME pelo próximo HE+. A escolha usa apenas a ordem no script e a disponibilidade de fontes, sem consultar saídas dos braços. Todos os seis itens constam do Hard-18:

| Domínio | Índice (base zero) | Identidade | Teto original |
|---|---:|---|---:|
| LCB v6 | 23 | `abc390_c` — Paint to make a rectangle | 5.120 |
| LCB v6 | 25 | `abc391_f` — K | 5.120 |
| LCB v6 (substitui GPQA) | 33 | `abc392_d` — Doubles | 5.120 |
| HumanEval+ | 76 | `HumanEval/76` — `is_simple_power` | 4.096 |
| HumanEval+ | 95 | `HumanEval/95` — `check_dict_case` | 4.096 |
| HumanEval+ (substitui AIME) | 97 | `HumanEval/97` — `multiply` | 4.096 |

O `test6.jsonl` oficial contém 175 linhas e tem o mesmo SHA-256 na [revisão de publicação v6](https://huggingface.co/datasets/livecodebench/code_generation_lite/blob/819a13a5c0347c1bd2f5600a35bc9ac9695d461b/test6.jsonl) e na [revisão conferida](https://huggingface.co/datasets/livecodebench/code_generation_lite/blob/0fe84c3912ea0c4d4a78037083943e8f0c4dd505/test6.jsonl): `bb4c364f71921c4495a6ad15abe1a927350b720009f4933e2e71f8af0f6fd1f5`. O [Parquet HE+ indicado nominalmente pelo autor](https://huggingface.co/datasets/evalplus/humanevalplus/blob/d32357cf319e50e9c8d8dab5ea876c72b0fd321b/data/test-00000-of-00001-5973903632b82d40.parquet) tem SHA-256 `4436f5c03d77c17e0cbc57543b90665b5c1266f55a43992a5ed7922cd34a7558`. Os hashes do Hub concordam com os bytes locais. O autor não publicou hashes de sua cópia local; a identificação usa os nomes e índices que publicou, com as distribuições oficiais.

O manifesto fixa o enunciado, o prompt do avaliador, a resposta de referência (saídas dos testes LCB, implementação canônica HE+), os testes e o [verificador do autor](https://github.com/jasontitus/loopedqwen/blob/0bc641cae9bd223590eb3ec5d27966f8da3613c0/scripts/eval_public_coding.py). O programa usa as funções originais de prompt, extração e correção. O código gerado roda dentro de um sandbox Linux, sem rede e sem acesso aos arquivos do usuário; permanecem os limites do avaliador de 8 s (HE+) e 12 s (LCB). A extração original exige `</think>` e aceita a cerca Python pedida pelo prompt.

O LCB forneceu respectivamente 43, 43 e 42 pares entrada/saída, incluindo os testes privados da distribuição. Nos três itens HE+, a solução canônica passou no verificador do autor no sandbox. Uma saída sem resposta final foi rejeitada nos seis itens. Essas verificações ocorreram antes de qualquer inferência pontuada.

## Configuração

- A: GGUF original PTQ1_0, Prism X99/T1.
- B: mesmo Bonsai PTQ1_0, adaptador F32, T2 ω=.25, primeira passagem como referência, ε aprendido `1e-5`, RMS Match ativo, sem guarda e sem máscara. Reutiliza o runtime já homologado nessa configuração.
- Seis gerações por braço, sem repetições; temperatura zero e apenas o sampler de temperatura, template nativo com pensamento ativo e XHigh, a mesma entrada renderizada e tokenizada nos dois braços, mesmos limites e mesmo verificador. Contexto de 40.960 com offload integral.
- Esta é uma **transferência para GGML/CUDA**. O Hard-18 original usou MLX em Apple Silicon, outro template/tokenizer e configuração com MTP. O teste local não usa MTP nem DSpark.

## Resultado — 12 gerações concluídas

| Item | Resultado pelo verificador publicado | Raciocínio T1 / T2 (tokens) | Tempo T1 / T2 (s) |
|---|---|---:|---:|
| `abc390_c` — Paint to make a rectangle | Ambos acertaram | 1.941 / 2.133 | 51,6 / 79,3 |
| `abc391_f` — K | Ambos erraram: teto sem resposta final nos dois | 5.120 / 5.120 | 124,6 / 174,8 |
| `abc392_d` — Doubles | Ambos erraram: T1 atingiu o teto; o código de T2 falhou | 5.120 / 3.606 | 122,4 / 130,3 |
| `HumanEval/76` — `is_simple_power` | Ambos erraram: teto sem resposta final nos dois | 4.096 / 4.096 | 95,9 / 135,4 |
| `HumanEval/95` — `check_dict_case` | Ambos erraram: código T1 falhou em execução; T2 atingiu o teto | 1.008 / 4.096 | 29,2 / 135,7 |
| `HumanEval/97` — `multiply` | Ambos acertaram | 274 / 429 | 9,9 / 18,9 |

| Resumo | A — X99/T1 | B — T2 ω=.25 |
|---|---:|---:|
| Acertos | 2/6 | 2/6 |
| Tokens de raciocínio | 17.559 | 19.480 |
| Tempo total de inferência | 433,5 s | 674,3 s |
| Tempo por acerto | 216,8 s | 337,1 s |
| Pico de VRAM do PID | 7.526 MiB | 8.670 MiB |
| VRAM externa na mesma amostra | 864 MiB | 864 MiB |

Tempo total é a soma das latências das seis requisições, sem inicialização dos servidores nem correção. Tempo por acerto divide esse total pelos acertos. Os tokens foram contados pelos IDs gerados antes de `</think>`; cada braço teve três gerações que chegaram ao teto sem fechar o raciocínio.

Em `HumanEval/95`, T1 sombreou o tipo `dict` com o parâmetro de mesmo nome e usou esse parâmetro no segundo argumento de `isinstance`. Em `abc392_d`, o verificador do autor faz comparação textual onde o enunciado admite tolerância de `1e-8`. A primeira divergência textual de T2 é de cerca de `7,7e-14`. A inspeção da resposta também encontrou um erro de lógica independente: a troca de referências das distribuições dentro do laço altera o dado fixado para iterações seguintes. Reproduzir essa lógica nos insumos arquivados revelou diferenças acima da tolerância, por exemplo `0,000036247643903` em vez de `0,000058142915` no quarto teste. O critério e o escore publicados permaneceram intactos.

**Balanço pareado: 2 ambos acertaram, 4 ambos erraram, 0 somente T1, 0 somente T2.** T2 não resolveu nenhum problema que T1 não tenha resolvido neste subconjunto. Usou 10,9% mais tokens de raciocínio e levou 55,5% mais tempo por acerto, com 1.144 MiB a mais no pico do PID. Seis itens de programação não estabelecem equivalência geral; também não dão evidência de ganho cognitivo neste teste.

Conferidos os SHA-256 da pré-seleção, dos casos, do verificador, dos escores e dos dois GGUFs. As 12 requisições coincidiram bit a bit por item entre os braços, incluindo os IDs do prompt, o sampler e o teto. Os logs confirmaram janela de 40.960, offload de 65/65 camadas e adaptador F32 em B. Artefatos em `crono-matrix-product/.crono-runtime/experiments/caare-conventional-depth-20261203/hard18-transfer-v1/`. A etapa foi encerrada sem promoção nem nova bateria.
