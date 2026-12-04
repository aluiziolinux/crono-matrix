# LoopCD no Bonsai 2.5 27B PTQ1_0: resultado negativo de transferência

Pesquisa Chrono Matrix, 3–4 de dezembro de 2026. Experimentos locais de Aluizio Linux ([@aluiziolinux](https://github.com/aluiziolinux)). [English technical summary](README.md) · [Relatórios](reports/) · [Dados resumidos em CSV](results.csv).

## Conclusão

A implementação recorrente v3.1 com LoopCD-Hidden no motor GGML/CUDA Prism X99 foi validada tecnicamente, mas não demonstrou superioridade cognitiva ou operacional consistente sobre o Bonsai ternário convencional. O aumento da cobertura investigativa causal em alguns cenários foi real; não compensou as regressões observadas em outras tarefas e o custo computacional.

| Avaliação | Original | Recorrente |
|---|---:|---:|
| Piloto CAARE: semântica | 42/48 | 36/48 |
| Piloto CAARE: operação | 36/48 | 28/48 |
| Piloto CAARE: evidência causal | 8/12 | 12/12 |
| Piloto: tempo por acerto operacional | 116,3 s | 180,1 s |
| Hard-18: subconjunto independente | 2/6 | 2/6 |
| Hard-18: tempo total | 433,5 s | 674,3 s |
| Hard-18: pico VRAM do processo | 7.526 MiB | 8.670 MiB |

O piloto corresponde a 96 gerações e 48 pares de execução, mas somente 24 cenários distintos. O subconjunto independente de seis itens de programação teve dois acertos comuns e quatro erros comuns: nenhum acerto exclusivo de qualquer braço. Três gerações por braço atingiram o teto sem finalizar o pensamento. GPQA e AIME não puderam ser identificados com a precisão exigida. O teste não reproduz integralmente o ambiente MLX/MTP da publicação original.

## Metodologia e evidências

Os pesos do Bonsai foram preservados. A pesquisa usou RTX 3060 12 GB, Xeon E5-2682 v4, 32 GB ECC, PCIe 3.0 e CachyOS. O motor convencional sem especulação foi o controle, não o Qwen BF16. A janela foi 40.960 tokens; os samplers, prompts, seeds e oráculos foram controlados por campanha.

Os relatórios documentam a calibração de T2/T3, epsilon, guarda de outliers, máscara de pensamento, composição das correções, precisão mista, auditorias de estado, checkpoints e tentativa de transferência do perfil publicado. A precisão mista economizou 100–110 MiB sem ganho de velocidade. O melhor T3 empatou operacionalmente num recorte selecionado, em casos diferentes, mas foi mais lento. T2 omega 0,25 sem guarda reduziu tokens nos seis casos de regressão, mas perdeu dois acertos e ganhou apenas um.

Consulte o [índice técnico em inglês](README.md#evidence-and-reproducibility-status) para todos os relatórios finais e versões intermediárias. Os documentos de origem foram exportados como texto, preservando os caminhos e referências do laboratório. Alguns links locais não funcionam neste repositório. O CSV reúne métricas selecionadas, não dados brutos nem uma nova avaliação.

## Encerramento

Segundo o registro do pesquisador, o laboratório foi limpo, recuperando 12,129 GiB; 507 caminhos protegidos mantiveram identidade e os testes curtos dos motores X99 e MTP Build B passaram. O arquivo Zstandard local retém o checkpoint v3.1, patches e evidências. Esses artefatos de encerramento, logs brutos e patches não foram fornecidos integralmente para esta publicação; a reprodução independente completa ainda depende deles.

Não houve promoção do LoopCD. A próxima linha de pesquisa é acelerar prefill e decode preservando a qualidade original, estudar a compatibilidade DSpark com o Bonsai 2.5 e avaliar o NVDRIVER isoladamente. Nenhum resultado de desempenho é antecipado para essas novas fases.

O resultado negativo é circunscrito ao hardware, modelo, porte e protocolos avaliados. Não constitui uma afirmação universal sobre recorrência neural ou LoopCD, nem contradiz por si só os resultados de terceiros.
