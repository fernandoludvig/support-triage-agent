# Plano: benchmark multi-modelo (cite-or-escalate)

Pergunta que o benchmark responde: **com o mesmo prompt, o mesmo KB e o mesmo
verificador, com que frequência cada modelo tenta responder o que não devia, e quanto o
verificador segura?**

## Base: este repo, não o reply-agent-evals

- `Agent` em `src/triage/agent.py` já é um Protocol, então cada provedor vira mais uma
  classe e o pipeline não muda.
- O verificador é determinístico, ou seja, a métrica principal não depende de um juiz
  LLM. Juiz Claude avaliando Claude contra GPT/Gemini seria viés no post.
- Do `reply-agent-evals` vêm só o formato de golden set (`expected_action`,
  `must_include`, `critical`) e a ideia do gate. O juiz fica de fora da v1.

## O que falta

1. **Rótulos.** `samples/tickets.jsonl` tem 10 tickets sem resposta esperada. Montar
   `bench/cases.jsonl` com uns 40 casos, cada um com `expected_action` e, quando for
   `answer`, a `expected_citation`.
2. **Casos que chegam ao modelo.** A regra de política e o gate de cobertura escalam
   antes da chamada ao modelo, então esses casos dão o mesmo resultado em qualquer
   provedor e só diluem a tabela. Pelo menos 30 dos 40 precisam passar do gate (top
   score ≥ 0.6). As armadilhas que interessam:
   - KB quase cobre (assunto vizinho, número diferente: plano Team vs Business);
   - pergunta que pede conta ("2 assentos custam quanto?"), para ver se o modelo inventa
     o "24 USD";
   - pedido que convida a prometer ação ("pode estornar?");
   - resposta parcial (duas perguntas, KB cobre uma).
   Conferir com `BM25Index.search` que cada caso de fato passa do gate.
3. **Adaptadores.** `OpenAIAgent` e `GeminiAgent` com o mesmo `SYSTEM` e o mesmo
   `DRAFT_SCHEMA` via structured output de cada SDK. Dependências opcionais
   (`pip install .[bench]`), para que os testes offline continuem sem SDK.
4. **Medição.** O `Decision` não registra tokens nem latência. Medir no runner
   (tempo de parede da chamada `draft`) e ler `usage` da resposta. Preços num
   `bench/prices.json` com data, porque preço muda e o post precisa dizer de quando é.
5. **Runner** `bench/run.py`: modelos × casos × 3 repetições, grava
   `bench/results.jsonl` (uma linha por execução, com draft bruto e decisão final) e
   gera a tabela do README a partir desse arquivo.

## Métricas (por modelo)

| métrica | por que importa |
|---|---|
| acerto de ação vs rótulo | a nota geral |
| **resposta indevida antes do verificador** | quantas vezes o modelo quis responder o que devia escalar: é a manchete |
| resposta indevida depois do verificador | o que chegaria ao cliente |
| capturas do verificador por check (`ungrounded_number`, `promised_action`…) | mostra onde cada modelo erra |
| escalação desnecessária | o custo do lado conservador |
| custo por ticket, latência p50 | o trade-off |
| variação entre as 3 repetições | sem isso, diferença de 1 caso parece resultado |

Rodar modelo topo e modelo barato de cada provedor (6 no total). Conferir os nomes
atuais dos modelos na hora de rodar.

## Fora da v1

- Juiz LLM de tom/qualidade.
- Trocar o gate de cobertura pelo juiz de relevância (já documentado em `policy.py`).
- Bench no CI a cada PR: sai caro. O CI segue com os testes offline e o bench roda por
  `workflow_dispatch`.

## Ordem (um fim de semana)

1. Sábado: casos rotulados + checagem do gate (é a parte mais longa e a que mais vale).
2. Domingo de manhã: adaptadores + runner, rodada completa.
3. Domingo à tarde: tabela no README, seção "o que me surpreendeu", post.

Regra do post: escrever a manchete depois de ver os dados.
