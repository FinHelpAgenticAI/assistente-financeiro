Rascunho de justificativas:

- Escolhemos gerar dados de itens de notas fiscais de forma artificial, pois:
a) Embora existam datasets estruturados contendo essas informações, o consumo/uso de tais dados é pago (exemplo: https://data.centific.com/dataset/998101b0-2d53-4167-9f90-c8b7180966c2);
b) Em virtude da LGPD, datasets associados a esse tópico são mais difíceis de serem disponibilizados / encontrados de forma pública e gratuita, com direito a livre acesso, na internet;
c) É um ponto de partida para a ideia que estamos materializando

Para além disso, sabemos que nossos resultados, avaliações e análises estão associados aos dados que utilizamos como base. Imagens reais exigem OCR e, em alguns casos, tais imagens não são nítidas e não seguem uma estrutura bem definida.

- Escolhemos, no cenário de implementação do workflow, o encadeamento, roteamento e o ciclo com verificação. Por que não utilizamos as demais abordagens?

1. Por definição, a paralelização abrange "Vários nós ligados ao mesmo nó de origem [que] rodam em paralelo, e isso se chama distribuição e agregação. Cada ramo escreve em uma chave própria do estado, e um nó agregador junta os resultados depois que todos terminam." (https://github.com/silvaan/agentic-ai/blob/main/09%20-%20Workflows%20with%20LangGraph.ipynb).

O grupo entendeu que a paralelização não é necessária para o escopo do workflow, haja vista que nem todas os nós precisam ser executados, sobretudo de forma paralela, todas as vezes. Além disso, se esse cenário ocorresse, o usuário receberia uma enxurrada de informação e provavelmente não saberia absorvê-la / lidar com ela.

2. O subgrafo está associado à ideia de que "Um grafo compilado é um runnable, e por isso pode entrar como nó de outro grafo. As chaves em comum entre os dois estados são o que atravessa a fronteira, e as chaves que só existem no subgrafo ficam contidas nele." (https://github.com/silvaan/agentic-ai/blob/main/09%20-%20Workflows%20with%20LangGraph.ipynb).

Considerando que aprendemos na disciplina que devemos partir sempre do menor grau de complexidade, não observamos vantagens e nem necessidade, nesse escopo inicial, em compor subgrafos para compor um grafo geral. Em virtude disso, optamos por não escolhê-lo.

3. A arquitetura de orquestrador com trabalhadores está associada a ideia de um nó devolver "uma lista de Send, cada um com o nome do nó de destino e o estado daquele ramo." (https://github.com/silvaan/agentic-ai/blob/main/09%20-%20Workflows%20with%20LangGraph.ipynb)

Todavia, também compreendemos que essa abordagem, nesse primeiro momento, eleva o consumo de recursos (tokens, CPU) e não corresponde à demanda prevista. É uma possibilidade que pode ser adotada em um contexto em que um usuário efetue a inserção de um grande volume de dados que demandam análise; o que não é o caso, atualmente.

4. Em contrapartida, decidimos utilizar encadeamento, roteamento e ciclo com verificação, pois entendemos que os nós precisam ser devidamente encadeados, antecipados por um nó de classificação de intenção para averiguar o que o usuário de fato quer, entre as possibilidades, e para declinar intenções fora do contexto, bem como para maximizar as chances de satisfação do usuário por meio do redirecionamento para nós já executados por meio do ciclo de verificação.

- Sobre os guardrails:

1. Optamos por restringir tópicos alheios ao escopo do assistente por meio da consulta à palavras e expressões chaves que podem ser ajustadas conforme o uso. Em geral, queremos que o agente responda apenas ao escopo planejado e que ele não retorne dados sensíveis como CPF.

Para atingir esse objetivo, utilizamos a normalização dos textos e regex para identificação de padrões textuais.