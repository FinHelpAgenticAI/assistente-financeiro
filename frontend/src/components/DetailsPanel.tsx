import type { ChatResponse } from "../api";

const GUARDRAIL: Record<string, string> = {
  in_scope: "dentro do escopo",
  blocked_sensitive: "bloqueado (dado sensível)",
  off_topic: "fora do escopo",
};

const INTENCAO: Record<string, string> = {
  plan_current_month: "planejamento financeiro",
  analyze_history: "histórico mensal",
  query_spending: "consulta de gastos",
  price_variation: "variação de preço",
};

export function DetailsPanel({ meta }: { meta: ChatResponse }) {
  const segundos = (meta.latencia_ms / 1000).toLocaleString("pt-BR", { maximumFractionDigits: 1 });
  return (
    <details className="details">
      <summary>
        {meta.arquitetura} · {segundos} s
      </summary>
      <dl>
        <dt>Arquitetura</dt>
        <dd>{meta.arquitetura}</dd>
        <dt>Guardrail</dt>
        <dd>{meta.guard_route ? GUARDRAIL[meta.guard_route] ?? meta.guard_route : "—"}</dd>
        <dt>Intenção</dt>
        <dd>{meta.intent ? INTENCAO[meta.intent] ?? meta.intent : "—"}</dd>
        {meta.arquitetura === "workflow" ? (
          <>
            <dt>Verificações</dt>
            <dd>{meta.verificacoes ?? "—"}</dd>
          </>
        ) : (
          <>
            <dt>Ferramentas</dt>
            <dd>{meta.ferramentas.length ? meta.ferramentas.join(", ") : "nenhuma"}</dd>
          </>
        )}
        <dt>Latência</dt>
        <dd>{meta.latencia_ms} ms</dd>
      </dl>
    </details>
  );
}
