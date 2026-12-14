export type Arquitetura = "workflow" | "agente" | "multiagente";

export interface ArquiteturaInfo {
  id: Arquitetura;
  nome: string;
}

export interface ArquiteturasResponse {
  disponiveis: ArquiteturaInfo[];
  padrao: Arquitetura;
}

export interface ChatResponse {
  resposta: string;
  arquitetura: Arquitetura;
  thread_id: string;
  guard_route: "in_scope" | "blocked_sensitive" | "off_topic" | null;
  // Cálculos feitos nesta pergunta, com o mesmo vocabulário nas três arquiteturas
  intencoes: string[];
  ferramentas: string[];
  verificacoes: number;
  latencia_ms: number;
}

export class ApiError extends Error {
  constructor(public status: number, message: string) {
    super(message);
  }
}

const MENSAGENS_DE_ERRO: Record<number, string> = {
  429: "Muitas perguntas em pouco tempo. Aguarde um instante e tente de novo.",
  502: "O assistente não conseguiu responder agora. Tente novamente.",
  503: "O assistente está indisponível no momento (configuração do modelo).",
};

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`/api${path}`, {
      ...init,
      headers: { "Content-Type": "application/json", ...init?.headers },
    });
  } catch {
    throw new ApiError(0, "Não foi possível conectar ao servidor.");
  }
  if (!response.ok) {
    let detail: unknown;
    try {
      detail = (await response.json()).detail;
    } catch {
      detail = undefined;
    }
    const fallback = MENSAGENS_DE_ERRO[response.status] ?? "Não foi possível enviar a pergunta.";
    const message =
      response.status === 503 && typeof detail === "string" ? detail : response.status === 422 ? "Pergunta inválida: use até 1000 caracteres." : fallback;
    throw new ApiError(response.status, message);
  }
  return response.json() as Promise<T>;
}

export function getArquiteturas(): Promise<ArquiteturasResponse> {
  return request<ArquiteturasResponse>("/arquiteturas");
}

// Sem arquitetura, o servidor usa a padrão (ARQUITETURA_PADRAO, a vencedora do benchmark)
export function sendMessage(mensagem: string, threadId: string, arquitetura?: Arquitetura): Promise<ChatResponse> {
  return request<ChatResponse>("/chat", {
    method: "POST",
    body: JSON.stringify({ mensagem, thread_id: threadId, ...(arquitetura ? { arquitetura } : {}) }),
  });
}
