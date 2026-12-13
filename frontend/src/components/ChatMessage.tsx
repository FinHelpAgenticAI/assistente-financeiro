import type { ChatResponse } from "../api";
import { DetailsPanel } from "./DetailsPanel";

export interface Mensagem {
  id: string;
  papel: "usuario" | "assistente" | "erro";
  texto: string;
  meta?: ChatResponse;
}

export function ChatMessage({ mensagem }: { mensagem: Mensagem }) {
  return (
    <div className={`message message--${mensagem.papel}`}>
      <div className="bubble">{mensagem.texto}</div>
      {mensagem.meta && <DetailsPanel meta={mensagem.meta} />}
    </div>
  );
}
