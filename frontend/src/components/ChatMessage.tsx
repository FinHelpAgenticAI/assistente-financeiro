import ReactMarkdown, { type Components } from "react-markdown";
import remarkGfm from "remark-gfm";
import type { ChatResponse } from "../api";
import { DetailsPanel } from "./DetailsPanel";

export interface Mensagem {
  id: string;
  papel: "usuario" | "assistente" | "erro";
  texto: string;
  meta?: ChatResponse;
}

// Links da resposta abrem em outra aba, sem dar à página aberta acesso a esta
const MARKDOWN_COMPONENTS: Components = {
  a: ({ node: _node, ...props }) => <a {...props} target="_blank" rel="noopener noreferrer" />,
};

export function ChatMessage({ mensagem }: { mensagem: Mensagem }) {
  return (
    <div className={`message message--${mensagem.papel}`}>
      {mensagem.papel === "assistente" ? (
        // react-markdown não interpreta HTML cru e neutraliza URLs perigosas (ex.: javascript:)
        <div className="bubble bubble--markdown">
          <ReactMarkdown remarkPlugins={[remarkGfm]} components={MARKDOWN_COMPONENTS}>
            {mensagem.texto}
          </ReactMarkdown>
        </div>
      ) : (
        <div className="bubble">{mensagem.texto}</div>
      )}
      {mensagem.meta && <DetailsPanel meta={mensagem.meta} />}
    </div>
  );
}
