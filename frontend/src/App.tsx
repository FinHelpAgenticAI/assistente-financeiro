import { useEffect, useRef, useState, type FormEvent } from "react";
import { ApiError, getArquiteturas, sendMessage, type Arquitetura, type ArquiteturaInfo } from "./api";
import { ArchitectureSelector, type Selecao } from "./components/ArchitectureSelector";
import { ChatMessage, type Mensagem } from "./components/ChatMessage";

interface Conversa {
  threadId: string;
  mensagens: Mensagem[];
}

const SUGESTOES = [
  "Como está meu planejamento financeiro?",
  "Qual foi o mês com maior gasto?",
  "Quanto gastei com alimentação?",
  "O arroz ficou mais caro?",
];

const SELECAO_KEY = "assistente:selecao";
const conversaKey = (selecao: Selecao) => `assistente:conversa:${selecao}`;

function novoId(): string {
  // randomUUID só existe em contexto seguro (https ou localhost)
  return crypto.randomUUID?.() ?? `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 12)}`;
}

function novaConversa(): Conversa {
  return { threadId: novoId(), mensagens: [] };
}

// Uma conversa por seleção: a memória do servidor fica presa à arquitetura em que a conversa começou
function carregarConversa(selecao: Selecao): Conversa {
  try {
    const salva = localStorage.getItem(conversaKey(selecao));
    if (salva) return JSON.parse(salva) as Conversa;
  } catch {
    // conteúdo inválido: começa do zero
  }
  return novaConversa();
}

function carregarSelecao(): Selecao {
  const salva = localStorage.getItem(SELECAO_KEY);
  return salva === "workflow" || salva === "agente" || salva === "multiagente" ? salva : "padrao";
}

export default function App() {
  const [arquiteturas, setArquiteturas] = useState<ArquiteturaInfo[]>([]);
  const [padrao, setPadrao] = useState<Arquitetura | null>(null);
  const [selecao, setSelecao] = useState<Selecao>(carregarSelecao);
  const [conversa, setConversa] = useState<Conversa>(() => carregarConversa(carregarSelecao()));
  const [texto, setTexto] = useState("");
  const [enviando, setEnviando] = useState(false);
  const fimRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    getArquiteturas()
      .then((info) => {
        setArquiteturas(info.disponiveis);
        setPadrao(info.padrao);
      })
      .catch(() => setArquiteturas([]));
  }, []);

  useEffect(() => {
    localStorage.setItem(conversaKey(selecao), JSON.stringify(conversa));
  }, [selecao, conversa]);

  useEffect(() => {
    fimRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [conversa.mensagens.length, enviando]);

  function trocarSelecao(nova: Selecao) {
    localStorage.setItem(SELECAO_KEY, nova);
    setSelecao(nova);
    setConversa(carregarConversa(nova));
  }

  function adicionar(mensagem: Mensagem) {
    setConversa((atual) => ({ ...atual, mensagens: [...atual.mensagens, mensagem] }));
  }

  async function enviar(pergunta: string) {
    const limpa = pergunta.trim();
    if (!limpa || enviando) return;
    setTexto("");
    adicionar({ id: novoId(), papel: "usuario", texto: limpa });
    setEnviando(true);
    try {
      const resposta = await sendMessage(limpa, conversa.threadId, selecao === "padrao" ? undefined : selecao);
      adicionar({ id: novoId(), papel: "assistente", texto: resposta.resposta, meta: resposta });
    } catch (error) {
      const texto = error instanceof ApiError ? error.message : "Erro inesperado ao enviar a pergunta.";
      adicionar({ id: novoId(), papel: "erro", texto });
    } finally {
      setEnviando(false);
    }
  }

  function onSubmit(event: FormEvent) {
    event.preventDefault();
    void enviar(texto);
  }

  return (
    <div className="app">
      <header className="header">
        <div>
          <h1>Assistente financeiro</h1>
          <p>Pergunte sobre as suas notas fiscais: gastos, saldo, histórico e preços.</p>
        </div>
        <div className="header__actions">
          <ArchitectureSelector
            arquiteturas={arquiteturas}
            padrao={padrao}
            value={selecao}
            disabled={enviando}
            onChange={trocarSelecao}
          />
          <button type="button" className="ghost" disabled={enviando} onClick={() => setConversa(novaConversa())}>
            Nova conversa
          </button>
        </div>
      </header>

      <main className="chat">
        {conversa.mensagens.length === 0 && (
          <div className="empty">
            <p>Comece com uma destas perguntas:</p>
            <div className="suggestions">
              {SUGESTOES.map((sugestao) => (
                <button key={sugestao} type="button" onClick={() => void enviar(sugestao)}>
                  {sugestao}
                </button>
              ))}
            </div>
          </div>
        )}
        {conversa.mensagens.map((mensagem) => (
          <ChatMessage key={mensagem.id} mensagem={mensagem} />
        ))}
        {enviando && (
          <div className="message message--assistente">
            <div className="bubble typing" aria-label="O assistente está respondendo">
              <span />
              <span />
              <span />
            </div>
          </div>
        )}
        <div ref={fimRef} />
      </main>

      <form className="composer" onSubmit={onSubmit}>
        <input
          value={texto}
          onChange={(event) => setTexto(event.target.value)}
          placeholder="Ex.: quanto gastei com delivery em outubro?"
          maxLength={1000}
          disabled={enviando}
          aria-label="Sua pergunta"
        />
        <button type="submit" disabled={enviando || !texto.trim()}>
          Enviar
        </button>
      </form>
    </div>
  );
}
