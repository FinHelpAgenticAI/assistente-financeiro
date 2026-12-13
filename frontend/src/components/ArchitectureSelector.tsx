import type { Arquitetura, ArquiteturaInfo } from "../api";

export type Selecao = "padrao" | Arquitetura;

interface Props {
  arquiteturas: ArquiteturaInfo[];
  padrao: Arquitetura | null;
  value: Selecao;
  disabled: boolean;
  onChange: (value: Selecao) => void;
}

export function ArchitectureSelector({ arquiteturas, padrao, value, disabled, onChange }: Props) {
  const nomePadrao = arquiteturas.find((item) => item.id === padrao)?.nome ?? padrao ?? "…";
  return (
    <label className="selector">
      <span>Arquitetura</span>
      <select value={value} disabled={disabled} onChange={(event) => onChange(event.target.value as Selecao)}>
        <option value="padrao">Padrão ({nomePadrao})</option>
        {arquiteturas.map((item) => (
          <option key={item.id} value={item.id}>
            {item.nome}
            {item.memoria ? "" : " (sem memória)"}
          </option>
        ))}
      </select>
    </label>
  );
}
