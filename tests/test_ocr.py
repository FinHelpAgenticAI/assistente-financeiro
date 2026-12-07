import unittest

from src.services.ocr import NotaExtraida, adicionar_nota, para_nfe, validar_nota


def nota(**mudancas) -> NotaExtraida:
    dados = {
        "texto_transcrito": "CUPOM - MERCADO - 12/11/2026 18:40 - ARROZ 2x 10,00 = 20,00 - DESCONTO 1,00 - TOTAL 19,00",
        "tipo_movimentacao": "saida",
        "estabelecimento": "Mercado",
        "data_emissao": "2026-11-12T18:40",
        "categoria_principal": "alimentacao",
        "itens": [{"descricao": "ARROZ", "quantidade": 2, "valor_unitario": 10.0, "valor_total": 20.0}],
        "valor_desconto": 1.0,
        "valor_total_nota": 19.0,
    }
    dados.update(mudancas)
    return NotaExtraida.model_validate(dados)


class ValidarNotaTests(unittest.TestCase):
    def test_nota_correta_nao_tem_problemas(self) -> None:
        self.assertEqual(validar_nota(nota()), [])

    def test_total_que_nao_fecha_e_apontado(self) -> None:
        problemas = validar_nota(nota(valor_total_nota=9999.0))
        self.assertTrue(any("total lido" in p for p in problemas))

    def test_item_com_conta_errada_e_apontado(self) -> None:
        itens = [{"descricao": "ARROZ", "quantidade": 2, "valor_unitario": 10.0, "valor_total": 25.0}]
        problemas = validar_nota(nota(itens=itens, valor_total_nota=24.0))
        self.assertTrue(any("ARROZ" in p for p in problemas))

    def test_data_ilegivel_e_futura_sao_apontadas(self) -> None:
        self.assertTrue(validar_nota(nota(data_emissao="12/11/2026")))
        self.assertTrue(validar_nota(nota(data_emissao="2099-01-01T00:00")))


class RegistrarNotaTests(unittest.TestCase):
    def test_conversao_para_o_formato_dos_dados(self) -> None:
        nfe = para_nfe(nota())
        self.assertTrue(nfe.nota_id.startswith("OCR-"))
        self.assertEqual(str(nfe.valor_total_nota), "19.00")
        self.assertEqual(nfe.itens[0].categoria_item, "alimentacao")

    def test_mesmo_cupom_nao_entra_duas_vezes(self) -> None:
        nfe = para_nfe(nota())
        dados = adicionar_nota([], nfe)
        with self.assertRaises(ValueError):
            adicionar_nota(dados, para_nfe(nota()))


if __name__ == "__main__":
    unittest.main()
