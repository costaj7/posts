# -*- coding: utf-8 -*-
"""
Gera o relatório PDF a partir de DOCUMENTACAO.md.

O objetivo é ter uma versão executiva imprimível do mesmo conteúdo que está
versionado em Markdown — sem duplicar texto à mão. O script interpreta um
subconjunto controlado de Markdown (títulos, tabelas, listas, blocos de código,
imagens, citações e regras horizontais) e monta o PDF com capa, sumário,
cabeçalho, rodapé e numeração de páginas.

Uso:
    python scripts/gerar_relatorio_pdf.py
"""

from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path

from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    HRFlowable,
    Image,
    KeepTogether,
    NextPageTemplate,
    PageBreak,
    PageTemplate,
    Paragraph,
    Preformatted,
    Spacer,
    Table,
    TableStyle,
)
from reportlab.platypus.tableofcontents import TableOfContents

RAIZ = Path(__file__).resolve().parents[1]
FONTE_MD = RAIZ / "DOCUMENTACAO.md"
SAIDA = RAIZ / "Relatorio_MLOps_Model_Identity.pdf"

# Figuras de arquitetura ganham página inteira em paisagem para permanecerem
# legíveis na impressão; os gráficos seguem no fluxo normal em retrato.
DIAGRAMAS_PAISAGEM = {"arquitetura_macro.png", "segregacao_ops.png"}

PAISAGEM = landscape(A4)
MARGEM = 2.0 * cm

# ---------------------------------------------------------------------------
# Paleta e fontes
# ---------------------------------------------------------------------------
AZUL_ESCURO = colors.HexColor("#0B2545")
AZUL_MEDIO = colors.HexColor("#13315C")
TEAL = colors.HexColor("#138A8A")
LARANJA = colors.HexColor("#F2A541")
CINZA_TEXTO = colors.HexColor("#33414D")
CINZA_CLARO = colors.HexColor("#EEF4F8")
CINZA_LINHA = colors.HexColor("#D5DEE5")
BRANCO = colors.white

LARGURA_UTIL = A4[0] - 4.0 * cm

# Caracteres fora do WinAnsiEncoding são substituídos por equivalentes ASCII.
SUBSTITUICOES = {
    "\u2265": ">=",
    "\u2264": "<=",
    "\u2192": "->",
    "\u2190": "<-",
    "\u00d7": "x",
    "\u2212": "-",
    "\u2011": "-",
    "\u2013": "-",
    "\u2014": "-",
    "\u201c": '"',
    "\u201d": '"',
    "\u2018": "'",
    "\u2019": "'",
    "\u2026": "...",
    "\u2022": "-",
    "\u00a0": " ",
    "\u200b": "",
    # Caracteres de desenho de caixa (árvore de diretórios): o Courier padrão
    # não os possui no WinAnsi, então viram equivalentes ASCII legíveis.
    "\u251c": "|",
    "\u2514": "`",
    "\u2502": "|",
    "\u2500": "-",
    "\u2510": "+",
    "\u250c": "+",
    "\u2518": "+",
    "\u252c": "+",
    "\u2534": "+",
    "\u253c": "+",
}


def limpar(texto: str) -> str:
    """Troca caracteres não suportados pelas fontes padrão do ReportLab."""
    for origem, destino in SUBSTITUICOES.items():
        texto = texto.replace(origem, destino)
    return texto


def escapar(texto: str) -> str:
    """Escapa o mínimo para o parser de parágrafo do ReportLab."""
    return texto.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


# ---------------------------------------------------------------------------
# Markdown inline -> markup do ReportLab
# ---------------------------------------------------------------------------
RE_CODIGO = re.compile(r"`([^`]+)`")
RE_NEGRITO = re.compile(r"\*\*(.+?)\*\*")
RE_ITALICO = re.compile(r"(?<!\*)\*([^*\n]+?)\*(?!\*)")
RE_LINK = re.compile(r"\[([^\]]+)\]\(([^)]+)\)")


def inline(texto: str) -> str:
    """Converte **negrito**, *itálico*, `código` e [links] em markup."""
    texto = limpar(texto)
    texto = escapar(texto)

    # Protege trechos de código para não sofrerem negrito/itálico.
    guardados: list[str] = []

    def guardar(match: re.Match) -> str:
        guardados.append(match.group(1))
        return f"\x00{len(guardados) - 1}\x00"

    texto = RE_CODIGO.sub(guardar, texto)
    texto = RE_LINK.sub(lambda m: f"{m.group(1)} ({m.group(2)})", texto)
    texto = RE_NEGRITO.sub(r"<b>\1</b>", texto)
    texto = RE_ITALICO.sub(r"<i>\1</i>", texto)

    def restaurar(match: re.Match) -> str:
        bruto = guardados[int(match.group(1))]  # já escapado acima (evita escape duplo: &gt;)
        return (
            f'<font face="Courier" size="8.4" color="#7B241C">{bruto}</font>'
        )

    return re.sub("\x00(\\d+)\x00", restaurar, texto)


# ---------------------------------------------------------------------------
# Estilos
# ---------------------------------------------------------------------------
BASE = getSampleStyleSheet()

ESTILO_CORPO = ParagraphStyle(
    "Corpo",
    parent=BASE["BodyText"],
    fontName="Helvetica",
    fontSize=9.6,
    leading=14.2,
    alignment=TA_JUSTIFY,
    textColor=CINZA_TEXTO,
    spaceAfter=7,
)

ESTILO_H1 = ParagraphStyle(
    "H1",
    parent=BASE["Heading1"],
    fontName="Helvetica-Bold",
    fontSize=17,
    leading=21,
    textColor=AZUL_ESCURO,
    spaceBefore=16,
    spaceAfter=9,
    keepWithNext=1,
)

ESTILO_H2 = ParagraphStyle(
    "H2",
    parent=BASE["Heading2"],
    fontName="Helvetica-Bold",
    fontSize=12.4,
    leading=16,
    textColor=AZUL_MEDIO,
    spaceBefore=13,
    spaceAfter=6,
    keepWithNext=1,
)

ESTILO_H3 = ParagraphStyle(
    "H3",
    parent=BASE["Heading3"],
    fontName="Helvetica-Bold",
    fontSize=10.4,
    leading=14,
    textColor=TEAL,
    spaceBefore=10,
    spaceAfter=4,
    keepWithNext=1,
)

# Rótulo de seção que abre uma página paisagem. Fica menor que o H2 normal
# porque o próprio diagrama já traz um título grande; aqui ele funciona como
# marcador de seção e evita uma página quase em branco antes do diagrama.
ESTILO_H2_PAISAGEM = ParagraphStyle(
    "H2Paisagem",
    parent=ESTILO_H2,
    fontSize=11,
    leading=14,
    spaceBefore=0,
    spaceAfter=8,
    keepWithNext=0,
)

# Subtítulo do documento: primeiro ## logo após o H1. Tem nome de estilo
# próprio para não ser capturado pelo sumário automático (que só escuta H1/H2).
ESTILO_SUBTITULO_DOC = ParagraphStyle(
    "SubtituloDoc",
    parent=ESTILO_H2,
    fontName="Helvetica-Oblique",
    fontSize=12,
    leading=16,
    textColor=colors.HexColor("#4A5D6E"),
    spaceBefore=2,
    spaceAfter=10,
)

# Título da página de sumário. O nome difere de "H1" de propósito: assim o
# próprio título não vira uma entrada do sumário.
ESTILO_TITULO_SUMARIO = ParagraphStyle(
    "TituloSumario",
    parent=ESTILO_H1,
    spaceBefore=0,
)

ESTILO_TITULO_CAPA = ParagraphStyle(
    "TituloCapa",
    parent=BASE["Title"],
    fontName="Helvetica-Bold",
    fontSize=28,
    leading=34,
    textColor=BRANCO,
    alignment=TA_LEFT,
    spaceAfter=6,
)

ESTILO_SUBTITULO_CAPA = ParagraphStyle(
    "SubtituloCapa",
    parent=BASE["Normal"],
    fontName="Helvetica",
    fontSize=13,
    leading=19,
    textColor=colors.HexColor("#C9DCE8"),
    alignment=TA_LEFT,
)

ESTILO_CELULA = ParagraphStyle(
    "Celula",
    parent=BASE["Normal"],
    fontName="Helvetica",
    fontSize=8.2,
    leading=11,
    textColor=CINZA_TEXTO,
)

ESTILO_CELULA_CAB = ParagraphStyle(
    "CelulaCabecalho",
    parent=ESTILO_CELULA,
    fontName="Helvetica-Bold",
    fontSize=8.2,
    leading=11,
    textColor=BRANCO,
)

ESTILO_CODIGO = ParagraphStyle(
    "Codigo",
    parent=BASE["Code"],
    fontName="Courier",
    fontSize=7.4,
    leading=9.4,
    textColor=colors.HexColor("#22303C"),
    backColor=colors.HexColor("#F4F7F9"),
    borderColor=CINZA_LINHA,
    borderWidth=0.5,
    borderPadding=6,
    leftIndent=0,
    spaceBefore=3,
    spaceAfter=9,
)

ESTILO_LEGENDA = ParagraphStyle(
    "Legenda",
    parent=BASE["Normal"],
    fontName="Helvetica-Oblique",
    fontSize=7.8,
    leading=10,
    textColor=colors.HexColor("#5A6B7B"),
    alignment=TA_CENTER,
    spaceBefore=3,
    spaceAfter=11,
)

ESTILO_CITACAO = ParagraphStyle(
    "Citacao",
    parent=ESTILO_CORPO,
    fontName="Helvetica-Oblique",
    textColor=colors.HexColor("#40515F"),
    leftIndent=12,
    borderPadding=(0, 0, 0, 10),
    spaceBefore=2,
    spaceAfter=9,
)

ESTILO_BULLET = ParagraphStyle(
    "Bullet",
    parent=ESTILO_CORPO,
    leftIndent=14,
    bulletIndent=4,
    spaceAfter=3.5,
)


# ---------------------------------------------------------------------------
# Construção das tabelas
# ---------------------------------------------------------------------------
def montar_tabela(linhas: list[list[str]]) -> Table | None:
    """Monta uma Table com cabeçalho, quebra de texto e largura proporcional."""
    if not linhas:
        return None
    cabecalho = linhas[0]
    corpo = linhas[1:]
    n_colunas = max(len(cabecalho), max((len(l) for l in corpo), default=0))
    if n_colunas == 0:
        return None

    def normalizar(linha: list[str]) -> list[str]:
        return (linha + [""] * n_colunas)[:n_colunas]

    cabecalho = normalizar(cabecalho)
    corpo = [normalizar(l) for l in corpo]

    # Largura proporcional ao conteúdo, com piso e teto.
    pesos = []
    for i in range(n_colunas):
        tamanho = max(len(cabecalho[i]), *(len(l[i]) for l in corpo)) if corpo else len(cabecalho[i])
        pesos.append(max(tamanho, 6) ** 0.85)
    soma = sum(pesos)
    larguras = [LARGURA_UTIL * (p / soma) for p in pesos]

    # Evita colunas esmagadas.
    minimo = 2.1 * cm
    larguras = [max(w, minimo) for w in larguras]
    fator = LARGURA_UTIL / sum(larguras)
    larguras = [w * fator for w in larguras]

    dados = [[Paragraph(inline(c), ESTILO_CELULA_CAB) for c in cabecalho]]
    for linha in corpo:
        dados.append([Paragraph(inline(c), ESTILO_CELULA) for c in linha])

    tabela = Table(dados, colWidths=larguras, repeatRows=1, hAlign="LEFT")
    comandos = [
        ("BACKGROUND", (0, 0), (-1, 0), AZUL_ESCURO),
        ("TEXTCOLOR", (0, 0), (-1, 0), BRANCO),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("GRID", (0, 0), (-1, -1), 0.4, CINZA_LINHA),
        ("LINEBELOW", (0, 0), (-1, 0), 0.8, AZUL_ESCURO),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
    ]
    for indice in range(1, len(dados)):
        if indice % 2 == 0:
            comandos.append(("BACKGROUND", (0, indice), (-1, indice), CINZA_CLARO))
    tabela.setStyle(TableStyle(comandos))
    return tabela


def montar_imagem(
    caminho: Path,
    legenda: str,
    agrupar: bool = True,
    titulo=None,
) -> list:
    """Carrega a imagem, ajusta ao quadro e devolve imagem + legenda.

    Os dois diagramas de arquitetura ganham uma página inteira em paisagem,
    pois em retrato os rótulos ficariam pequenos demais para impressão. As
    demais figuras seguem no fluxo normal, em retrato.

    ``agrupar=False`` devolve imagem e legenda soltas, para que o chamador
    possa agrupá-las com o título da seção em um único KeepTogether.

    ``titulo`` é um flowable opcional colocado no topo da página paisagem,
    logo antes do diagrama (marcador de seção vindo do parser).
    """
    if not caminho.exists():
        return [
            Paragraph(
                inline(f"[imagem ausente: {caminho.name}]"),
                ESTILO_LEGENDA,
            )
        ]

    with PILImage.open(caminho) as img:
        largura_px, altura_px = img.size

    if caminho.name in DIAGRAMAS_PAISAGEM:
        largura_max = PAISAGEM[0] - 2 * MARGEM
        # Cabeçalho, rodapé, legenda e, quando houver, o marcador de seção.
        altura_max = PAISAGEM[1] - (6.1 if titulo is not None else 5.4) * cm
        escala = min(largura_max / largura_px, altura_max / altura_px)
        largura = largura_px * escala
        altura = altura_px * escala
        elementos = [NextPageTemplate("paisagem"), PageBreak()]
        if titulo is not None:
            elementos.append(titulo)
        elementos.extend(
            [
                Image(str(caminho), width=largura, height=altura),
                Paragraph(inline(legenda), ESTILO_LEGENDA),
                NextPageTemplate("miolo"),
                PageBreak(),
            ]
        )
        return elementos

    largura_max = min(LARGURA_UTIL, 16.6 * cm)
    altura_max = 19.5 * cm
    escala = min(largura_max / largura_px, altura_max / altura_px)
    largura = largura_px * escala
    altura = altura_px * escala
    elementos = [
        Image(str(caminho), width=largura, height=altura),
        Paragraph(inline(legenda), ESTILO_LEGENDA),
    ]
    if agrupar:
        return [KeepTogether(elementos)]
    return elementos


# ---------------------------------------------------------------------------
# Parser do Markdown
# ---------------------------------------------------------------------------
RE_SEPARADOR_TABELA = re.compile(r"^\|?[\s:|-]+\|[\s:|-]*$")
RE_IMAGEM = re.compile(r"^!\[([^\]]*)\]\(([^)]+)\)\s*$")
RE_BULLET = re.compile(r"^\s*[-*]\s+(.*)$")
RE_NUMERADO = re.compile(r"^\s*\d+\.\s+(.*)$")
RE_REGRA = re.compile(r"^\s*([-*_])\1{2,}\s*$")


def dividir_celulas(linha: str) -> list[str]:
    linha = linha.strip()
    if linha.startswith("|"):
        linha = linha[1:]
    if linha.endswith("|"):
        linha = linha[:-1]
    return [c.strip() for c in linha.split("|")]


def quebrar_codigo(linha: str, limite: int = 104) -> list[str]:
    """Quebra linhas longas de código preservando a indentação."""
    if len(linha) <= limite:
        return [linha]
    saida = []
    resto = linha
    recuo = " " * (len(linha) - len(linha.lstrip()))
    while len(resto) > limite:
        corte = resto.rfind(" ", 0, limite)
        if corte <= len(recuo):
            corte = limite
        saida.append(resto[:corte])
        resto = recuo + "    " + resto[corte:].lstrip()
    saida.append(resto)
    return saida


def parse_markdown(texto: str) -> list:
    """Converte o Markdown em uma lista de flowables."""
    linhas = texto.splitlines()
    flowables: list = []
    i = 0
    total = len(linhas)
    viu_h1 = False
    subtitulo_usado = False

    while i < total:
        linha = linhas[i]
        limpa = linha.strip()

        # Linha vazia
        if not limpa:
            i += 1
            continue

        # Bloco de código
        if limpa.startswith("```"):
            linguagem = limpa[3:].strip().lower()
            i += 1
            bloco: list[str] = []
            while i < total and not linhas[i].strip().startswith("```"):
                bloco.append(linhas[i].rstrip())
                i += 1
            i += 1  # fecha a cerca

            if linguagem == "mermaid":
                aviso = (
                    "Diagrama Mermaid — a versão vetorial editável está em "
                    "DOCUMENTACAO.md e nos arquivos de figura."
                )
                flowables.append(Paragraph(inline(aviso), ESTILO_LEGENDA))
                continue

            corpo: list[str] = []
            for item in bloco:
                corpo.extend(quebrar_codigo(limpar(item)))
            if corpo:
                flowables.append(
                    Preformatted("\n".join(corpo), ESTILO_CODIGO)
                )
            continue

        # Título
        if limpa.startswith("#"):
            nivel = len(limpa) - len(limpa.lstrip("#"))
            texto_titulo = limpa[nivel:].strip()
            if nivel == 1:
                # O H1 do documento é o título da capa; não entra no sumário.
                viu_h1 = True
                i += 1
                continue
            if nivel == 2 and viu_h1 and not subtitulo_usado:
                # Primeiro ## após o H1: subtítulo do documento, fora do sumário.
                paragrafo_titulo = Paragraph(inline(texto_titulo), ESTILO_SUBTITULO_DOC)
                subtitulo_usado = True
            elif nivel == 2:
                paragrafo_titulo = Paragraph(inline(texto_titulo), ESTILO_H1)
            elif nivel == 3:
                paragrafo_titulo = Paragraph(inline(texto_titulo), ESTILO_H2)
            else:
                paragrafo_titulo = Paragraph(inline(texto_titulo), ESTILO_H3)

            # Evita título órfão no rodapé quando a seção abre com uma figura
            # em retrato: título, imagem e legenda ficam no mesmo bloco.
            j = i + 1
            while j < total and not linhas[j].strip():
                j += 1
            if j < total:
                match_img = RE_IMAGEM.match(linhas[j].strip())
                if match_img:
                    legenda, caminho_rel = match_img.group(1), match_img.group(2)
                    if Path(caminho_rel).name in DIAGRAMAS_PAISAGEM:
                        # O título viaja para a página paisagem, logo acima do
                        # diagrama. Sem isso, o título ficaria sozinho numa
                        # página quase em branco por causa da quebra de página.
                        estilo_rotulo = (
                            ESTILO_H1 if nivel == 2 else ESTILO_H2_PAISAGEM
                        )
                        rotulo = Paragraph(inline(texto_titulo), estilo_rotulo)
                        rotulo.__dict__["keepWithNext"] = 0
                        flowables.extend(
                            montar_imagem(
                                RAIZ / caminho_rel,
                                legenda,
                                agrupar=False,
                                titulo=rotulo,
                            )
                        )
                        i = j + 1
                        continue

                    elementos = montar_imagem(
                        RAIZ / caminho_rel, legenda, agrupar=False
                    )
                    flowables.append(KeepTogether([paragrafo_titulo] + elementos))
                    i = j + 1
                    continue

            flowables.append(paragrafo_titulo)
            i += 1
            continue

        # Regra horizontal
        if RE_REGRA.match(linha):
            flowables.append(Spacer(1, 3))
            flowables.append(
                HRFlowable(width="100%", thickness=0.6, color=CINZA_LINHA, spaceAfter=8)
            )
            i += 1
            continue

        # Imagem isolada
        match_img = RE_IMAGEM.match(limpa)
        if match_img:
            legenda, caminho_rel = match_img.group(1), match_img.group(2)
            flowables.extend(montar_imagem(RAIZ / caminho_rel, legenda))
            i += 1
            continue

        # Tabela
        if limpa.startswith("|") and i + 1 < total and RE_SEPARADOR_TABELA.match(linhas[i + 1].strip()):
            bloco_tabela: list[list[str]] = [dividir_celulas(limpa)]
            i += 2
            while i < total and linhas[i].strip().startswith("|"):
                bloco_tabela.append(dividir_celulas(linhas[i].strip()))
                i += 1
            tabela = montar_tabela(bloco_tabela)
            if tabela is not None:
                # Sem Spacer antes da tabela: o keepWithNext do título precisa
                # enxergar a tabela como o flowable seguinte (Spacer quebraria
                # a corrente e deixaria o título órfão no rodapé).
                flowables.append(tabela)
                flowables.append(Spacer(1, 10))
            continue

        # Citação
        if limpa.startswith(">"):
            acumulado: list[str] = []
            while i < total and linhas[i].strip().startswith(">"):
                acumulado.append(linhas[i].strip().lstrip(">").strip())
                i += 1
            flowables.append(
                Paragraph(inline(" ".join(acumulado)), ESTILO_CITACAO)
            )
            continue

        # Lista com marcadores
        if RE_BULLET.match(linha):
            itens: list[str] = []
            while i < total and RE_BULLET.match(linhas[i]):
                itens.append(RE_BULLET.match(linhas[i]).group(1).strip())
                i += 1
            for item in itens:
                flowables.append(
                    Paragraph(inline(item), ESTILO_BULLET, bulletText="\u2022")
                )
            flowables.append(Spacer(1, 4))
            continue

        # Lista numerada
        if RE_NUMERADO.match(linha):
            numero = 1
            while i < total and RE_NUMERADO.match(linhas[i]):
                item = RE_NUMERADO.match(linhas[i]).group(1).strip()
                flowables.append(
                    Paragraph(inline(item), ESTILO_BULLET, bulletText=f"{numero}.")
                )
                numero += 1
                i += 1
            flowables.append(Spacer(1, 4))
            continue

        # Parágrafo (linhas consecutivas até uma linha vazia ou estrutural)
        paragrafo: list[str] = [limpa]
        i += 1
        while i < total:
            seguinte = linhas[i].strip()
            if (
                not seguinte
                or seguinte.startswith("#")
                or seguinte.startswith("|")
                or seguinte.startswith("```")
                or seguinte.startswith(">")
                or RE_BULLET.match(linhas[i])
                or RE_NUMERADO.match(linhas[i])
                or RE_IMAGEM.match(seguinte)
                or RE_REGRA.match(linhas[i])
            ):
                break
            paragrafo.append(seguinte)
            i += 1
        flowables.append(Paragraph(inline(" ".join(paragrafo)), ESTILO_CORPO))

    return flowables


# ---------------------------------------------------------------------------
# Documento (capa, sumário, cabeçalho e rodapé)
# ---------------------------------------------------------------------------
class DocumentoRelatorio(BaseDocTemplate):
    """DocTemplate com notificação de títulos para o sumário automático."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.titulos: list[tuple[int, str]] = []

    def afterFlowable(self, flowable) -> None:
        if isinstance(flowable, Paragraph):
            nome = flowable.style.name
            if nome == "H1":
                self.notify("TOCEntry", (0, flowable.getPlainText(), self.page))
            elif nome in ("H2", "H2Paisagem"):
                self.notify("TOCEntry", (1, flowable.getPlainText(), self.page))


def desenhar_capa(canvas, doc) -> None:
    """Desenha a capa inteira em canvas, sem depender de flowables."""
    canvas.saveState()
    largura, altura = A4

    canvas.setFillColor(AZUL_ESCURO)
    canvas.rect(0, altura - 13.5 * cm, largura, 13.5 * cm, stroke=0, fill=1)

    canvas.setFillColor(TEAL)
    canvas.rect(0, altura - 13.5 * cm, 0.55 * cm, 13.5 * cm, stroke=0, fill=1)

    canvas.setFillColor(LARANJA)
    canvas.rect(2.0 * cm, altura - 4.05 * cm, 2.6 * cm, 0.12 * cm, stroke=0, fill=1)

    canvas.setFillColor(colors.HexColor("#C9DCE8"))
    canvas.setFont("Helvetica", 9.5)
    canvas.drawString(2.0 * cm, altura - 3.55 * cm, "MBA EM INTELIGÊNCIA ARTIFICIAL E ANALYTICS APLICADOS A NEGÓCIOS")

    canvas.setFillColor(BRANCO)
    canvas.setFont("Helvetica-Bold", 30)
    canvas.drawString(2.0 * cm, altura - 5.4 * cm, "Identidade de Modelo")
    canvas.drawString(2.0 * cm, altura - 6.9 * cm, "e Infraestrutura de MLOps")

    canvas.setFillColor(colors.HexColor("#9FC3D6"))
    canvas.setFont("Helvetica", 14)
    canvas.drawString(2.0 * cm, altura - 8.3 * cm, "CrediFlow PD 30d — risco de inadimplência com governança ponta a ponta")

    canvas.setFillColor(BRANCO)
    canvas.setFont("Helvetica", 10)
    canvas.drawString(2.0 * cm, altura - 9.6 * cm, "Módulo 11 — MLOps  |  Trabalho em Grupo  |  Entrega V4  |  Modelo v1.0.0")
    canvas.drawString(2.0 * cm, altura - 10.3 * cm, "DataOps, MLOps e DevOps: papéis, artefatos e contratos")

    # Cartão de identificação do modelo (valores lidos dos artefatos: sem número digitado à mão)
    import json as _json
    _art = Path(__file__).resolve().parents[1] / "artefatos"
    _met = _json.loads((_art / "metricas.json").read_text(encoding="utf-8"))
    _smoke = _json.loads((_art / "api_smoke_test.json").read_text(encoding="utf-8"))
    _id = _json.loads((_art / "model_identity.json").read_text(encoding="utf-8"))
    _br = lambda v, d: f"{v:.{d}f}".replace(".", ",")
    y_cartao = 5.4 * cm
    canvas.setFillColor(CINZA_CLARO)
    canvas.roundRect(2.0 * cm, y_cartao, largura - 4.0 * cm, 7.1 * cm, 0.25 * cm, stroke=0, fill=1)

    canvas.setFillColor(AZUL_ESCURO)
    canvas.setFont("Helvetica-Bold", 10)
    canvas.drawString(2.5 * cm, y_cartao + 6.55 * cm, "FICHA DO MODELO")

    itens = [
        ("Modelo", "creditflow-pd v1.0.0"),
        ("Tarefa", "Probabilidade de inadimplência em 30 dias"),
        ("Base", "UCI Default of Credit Card Clients — 29.965 registros"),
        ("Decisão apoiada", "Priorização de 25% da carteira para revisão humana"),
        ("Estágio", "producao_restrita (aprovação humana simulada)"),
        ("ROC AUC / PR AUC", f"{_br(_met['teste']['roc_auc'], 4)} / {_br(_met['teste']['pr_auc'], 4)} no holdout"),
        ("Latência p95", f"{_br(_met['latencia']['p95_ms'], 2)} ms (modelo) | {_br(_smoke['latencia_api_p95_ms'], 2)} ms (API HTTP)"),
        ("Artefato", f"modelo_pd.joblib | SHA-256 {_id['artefato']['sha256'][:12]}..."),
    ]
    y = y_cartao + 5.95 * cm
    for rotulo, valor in itens:
        canvas.setFillColor(colors.HexColor("#5A6B7B"))
        canvas.setFont("Helvetica-Bold", 8.2)
        canvas.drawString(2.5 * cm, y, rotulo.upper())
        canvas.setFillColor(CINZA_TEXTO)
        canvas.setFont("Helvetica", 9.2)
        canvas.drawString(6.1 * cm, y, valor)
        y -= 0.72 * cm

    # Cartao de autoria
    canvas.setFillColor(CINZA_CLARO)
    canvas.roundRect(2.0 * cm, 2.85 * cm, largura - 4.0 * cm, 2.2 * cm, 0.25 * cm, stroke=0, fill=1)

    canvas.setFillColor(AZUL_ESCURO)
    canvas.setFont("Helvetica-Bold", 9.5)
    canvas.drawString(2.5 * cm, 4.75 * cm, "AUTORIA")

    integrantes = [
        ("João Pedro de Alencar Costa", "MLOps / Decision Science"),
        ("Trabalho em grupo (3 integrantes)", "MBA FGV — Módulo 11"),
    ]
    y = 4.25 * cm
    for nome, funcao in integrantes:
        canvas.setFillColor(colors.HexColor("#5A6B7B"))
        canvas.setFont("Helvetica-Bold", 8.6)
        canvas.drawString(2.5 * cm, y, nome)
        canvas.setFillColor(CINZA_TEXTO)
        canvas.setFont("Helvetica", 8.6)
        canvas.drawRightString(largura - 2.5 * cm, y, funcao)
        y -= 0.5 * cm

    # Rodapé da capa
    canvas.setFillColor(colors.HexColor("#5A6B7B"))
    canvas.setFont("Helvetica", 8)
    canvas.drawString(
        2.0 * cm,
        2.4 * cm,
        "Documento acadêmico. Aprovações de comitê e DPO são simuladas e não substituem parecer real.",
    )
    canvas.drawString(
        2.0 * cm,
        2.0 * cm,
        f"Gerado em {datetime.now().strftime('%d/%m/%Y %H:%M')} a partir de DOCUMENTACAO.md",
    )

    canvas.setFillColor(AZUL_ESCURO)
    canvas.setFont("Helvetica-Bold", 8)
    canvas.drawRightString(largura - 2.0 * cm, 2.0 * cm, "CrediFlow Pay")
    canvas.restoreState()


def desenhar_miolo(canvas, doc) -> None:
    """Cabeçalho e rodapé das páginas internas."""
    canvas.saveState()
    largura, altura = A4

    canvas.setStrokeColor(CINZA_LINHA)
    canvas.setLineWidth(0.5)
    canvas.line(2.0 * cm, altura - 1.55 * cm, largura - 2.0 * cm, altura - 1.55 * cm)

    canvas.setFillColor(colors.HexColor("#5A6B7B"))
    canvas.setFont("Helvetica", 7.6)
    canvas.drawString(2.0 * cm, altura - 1.35 * cm, "CrediFlow PD 30d — Documentação de Identidade de Modelo")
    canvas.drawRightString(
        largura - 2.0 * cm, altura - 1.35 * cm, "Módulo 11 — MLOps | Trabalho em Grupo"
    )

    canvas.line(2.0 * cm, 1.55 * cm, largura - 2.0 * cm, 1.55 * cm)
    canvas.setFont("Helvetica", 7.6)
    canvas.drawString(2.0 * cm, 1.2 * cm, "Documento acadêmico — não substitui parecer regulatório")
    canvas.setFillColor(AZUL_ESCURO)
    canvas.setFont("Helvetica-Bold", 8)
    canvas.drawRightString(largura - 2.0 * cm, 1.2 * cm, f"Página {canvas.getPageNumber()}")
    canvas.restoreState()


def desenhar_paisagem(canvas, doc) -> None:
    """Cabeçalho e rodapé das páginas em paisagem (diagramas)."""
    canvas.saveState()
    largura, altura = PAISAGEM

    canvas.setStrokeColor(CINZA_LINHA)
    canvas.setLineWidth(0.5)
    canvas.line(MARGEM, altura - 1.55 * cm, largura - MARGEM, altura - 1.55 * cm)

    canvas.setFillColor(colors.HexColor("#5A6B7B"))
    canvas.setFont("Helvetica", 7.6)
    canvas.drawString(MARGEM, altura - 1.35 * cm, "CrediFlow PD 30d — Documentação de Identidade de Modelo")
    canvas.drawRightString(
        largura - MARGEM, altura - 1.35 * cm, "Módulo 11 — MLOps | Trabalho em Grupo"
    )

    canvas.line(MARGEM, 1.55 * cm, largura - MARGEM, 1.55 * cm)
    canvas.setFont("Helvetica", 7.6)
    canvas.drawString(MARGEM, 1.2 * cm, "Documento acadêmico — não substitui parecer regulatório")
    canvas.setFillColor(AZUL_ESCURO)
    canvas.setFont("Helvetica-Bold", 8)
    canvas.drawRightString(largura - MARGEM, 1.2 * cm, f"Página {canvas.getPageNumber()}")
    canvas.restoreState()


def construir_sumario() -> TableOfContents:
    """Configura o sumário automático."""
    toc = TableOfContents()
    toc.levelStyles = [
        ParagraphStyle(
            "TOC1",
            fontName="Helvetica-Bold",
            fontSize=9.6,
            leading=15,
            textColor=AZUL_ESCURO,
            leftIndent=0,
            firstLineIndent=0,
            spaceBefore=5,
        ),
        ParagraphStyle(
            "TOC2",
            fontName="Helvetica",
            fontSize=8.6,
            leading=12.4,
            textColor=CINZA_TEXTO,
            leftIndent=14,
            firstLineIndent=0,
        ),
    ]
    toc.dotsMinLevel = 0
    return toc


def main() -> None:
    if not FONTE_MD.exists():
        raise SystemExit(f"Arquivo não encontrado: {FONTE_MD}")

    texto = FONTE_MD.read_text(encoding="utf-8")
    conteudo = parse_markdown(texto)

    documento = DocumentoRelatorio(
        str(SAIDA),
        pagesize=A4,
        leftMargin=2.0 * cm,
        rightMargin=2.0 * cm,
        topMargin=2.15 * cm,
        bottomMargin=1.95 * cm,
        title="Identidade de Modelo e Infraestrutura de MLOps - CrediFlow PD 30d",
        author="MBA IA & Analytics Aplicados a Negócios - Módulo 11 MLOps",
        subject="DataOps, MLOps e DevOps: identidade de modelo, infraestrutura e segregação",
        creator="scripts/gerar_relatorio_pdf.py",
    )

    quadro = Frame(
        documento.leftMargin,
        documento.bottomMargin,
        documento.width,
        documento.height,
        id="miolo",
        leftPadding=0,
        rightPadding=0,
        topPadding=0,
        bottomPadding=0,
    )

    quadro_paisagem = Frame(
        MARGEM,
        documento.bottomMargin,
        PAISAGEM[0] - 2 * MARGEM,
        PAISAGEM[1] - documento.topMargin - documento.bottomMargin,
        id="paisagem",
        leftPadding=0,
        rightPadding=0,
        topPadding=0,
        bottomPadding=0,
    )

    documento.addPageTemplates(
        [
            PageTemplate(id="capa", frames=[quadro], onPage=desenhar_capa),
            PageTemplate(id="miolo", frames=[quadro], onPage=desenhar_miolo),
            PageTemplate(
                id="paisagem",
                frames=[quadro_paisagem],
                onPage=desenhar_paisagem,
                pagesize=PAISAGEM,
            ),
        ]
    )

    capa_flowables = [
        Spacer(1, 13.6 * cm),  # a capa é desenhada em canvas; aqui só empurra
        NextPageTemplate("miolo"),
        PageBreak(),
    ]

    sumario = [
        Paragraph("Sumário", ESTILO_TITULO_SUMARIO),
        HRFlowable(width="100%", thickness=1.0, color=TEAL, spaceAfter=12),
        construir_sumario(),
        PageBreak(),
    ]

    documento.multiBuild(capa_flowables + sumario + conteudo)

    tamanho_kb = SAIDA.stat().st_size / 1024
    print(f"[CHECK] PDF gerado: {SAIDA}")
    print(f"[CHECK] Tamanho: {tamanho_kb:.1f} KB")


if __name__ == "__main__":
    main()
