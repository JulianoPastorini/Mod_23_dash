from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from dash import Dash, Input, Output, dcc, html


BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "ecommerce_estatistica.csv"


def carregar_dados() -> pd.DataFrame:
	if not DATA_FILE.exists():
		raise FileNotFoundError(f"Arquivo não encontrado: {DATA_FILE}")

	df = pd.read_csv(DATA_FILE)

	if "Unnamed: 0" in df.columns:
		df = df.drop(columns=["Unnamed: 0"])

	colunas_numericas = ["Preço", "Nota", "N_Avaliações", "Desconto", "Qtd_Vendidos_Cod"]
	for coluna in colunas_numericas:
		if coluna in df.columns:
			df[coluna] = pd.to_numeric(df[coluna], errors="coerce")

	if "Gênero" in df.columns:
		df["Gênero"] = df["Gênero"].fillna("Não informado")

	return df


def filtrar_dados(df: pd.DataFrame, genero: str) -> pd.DataFrame:
	if genero == "Todos" or "Gênero" not in df.columns:
		return df.copy()
	return df[df["Gênero"] == genero].copy()


def figura_histograma(df: pd.DataFrame) -> go.Figure:
	fig = px.histogram(
		df,
		x="Preço",
		nbins=25,
		title="Histograma de Preço dos Produtos",
		labels={"Preço": "Preço (R$)", "count": "Frequência"},
		color_discrete_sequence=["#2563eb"],
	)
	fig.update_layout(template="plotly_white")
	return fig


def figura_dispersao(df: pd.DataFrame) -> go.Figure:
	fig = px.scatter(
		df,
		x="Desconto",
		y="N_Avaliações",
		color="Gênero" if "Gênero" in df.columns else None,
		hover_data=["Marca", "Preço", "Nota"] if all(c in df.columns for c in ["Marca", "Preço", "Nota"]) else None,
		title="Dispersão: Desconto x Número de Avaliações",
		labels={"Desconto": "Desconto (%)", "N_Avaliações": "Número de Avaliações"},
	)
	fig.update_layout(template="plotly_white")
	return fig


def figura_mapa_calor(df: pd.DataFrame) -> go.Figure:
	colunas = [col for col in ["Preço", "Nota", "N_Avaliações", "Desconto", "Qtd_Vendidos_Cod"] if col in df.columns]
	correlacao = df[colunas].corr(numeric_only=True).round(2)

	fig = go.Figure(
		data=go.Heatmap(
			z=correlacao.values,
			x=correlacao.columns,
			y=correlacao.index,
			colorscale="RdBu",
			zmid=0,
			text=correlacao.values,
			texttemplate="%{text}",
			hovertemplate="X: %{x}<br>Y: %{y}<br>Correlação: %{z}<extra></extra>",
		)
	)
	fig.update_layout(
		title="Mapa de Calor: Correlação entre Variáveis Numéricas",
		xaxis_title="Variáveis",
		yaxis_title="Variáveis",
		template="plotly_white",
	)
	return fig


def figura_barra(df: pd.DataFrame, top_n: int) -> go.Figure:
	contagem = df["Marca"].value_counts().head(top_n).sort_values(ascending=True)
	dados = contagem.reset_index()
	dados.columns = ["Marca", "Quantidade"]

	fig = px.bar(
		dados,
		x="Quantidade",
		y="Marca",
		orientation="h",
		title=f"Gráfico de Barra: Top {top_n} Marcas por Quantidade de Produtos",
		labels={"Quantidade": "Quantidade de Produtos", "Marca": "Marca"},
		color_discrete_sequence=["#16a34a"],
	)
	fig.update_layout(template="plotly_white")
	return fig


def figura_pizza(df: pd.DataFrame) -> go.Figure:
	dados = df["Gênero"].value_counts().reset_index()
	dados.columns = ["Gênero", "Quantidade"]
	fig = px.pie(
		dados,
		names="Gênero",
		values="Quantidade",
		title="Gráfico de Pizza: Distribuição de Produtos por Gênero",
		hole=0.35,
	)
	fig.update_traces(textposition="inside", textinfo="percent+label")
	fig.update_layout(template="plotly_white")
	return fig


def figura_densidade(df: pd.DataFrame) -> go.Figure:
	fig = px.histogram(
		df,
		x="Desconto",
		marginal="violin",
		histnorm="probability density",
		title="Gráfico de Densidade: Distribuição de Descontos",
		labels={"Desconto": "Desconto (%)", "probability density": "Densidade"},
		color_discrete_sequence=["#dc2626"],
	)
	fig.update_layout(template="plotly_white")
	return fig


def figura_regressao(df: pd.DataFrame) -> go.Figure:
	fig = px.scatter(
		df,
		x="Preço",
		y="Nota",
		trendline="ols",
		title="Gráfico de Regressão: Relação entre Preço e Nota",
		labels={"Preço": "Preço (R$)", "Nota": "Nota"},
		color_discrete_sequence=["#7c3aed"],
	)
	fig.update_layout(template="plotly_white")
	return fig


def layout_app(df: pd.DataFrame) -> html.Div:
	opcoes_genero = [{"label": "Todos", "value": "Todos"}]
	if "Gênero" in df.columns:
		opcoes_genero.extend(
			{"label": genero, "value": genero}
			for genero in sorted(df["Gênero"].dropna().unique())
		)

	return html.Div(
		[
			html.H1("Dashboard de E-commerce - Análise Estatística"),
			html.P(
				"Visualização interativa dos principais gráficos do módulo anterior "
				"(histograma, dispersão, mapa de calor, barra, pizza, densidade e regressão)."
			),
			html.Div(
				[
					html.Div(
						[
							html.Label("Filtrar por gênero:"),
							dcc.Dropdown(
								id="filtro-genero",
								options=opcoes_genero,
								value="Todos",
								clearable=False,
							),
						],
						style={"width": "48%"},
					),
					html.Div(
						[
							html.Label("Quantidade de marcas no gráfico de barra:"),
							dcc.Slider(
								id="top-marcas",
								min=5,
								max=15,
								step=1,
								value=10,
								marks={i: str(i) for i in range(5, 16, 2)},
							),
						],
						style={"width": "48%"},
					),
				],
				style={"display": "flex", "justifyContent": "space-between", "gap": "1rem", "marginBottom": "1rem"},
			),
			dcc.Graph(id="grafico-histograma"),
			dcc.Graph(id="grafico-dispersao"),
			dcc.Graph(id="grafico-mapa-calor"),
			dcc.Graph(id="grafico-barra"),
			dcc.Graph(id="grafico-pizza"),
			dcc.Graph(id="grafico-densidade"),
			dcc.Graph(id="grafico-regressao"),
		],
		style={"maxWidth": "1200px", "margin": "0 auto", "padding": "1.5rem"},
	)


df_base = carregar_dados()
app = Dash(__name__)
app.title = "Dashboard E-commerce"
app.layout = layout_app(df_base)


@app.callback(
	Output("grafico-histograma", "figure"),
	Output("grafico-dispersao", "figure"),
	Output("grafico-mapa-calor", "figure"),
	Output("grafico-barra", "figure"),
	Output("grafico-pizza", "figure"),
	Output("grafico-densidade", "figure"),
	Output("grafico-regressao", "figure"),
	Input("filtro-genero", "value"),
	Input("top-marcas", "value"),
)
def atualizar_graficos(genero: str, top_n: int):
	df_filtrado = filtrar_dados(df_base, genero)

	if df_filtrado.empty:
		mensagem = go.Figure()
		mensagem.update_layout(
			title="Sem dados para o filtro selecionado",
			xaxis={"visible": False},
			yaxis={"visible": False},
			annotations=[{"text": "Selecione outro filtro", "showarrow": False, "font": {"size": 18}}],
		)
		return (mensagem, mensagem, mensagem, mensagem, mensagem, mensagem, mensagem)

	return (
		figura_histograma(df_filtrado),
		figura_dispersao(df_filtrado),
		figura_mapa_calor(df_filtrado),
		figura_barra(df_filtrado, int(top_n)),
		figura_pizza(df_filtrado),
		figura_densidade(df_filtrado),
		figura_regressao(df_filtrado),
	)


if __name__ == "__main__":
	app.run(debug=True)
