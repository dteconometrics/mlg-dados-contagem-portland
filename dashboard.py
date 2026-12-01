"""
Dashboard Interativo — MLG para Dados de Contagem (Projeto Portland)
Focado em:
  1. Visualização dos Dados (Análise Exploratória)
  2. Comparação dos 4 Modelos (Poisson, BNeg/NB2, ZIP e ZINB — apenas p < 0,05)
  3. Visualização das Saídas das Regressões (Gráfico de Coeficientes + Tabela + Summary)

Como executar:
    python dashboard.py
Acesse no navegador: http://127.0.0.1:8050
"""
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import statsmodels.api as sm
from dash import Dash, Input, Output, dash_table, dcc, html
from plotly.subplots import make_subplots
from scipy import stats

warnings.filterwarnings("ignore")

# ==============================================================================
# 1. CARREGAMENTO DOS DADOS E ESTIMAÇÃO DOS 4 MODELOS (ESPELHO DE projeto_contagem.py)
# ==============================================================================
PASTA = Path(__file__).resolve().parent
ARQUIVO_CSV = PASTA / "amostra_portland.csv"
if not ARQUIVO_CSV.exists():
    ARQUIVO_CSV = PASTA.parent / "amostra_portland.csv"

df_raw = pd.read_csv(ARQUIVO_CSV)
NOMES_PT = {
    "CASEID": "id_caso",
    "violence": "indice_violencia",
    "Edu_v": "escolaridade_vitima",
    "Edu_b": "escolaridade_agressor",
    "Emp_v": "emprego_integral_vitima",
    "Emp_b": "emprego_integral_agressor",
    "Inc_v": "faixa_renda_vitima",
    "Inc_b": "faixa_renda_agressor",
    "Fam_v": "interacao_familiar_vitima",
    "Fam_b": "interacao_familiar_agressor",
    "Club_v": "participacao_clube_vitima",
    "Club_b": "participacao_clube_agressor",
    "Drug_v": "problema_alcool_drogas_vitima",
    "Drug_b": "problema_alcool_drogas_agressor",
}
df = df_raw.rename(columns=NOMES_PT).drop(columns=["id_caso"])
y = df["indice_violencia"]
positivos = y[y > 0]

# --- 1. Poisson (apenas p < 0.05 — 10 variáveis) ---
preditores_completos = df.columns.drop(["indice_violencia"])
m_pois_full = sm.Poisson.from_formula(
    "indice_violencia ~ " + " + ".join(preditores_completos), data=df
).fit(disp=False)
preditores_poisson = [v for v in preditores_completos if m_pois_full.pvalues[v] < 0.05]
modelo_poisson = sm.Poisson.from_formula(
    "indice_violencia ~ " + " + ".join(preditores_poisson), data=df
).fit(disp=False)

# --- 2. Binomial Negativo NB2 (apenas p < 0.05 — Drug_b) ---
modelo_bneg = sm.NegativeBinomial.from_formula(
    "indice_violencia ~ problema_alcool_drogas_agressor", data=df
).fit(maxiter=300, disp=False)

# --- 3. ZIP (apenas p < 0.05 em X [8 vars] e W [Fam_b]) ---
W_step = sm.add_constant(df[["interacao_familiar_agressor"]].astype(float))
preditores_zip = [
    "escolaridade_vitima",
    "faixa_renda_vitima",
    "faixa_renda_agressor",
    "interacao_familiar_agressor",
    "participacao_clube_vitima",
    "participacao_clube_agressor",
    "problema_alcool_drogas_vitima",
    "problema_alcool_drogas_agressor",
]
X_zip = sm.add_constant(df[preditores_zip].astype(float))
modelo_zip = sm.ZeroInflatedPoisson(
    endog=y.values, exog=X_zip, exog_infl=W_step, inflation="logit"
).fit(method="bfgs", maxiter=500, disp=False)

# --- 4. ZINB (apenas p < 0.05 em X [4 vars] e W [Fam_b], com warm-start) ---
preditores_zinb = [
    "escolaridade_vitima",
    "participacao_clube_vitima",
    "participacao_clube_agressor",
    "problema_alcool_drogas_agressor",
]
X_zinb = sm.add_constant(df[preditores_zinb].astype(float))
W0 = sm.add_constant(pd.DataFrame(index=df.index))
m_zinb_w0 = sm.ZeroInflatedNegativeBinomialP(
    endog=y.values, exog=X_zinb, exog_infl=W0, inflation="logit", p=2
).fit(method="bfgs", maxiter=500, disp=False)
start_zinb = np.r_[m_zinb_w0.params.iloc[0], 0.0, m_zinb_w0.params.iloc[1:]]
modelo_zinb = sm.ZeroInflatedNegativeBinomialP(
    endog=y.values, exog=X_zinb, exog_infl=W_step, inflation="logit", p=2
).fit(start_params=start_zinb, method="bfgs", maxiter=1000, disp=False)

MODELOS = {
    "Poisson": {
        "titulo": "1. Poisson (10 variáveis, p < 0,05)",
        "res": modelo_poisson,
        "cor": "#4f46e5",
        "vars_desc": "10 variáveis (contagem)",
    },
    "ZIP": {
        "titulo": "2. Zero-Inflated Poisson — ZIP (8 vars em X + Fam_b em W)",
        "res": modelo_zip,
        "cor": "#db2777",
        "vars_desc": "8 vars em X + Fam_b em W",
    },
    "BNeg": {
        "titulo": "3. Binomial Negativo — NB2 (Drug_b, p < 0,05)",
        "res": modelo_bneg,
        "cor": "#d97706",
        "vars_desc": "1 variável (Drug_b) + alpha",
    },
    "ZINB": {
        "titulo": "4. Zero-Inflated Negative Binomial — ZINB (4 vars em X + Fam_b em W)",
        "res": modelo_zinb,
        "cor": "#0f766e",
        "vars_desc": "4 vars em X + Fam_b em W + alpha",
    },
}

ROTULOS_VAR = {
    "Intercept": "Intercepto (α)",
    "const": "Intercepto (α)",
    "inflate_const": "Inflação: Intercepto (γ)",
    "inflate_interacao_familiar_agressor": "Inflação: Interação familiar agressor (δ₁)",
    "escolaridade_vitima": "Escolaridade da vítima",
    "escolaridade_agressor": "Escolaridade do agressor",
    "emprego_integral_vitima": "Emprego integral da vítima",
    "faixa_renda_vitima": "Faixa de renda da vítima",
    "faixa_renda_agressor": "Faixa de renda do agressor",
    "interacao_familiar_agressor": "Interação familiar do agressor",
    "participacao_clube_vitima": "Participação em clube (vítima)",
    "participacao_clube_agressor": "Participação em clube (agressor)",
    "problema_alcool_drogas_vitima": "Álcool/drogas (vítima)",
    "problema_alcool_drogas_agressor": "Álcool/drogas (agressor)",
    "alpha": "Superdispersão (φ = alpha)",
}


def fmt_br(valor, casas=2):
    return f"{valor:,.{casas}f}".replace(",", "_").replace(".", ",").replace("_", ".")


def lr_stat(m0, m1):
    stat = -2.0 * (m0.llf - m1.llf)
    pval = float(stats.chi2.sf(stat, 1))
    return stat, pval


def vuong_z_p(m1, m2):
    p1 = pd.DataFrame(m1.predict(which="prob"))
    p2 = pd.DataFrame(m2.predict(which="prob"))
    y_obs = m1.model.endog.astype(int)
    pr1 = np.array([p1.iloc[i, list(p1.columns).index(v)] for i, v in enumerate(y_obs)])
    pr2 = np.array([p2.iloc[i, list(p2.columns).index(v)] for i, v in enumerate(y_obs)])
    diff = np.log(pr2) - np.log(pr1)
    z = float(np.sum(diff) / (np.std(diff) * np.sqrt(len(diff))))
    pval = float(1 - stats.norm.cdf(z) if z > 0 else stats.norm.cdf(z))
    return z, pval


def tabela_coeficientes(res):
    ci = res.conf_int()
    linhas = []
    for nome in res.params.index:
        coef = float(res.params[nome])
        se = float(res.bse[nome])
        zval = float(res.tvalues[nome])
        pval = float(res.pvalues[nome])
        lo = float(ci.loc[nome, 0])
        hi = float(ci.loc[nome, 1])
        if nome.startswith("inflate_"):
            comp = "Inflação (Logit)"
        elif nome == "alpha":
            comp = "Dispersão"
        else:
            comp = "Contagem"
        irr = "-" if nome in ("alpha", "Intercept", "const", "inflate_const") else f"{np.exp(coef):.3f}"
        linhas.append({
            "chave": nome,
            "Variável": ROTULOS_VAR.get(nome, nome),
            "Componente": comp,
            "Coef.": round(coef, 4),
            "Erro-Padrão": round(se, 4),
            "z": round(zval, 3),
            "p-valor": "< 0,0001" if pval < 0.0001 else f"{pval:.4f}".replace(".", ","),
            "IC 95%": f"[{lo:.3f}; {hi:.3f}]",
            "exp(Coef.)": irr,
            "lo": lo,
            "hi": hi,
            "pval_num": pval,
        })
    return pd.DataFrame(linhas)


# ==============================================================================
# 2. GRÁFICOS FIXOS (ABA 1 E ABA 2)
# ==============================================================================
def fig_distribuicao_y():
    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=("Entrevistas: Zero vs. Positivo", "Distribuição dos Índices Positivos (Y > 0)"),
        column_widths=[0.35, 0.65],
    )
    fig.add_trace(
        go.Bar(
            x=["Zero (0)", "Positivo (> 0)"],
            y=[int(y.eq(0).sum()), int(len(positivos))],
            text=[f"142 (66,4%)", f"72 (33,6%)"],
            textposition="outside",
            marker_color=["#64748b", "#0f766e"],
            showlegend=False,
        ),
        row=1, col=1,
    )
    freq_pos = positivos.value_counts().sort_index()
    fig.add_trace(
        go.Bar(
            x=freq_pos.index,
            y=freq_pos.values,
            marker_color="#0284c7",
            hovertemplate="Índice: %{x}<br>Entrevistas: %{y}<extra></extra>",
            showlegend=False,
        ),
        row=1, col=2,
    )
    fig.update_yaxes(title_text="Nº de entrevistas", range=[0, 170], row=1, col=1)
    fig.update_yaxes(title_text="Nº de entrevistas", row=1, col=2)
    fig.update_xaxes(title_text="Índice de violência", row=1, col=2)
    fig.update_layout(
        template="plotly_white",
        height=370,
        margin=dict(t=45, b=40, l=45, r=20),
    )
    return fig


def fig_perfil_vitima_agressor():
    itens = [
        ("Emprego integral", "emprego_integral"),
        ("Interação familiar", "interacao_familiar"),
        ("Participação em clube", "participacao_clube"),
        ("Álcool ou drogas", "problema_alcool_drogas"),
    ]
    labels = [x[0] for x in itens]
    vit = [100 * df[f"{p}_vitima"].mean() for _, p in itens]
    agr = [100 * df[f"{p}_agressor"].mean() for _, p in itens]

    fig = go.Figure([
        go.Bar(name="Vítima (%)", x=labels, y=vit, marker_color="#0f766e",
               text=[f"{v:.1f}%" for v in vit], textposition="outside"),
        go.Bar(name="Agressor (%)", x=labels, y=agr, marker_color="#0284c7",
               text=[f"{a:.1f}%" for a in agr], textposition="outside"),
    ])
    fig.update_layout(
        barmode="group",
        template="plotly_white",
        title="Indicadores Comportamentais e Socioeconômicos: Vítima vs. Agressor (%)",
        yaxis=dict(title="Percentual (%)", range=[0, 100]),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        height=370,
        margin=dict(t=70, b=40, l=50, r=20),
    )
    return fig


def fig_comparacao_loglik():
    nomes = ["Poisson", "ZIP", "BNeg", "ZINB"]
    lls = [MODELOS[k]["res"].llf for k in nomes]
    cores = [MODELOS[k]["cor"] for k in nomes]

    fig = go.Figure(go.Bar(
        y=nomes,
        x=lls,
        orientation="h",
        marker_color=cores,
        text=[fmt_br(v, 2) for v in lls],
        textposition="inside",
        insidetextanchor="middle",
        textfont=dict(color="white", size=14),
        hovertemplate="%{y}<br>Log-Likelihood: %{x:.2f}<extra></extra>",
    ))
    fig.update_layout(
        template="plotly_white",
        title="Comparação dos Log-Likelihoods (quanto mais próximo de 0, melhor)",
        xaxis_title="Log-Likelihood (LL)",
        yaxis_title="Modelo",
        height=360,
        margin=dict(t=50, b=45, l=65, r=25),
    )
    return fig


def fig_comparacao_aic_bic():
    nomes = ["Poisson", "ZIP", "BNeg", "ZINB"]
    aics = [MODELOS[k]["res"].aic for k in nomes]
    bics = [MODELOS[k]["res"].bic for k in nomes]

    fig = go.Figure([
        go.Bar(name="AIC", x=nomes, y=aics, marker_color="#0f766e",
               text=[fmt_br(v, 1) for v in aics], textposition="outside"),
        go.Bar(name="BIC", x=nomes, y=bics, marker_color="#64748b",
               text=[fmt_br(v, 1) for v in bics], textposition="outside"),
    ])
    fig.update_layout(
        barmode="group",
        template="plotly_white",
        title="Critérios de Informação: AIC e BIC (quanto menor, melhor)",
        yaxis=dict(title="Valor", range=[0, max(bics) * 1.15]),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        height=360,
        margin=dict(t=65, b=45, l=55, r=20),
    )
    return fig


# Tabela resumo dos 4 modelos e testes formais
TABELA_MODELOS = []
for k in ["Poisson", "ZIP", "BNeg", "ZINB"]:
    r = MODELOS[k]["res"]
    alpha_val = fmt_br(float(r.params["alpha"]), 3) if "alpha" in r.params.index else "—"
    TABELA_MODELOS.append({
        "Modelo": k,
        "Especificação (p < 0,05)": MODELOS[k]["vars_desc"],
        "Log-Likelihood": fmt_br(r.llf, 2),
        "AIC": fmt_br(r.aic, 2),
        "BIC": fmt_br(r.bic, 2),
        "Superdispersão (alpha)": alpha_val,
    })

lr_pb, p_pb = lr_stat(modelo_poisson, modelo_bneg)
lr_pz, p_pz = lr_stat(modelo_poisson, modelo_zip)
lr_zz, p_zz = lr_stat(modelo_zip, modelo_zinb)
lr_bz, p_bz = lr_stat(modelo_bneg, modelo_zinb)
vz_pz, vp_pz = vuong_z_p(modelo_poisson, modelo_zip)
vz_bz, vp_bz = vuong_z_p(modelo_bneg, modelo_zinb)

TABELA_TESTES = [
    {"Teste": "Cameron & Trivedi (Superdispersão no Poisson)", "Estatística": "t = 4,134", "p-valor": "0,0001", "Conclusão": "Rejeita equidispersão (há superdispersão)"},
    {"Teste": "Vuong: Poisson vs. ZIP", "Estatística": f"z = {fmt_br(vz_pz, 3)}", "p-valor": "< 0,0001", "Conclusão": "Há inflação de zeros (favorece ZIP)"},
    {"Teste": "Vuong: BNeg vs. ZINB", "Estatística": f"z = {fmt_br(vz_bz, 3)}", "p-valor": fmt_br(vp_bz, 4), "Conclusão": "Há inflação de zeros (favorece ZINB)"},
    {"Teste": "LR Test: Poisson vs. BNeg", "Estatística": f"χ² = {fmt_br(lr_pb, 2)}", "p-valor": "< 0,0001", "Conclusão": "BNeg superior ao Poisson"},
    {"Teste": "LR Test: ZIP vs. ZINB", "Estatística": f"χ² = {fmt_br(lr_zz, 2)}", "p-valor": "< 0,0001", "Conclusão": "Superdispersão significativa (favorece ZINB)"},
    {"Teste": "LR Test: BNeg vs. ZINB", "Estatística": f"χ² = {fmt_br(lr_bz, 2)}", "p-valor": "< 0,0001", "Conclusão": "ZINB superior à Binomial Negativa"},
]


# ==============================================================================
# 3. LAYOUT SIMPLIFICADO E LIMPO DO DASHBOARD (3 ABAS)
# ==============================================================================
app = Dash(__name__)
server = app.server
app.title = "Projeto Portland · MLG para Dados de Contagem"

CARD = {
    "backgroundColor": "#ffffff",
    "border": "1px solid #e2e8f0",
    "borderRadius": "10px",
    "padding": "16px 18px",
    "boxShadow": "0 1px 3px rgba(15, 23, 42, 0.05)",
    "marginBottom": "18px",
}

KPI = {
    **CARD,
    "flex": "1 1 200px",
    "marginBottom": "0",
    "borderTop": "4px solid #0f766e",
}

STYLE_TAB = {"padding": "10px 18px", "fontWeight": "600", "color": "#475569", "fontSize": "14px"}
STYLE_TAB_SEL = {**STYLE_TAB, "color": "#0f766e", "borderTop": "3px solid #0f766e"}

app.layout = html.Div([
    # Cabeçalho
    html.Header([
        html.Div([
            html.H1("Modelos de Contagem — Violência Doméstica em Portland",
                    style={"margin": "0 0 6px 0", "fontSize": "24px", "fontWeight": "800", "color": "#ffffff"}),
            html.P("Poisson · Binomial Negativo (NB2) · ZIP · ZINB  |  Amostra: n = 214 entrevistas (ICPSR 3353 · Famoye & Singh, 2006)",
                   style={"margin": "0", "fontSize": "14px", "color": "#ccfbf1"}),
        ], style={"maxWidth": "1180px", "margin": "0 auto", "padding": "20px 24px"})
    ], style={"background": "linear-gradient(135deg, #134e4a 0%, #0f766e 100%)", "marginBottom": "20px"}),

    html.Main([
        # 4 KPIs Diretos
        html.Div([
            html.Div([
                html.Div("Amostra (Onda 2)", style={"fontSize": "12px", "color": "#64748b", "fontWeight": "600"}),
                html.Div("214 entrevistas", style={"fontSize": "22px", "fontWeight": "800", "color": "#0f172a"}),
                html.Div("142 zeros (66,4%) · 72 positivos", style={"fontSize": "12px", "color": "#0f766e"}),
            ], style=KPI),
            html.Div([
                html.Div("Superdispersão", style={"fontSize": "12px", "color": "#64748b", "fontWeight": "600"}),
                html.Div(f"Var / Média = {fmt_br(y.var() / y.mean(), 2)}×", style={"fontSize": "22px", "fontWeight": "800", "color": "#b45309"}),
                html.Div(f"Média = {fmt_br(y.mean())} · Variância = {fmt_br(y.var())}", style={"fontSize": "12px", "color": "#78350f"}),
            ], style={**KPI, "borderTop": "4px solid #d97706"}),
            html.Div([
                html.Div("Índice entre Positivos", style={"fontSize": "12px", "color": "#64748b", "fontWeight": "600"}),
                html.Div(f"Média = {fmt_br(positivos.mean(), 2)}", style={"fontSize": "22px", "fontWeight": "800", "color": "#0284c7"}),
                html.Div(f"Mín = 1 · Máx = {int(y.max())} episódios", style={"fontSize": "12px", "color": "#0369a1"}),
            ], style={**KPI, "borderTop": "4px solid #0284c7"}),
            html.Div([
                html.Div("Melhor Modelo (LL e AIC)", style={"fontSize": "12px", "color": "#64748b", "fontWeight": "600"}),
                html.Div("ZINB (AIC = 757,37)", style={"fontSize": "22px", "fontWeight": "800", "color": "#0f766e"}),
                html.Div("LL = -370,69 · alpha = 1,958", style={"fontSize": "12px", "color": "#0f766e"}),
            ], style=KPI),
        ], style={"display": "flex", "flexWrap": "wrap", "gap": "14px", "marginBottom": "20px"}),

        # 3 Abas Diretas
        dcc.Tabs(id="abas", value="dados", children=[
            # ------------------------------------------------------------------
            # ABA 1: VISUALIZAÇÃO DOS DADOS
            # ------------------------------------------------------------------
            dcc.Tab(label="1. Visualização dos Dados", value="dados", style=STYLE_TAB, selected_style=STYLE_TAB_SEL, children=[
                html.Div([
                    html.Div([dcc.Graph(figure=fig_distribuicao_y())], style=CARD),
                    html.Div([dcc.Graph(figure=fig_perfil_vitima_agressor())], style=CARD),
                    html.Div([
                        html.Label("Explorar violência por fator de risco / proteção:",
                                   style={"fontWeight": "700", "fontSize": "14px", "color": "#1e293b", "display": "block", "marginBottom": "8px"}),
                        dcc.Dropdown(
                            id="drop-fator",
                            value="problema_alcool_drogas_agressor",
                            clearable=False,
                            options=[
                                {"label": "Problema com álcool ou drogas (agressor)", "value": "problema_alcool_drogas_agressor"},
                                {"label": "Problema com álcool ou drogas (vítima)", "value": "problema_alcool_drogas_vitima"},
                                {"label": "Interação com familiares (agressor)", "value": "interacao_familiar_agressor"},
                                {"label": "Interação com familiares (vítima)", "value": "interacao_familiar_vitima"},
                                {"label": "Participação em clube/associação (agressor)", "value": "participacao_clube_agressor"},
                                {"label": "Participação em clube/associação (vítima)", "value": "participacao_clube_vitima"},
                                {"label": "Emprego em tempo integral (vítima)", "value": "emprego_integral_vitima"},
                                {"label": "Emprego em tempo integral (agressor)", "value": "emprego_integral_agressor"},
                            ],
                            style={"maxWidth": "460px", "marginBottom": "12px"},
                        ),
                        dcc.Graph(id="graf-fator"),
                    ], style=CARD),
                ], style={"paddingTop": "16px"})
            ]),

            # ------------------------------------------------------------------
            # ABA 2: COMPARAÇÃO DOS MODELOS
            # ------------------------------------------------------------------
            dcc.Tab(label="2. Comparação dos Modelos", value="comparacao", style=STYLE_TAB, selected_style=STYLE_TAB_SEL, children=[
                html.Div([
                    html.Div([
                        html.Div([dcc.Graph(figure=fig_comparacao_loglik())], style={**CARD, "flex": "1 1 480px", "marginBottom": "0"}),
                        html.Div([dcc.Graph(figure=fig_comparacao_aic_bic())], style={**CARD, "flex": "1 1 480px", "marginBottom": "0"}),
                    ], style={"display": "flex", "flexWrap": "wrap", "gap": "16px", "marginBottom": "18px"}),

                    html.Div([
                        html.H3("Resumo Comparativo dos 4 Modelos (Variáveis Significativas p < 0,05)",
                                style={"margin": "0 0 12px 0", "fontSize": "16px", "color": "#0f172a"}),
                        dash_table.DataTable(
                            data=TABELA_MODELOS,
                            columns=[{"name": c, "id": c} for c in TABELA_MODELOS[0].keys()],
                            style_table={"overflowX": "auto"},
                            style_header={"backgroundColor": "#f1f5f9", "fontWeight": "700", "color": "#0f172a", "border": "1px solid #e2e8f0"},
                            style_cell={"padding": "10px 12px", "fontSize": "13.5px", "textAlign": "left", "border": "1px solid #e2e8f0"},
                            style_data_conditional=[
                                {"if": {"filter_query": '{Modelo} = "ZINB"'}, "backgroundColor": "#f0fdfa", "fontWeight": "700"}
                            ],
                        ),
                    ], style=CARD),

                    html.Div([
                        html.H3("Testes Estatísticos de Diagnóstico e Seleção",
                                style={"margin": "0 0 12px 0", "fontSize": "16px", "color": "#0f172a"}),
                        dash_table.DataTable(
                            data=TABELA_TESTES,
                            columns=[{"name": c, "id": c} for c in TABELA_TESTES[0].keys()],
                            style_table={"overflowX": "auto"},
                            style_header={"backgroundColor": "#f1f5f9", "fontWeight": "700", "color": "#0f172a", "border": "1px solid #e2e8f0"},
                            style_cell={"padding": "9px 12px", "fontSize": "13px", "textAlign": "left", "border": "1px solid #e2e8f0"},
                        ),
                    ], style=CARD),
                ], style={"paddingTop": "16px"})
            ]),

            # ------------------------------------------------------------------
            # ABA 3: SAÍDAS DAS REGRESSÕES
            # ------------------------------------------------------------------
            dcc.Tab(label="3. Saídas das Regressões", value="regressoes", style=STYLE_TAB, selected_style=STYLE_TAB_SEL, children=[
                html.Div([
                    html.Div([
                        html.Label("Selecione o modelo para visualizar os coeficientes e a saída da regressão:",
                                   style={"fontWeight": "700", "fontSize": "14px", "color": "#1e293b", "display": "block", "marginBottom": "8px"}),
                        dcc.Dropdown(
                            id="drop-modelo",
                            value="ZINB",
                            clearable=False,
                            options=[{"label": MODELOS[k]["titulo"], "value": k} for k in ["Poisson", "ZIP", "BNeg", "ZINB"]],
                            style={"maxWidth": "560px"},
                        ),
                    ], style=CARD),

                    html.Div([dcc.Graph(id="graf-coefs")], style=CARD),

                    html.Div([
                        html.H3(id="titulo-tabela-reg", style={"margin": "0 0 12px 0", "fontSize": "16px", "color": "#0f172a"}),
                        html.Div(id="tabela-reg"),
                    ], style=CARD),

                    html.Div([
                        html.Details([
                            html.Summary("Ver saída completa do statsmodels (.summary())",
                                         style={"cursor": "pointer", "fontWeight": "700", "fontSize": "14px", "color": "#0f766e"}),
                            html.Pre(id="summary-reg", style={
                                "marginTop": "12px",
                                "padding": "14px",
                                "backgroundColor": "#0f172a",
                                "color": "#e2e8f0",
                                "borderRadius": "8px",
                                "fontSize": "12px",
                                "overflowX": "auto",
                            }),
                        ], open=True),
                    ], style=CARD),
                ], style={"paddingTop": "16px"})
            ]),
        ]),
    ], style={"maxWidth": "1180px", "margin": "0 auto", "padding": "0 20px 40px 20px"}),
], style={"backgroundColor": "#f8fafc", "minHeight": "100vh", "fontFamily": "Inter, Segoe UI, Arial, sans-serif"})


# ==============================================================================
# 4. CALLBACKS (APENAS 2 — SIMPLES E RÁPIDOS)
# ==============================================================================
@app.callback(Output("graf-fator", "figure"), Input("drop-fator", "value"))
def atualizar_fator(coluna):
    grupos = (
        df.groupby(coluna)["indice_violencia"]
        .agg(
            entrevistas="size",
            positivos=lambda s: s.gt(0).sum(),
            media_pos=lambda s: s[s.gt(0)].mean(),
        )
        .reindex([0, 1])
    )
    grupos["prop_pos"] = 100 * grupos["positivos"] / grupos["entrevistas"]

    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=("% de Entrevistas com Violência (Y > 0)", "Média de Episódios entre os Positivos"),
    )
    nomes = ["Não (0)", "Sim (1)"]
    cores = ["#64748b", "#0f766e"]

    fig.add_trace(
        go.Bar(
            x=nomes, y=grupos["prop_pos"], marker_color=cores,
            text=[f"{v:.1f}%" for v in grupos["prop_pos"]], textposition="outside",
            showlegend=False,
        ),
        row=1, col=1,
    )
    fig.add_trace(
        go.Bar(
            x=nomes, y=grupos["media_pos"], marker_color=cores,
            text=[f"{v:.2f}" for v in grupos["media_pos"]], textposition="outside",
            showlegend=False,
        ),
        row=1, col=2,
    )
    fig.update_yaxes(title_text="% dentro do grupo", range=[0, max(grupos["prop_pos"]) * 1.25], row=1, col=1)
    fig.update_yaxes(title_text="Média de episódios", range=[0, max(grupos["media_pos"]) * 1.25], row=1, col=2)
    fig.update_layout(template="plotly_white", height=340, margin=dict(t=45, b=35, l=50, r=20))
    return fig


@app.callback(
    Output("graf-coefs", "figure"),
    Output("titulo-tabela-reg", "children"),
    Output("tabela-reg", "children"),
    Output("summary-reg", "children"),
    Input("drop-modelo", "value"),
)
def atualizar_regressao(chave_modelo):
    info = MODELOS[chave_modelo]
    res = info["res"]
    df_coef = tabela_coeficientes(res)

    # Gráfico de coeficientes (exclui interceptos e alpha para focar nos preditores)
    df_plot = df_coef[~df_coef["chave"].isin(["Intercept", "const", "inflate_const", "alpha"])].copy()
    df_plot = df_plot.iloc[::-1]

    cores_pts = [
        "#dc2626" if (c > 0 and comp == "Contagem") else ("#0284c7" if comp == "Inflação (Logit)" else "#0f766e")
        for c, comp in zip(df_plot["Coef."], df_plot["Componente"])
    ]

    fig = go.Figure()
    fig.add_vline(x=0, line_dash="dash", line_color="#94a3b8", line_width=1.5)
    fig.add_trace(go.Scatter(
        x=df_plot["Coef."],
        y=df_plot["Variável"],
        mode="markers+text",
        text=[f" {c:+.3f}" for c in df_plot["Coef."]],
        textposition="top center",
        marker=dict(size=11, color=cores_pts),
        error_x=dict(
            type="data",
            symmetric=False,
            array=(df_plot["hi"] - df_plot["Coef."]).values,
            arrayminus=(df_plot["Coef."] - df_plot["lo"]).values,
            color="#475569",
            thickness=2,
        ),
        hovertemplate="%{y}<br>Coeficiente: %{x:.4f}<extra></extra>",
        showlegend=False,
    ))
    fig.update_layout(
        template="plotly_white",
        title=f"Coeficientes Estimados com IC 95% — {info['titulo']}",
        xaxis_title="Coeficiente estimado (escala log / logit)",
        yaxis_title="",
        height=max(300, 58 * len(df_plot) + 120),
        margin=dict(t=55, b=45, l=260, r=35),
    )

    cols_exibir = ["Variável", "Componente", "Coef.", "Erro-Padrão", "z", "p-valor", "IC 95%", "exp(Coef.)"]
    tabela = dash_table.DataTable(
        data=df_coef[cols_exibir].to_dict("records"),
        columns=[{"name": c, "id": c} for c in cols_exibir],
        style_table={"overflowX": "auto"},
        style_header={"backgroundColor": "#f1f5f9", "fontWeight": "700", "color": "#0f172a", "border": "1px solid #e2e8f0"},
        style_cell={"padding": "9px 11px", "fontSize": "13px", "textAlign": "left", "border": "1px solid #e2e8f0"},
        style_data_conditional=[
            {"if": {"filter_query": '{Componente} = "Inflação (Logit)"'}, "backgroundColor": "#f0f9ff"},
            {"if": {"filter_query": '{Componente} = "Dispersão"'}, "backgroundColor": "#fffbeb", "fontWeight": "600"},
        ],
    )

    titulo = f"Tabela de Parâmetros — {info['titulo']} (LL = {fmt_br(res.llf)} | AIC = {fmt_br(res.aic)} | BIC = {fmt_br(res.bic)})"
    return fig, titulo, tabela, str(res.summary())


if __name__ == "__main__":
    app.run(debug=False, host="127.0.0.1", port=8050)
