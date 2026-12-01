#%% Pacotes 

import pandas as pd # manipulação de dados em formato de dataframe
import numpy as np # operações matemáticas
import seaborn as sns # visualização gráfica
import matplotlib.pyplot as plt # visualização gráfica
from matplotlib.ticker import PercentFormatter
from math import exp, factorial # funções matemáticas 'exp' e 'factorial'
from scipy.interpolate import interp1d # suavização de curvas teóricas
from scipy import stats # estatística chi2 e distribuições
from scipy.special import expit, gammaln, log_expit
from scipy.optimize import minimize
import statsmodels.api as sm # estimação de modelos
import statsmodels.formula.api as smf
from statsmodels.discrete.count_model import ZeroInflatedNegativeBinomialP, ZeroInflatedPoisson
# pacote acima para a estimação dos modelos ZINB e ZIP, respectivamente
from statsmodels.discrete.discrete_model import NegativeBinomial, Poisson
# pacote anterior para a realização do teste de Vuong
from statsmodels.iolib.summary2 import summary_col # comparação entre modelos
from pathlib import Path
import warnings

warnings.filterwarnings('ignore')


# %% Carregar a base preparada por crimes.py (Estudo de Portland - Famoye & Singh, 2006)

pasta = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
arquivo = pasta / "amostra_portland.csv"
df = pd.read_csv(arquivo)

df.head()

nomes_pt = {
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

df_final = df.rename(columns=nomes_pt, errors="raise")
df_final = df_final.drop(columns=["id_caso"])


# %% Dicionário das variáveis de df_final
# Cada linha representa uma entrevista da segunda onda do estudo de Portland (ICPSR 3353, Parte 12).
# Os sufixos _vitima e _agressor identificam a pessoa descrita na entrevista.
#
# indice_violencia: Índice de violência. Soma das frequências relatadas nas questões W2Q53 a W2Q62.
#          Zero indica que todos os dez itens tiveram frequência zero.
#
# escolaridade_vitima: Escolaridade da vítima (W2Q1).
# escolaridade_agressor: Escolaridade do agressor (W2Q4).
#          1 = ensino médio incompleto ou menos, 2 = ensino médio completo ou GED
#          (certificado de equivalência nos EUA), 3 = ensino superior iniciado ou mais.
#
# emprego_integral_vitima: A vítima trabalha em tempo integral (W2Q2).
# emprego_integral_agressor: O agressor trabalha em tempo integral (W2Q5).
#          1 = tempo integral, 0 = tempo parcial ou sem emprego.
#
# faixa_renda_vitima: Faixa de renda da vítima (W2Q3).
# faixa_renda_agressor: Faixa de renda do agressor (W2Q6).
#          Faixas em dólares dos EUA: 1 = 0 a 5.000, 2 = 5.001 a 10.000,
#          3 = 10.001 a 20.000, 4 = 20.001 a 30.000, 5 = acima de 30.000.
#
# Nos seis indicadores abaixo, 1 = sim e 0 = não.
# interacao_familiar_vitima: A vítima interage com familiares (W2Q13).
# interacao_familiar_agressor: O agressor interage com familiares (W2Q12).
# participacao_clube_vitima: A vítima participa ativamente de um clube (W2Q15).
# participacao_clube_agressor: O agressor participa ativamente de um clube (W2Q14).
# problema_alcool_drogas_vitima: A vítima relata ter problema com drogas ou álcool (W2Q21).
# problema_alcool_drogas_agressor: A vítima relata que o agressor tem problema com drogas ou álcool (W2Q18).


# %% Distribuição do índice de violência

y = df_final["indice_violencia"]
positivos = y[y > 0]

resumo_y = pd.Series({
    "Entrevistas": len(y),
    "Índice igual a zero": y.eq(0).sum(),
    "Percentual de zeros": 100 * y.eq(0).mean(),
    "Índice positivo": len(positivos),
    "Média": y.mean(),
    "Mediana": y.median(),
    "Percentil 75": y.quantile(0.75),
    "Máximo": y.max(),
    "Variância amostral": y.var(),
    "Variância / média": y.var() / y.mean(),
    "Média entre os positivos": positivos.mean()
})

print(resumo_y.round(2))


# %% Gráficos da variável resposta

fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))

# Painel 1: quantas entrevistas têm índice zero ou positivo?
barras = ax[0].bar(
    ["Zero", "Positivo"],
    [y.eq(0).sum(), len(positivos)],
    color=["#58697A", "#287C78"]
)
ax[0].bar_label(barras, padding=3)
ax[0].margins(y=0.15)
ax[0].set_title("Entrevistas por resultado do índice")
ax[0].set_ylabel("Número de entrevistas")

# Painel 2: quais valores aparecem entre os índices positivos?
freq_positivos = positivos.value_counts().sort_index()
ax[1].bar(freq_positivos.index, freq_positivos.values, color="#287C78")
ax[1].set_title("Distribuição dos índices positivos")
ax[1].set_xlabel("Índice de violência")
ax[1].set_ylabel("Número de entrevistas")

fig.tight_layout()
plt.show()


# %% Percentuais dos indicadores binários

indicadores = {
    "Trabalho em tempo integral": "emprego_integral",
    "Interação com familiares": "interacao_familiar",
    "Participação em clube": "participacao_clube",
    "Problema com drogas ou álcool": "problema_alcool_drogas"
}

perfil = pd.DataFrame({
    nome: {
        "Vítima (%)": 100 * df_final[f"{prefixo}_vitima"].mean(),
        "Agressor (%)": 100 * df_final[f"{prefixo}_agressor"].mean()
    }
    for nome, prefixo in indicadores.items()
}).T

print(perfil.round(1))


# %% Distribuição das categorias de escolaridade e renda

for prefixo, titulo in [("escolaridade", "Escolaridade"), ("faixa_renda", "Faixa de renda")]:
    tabela = pd.DataFrame({
        "Vítima (%)": df_final[f"{prefixo}_vitima"].value_counts(normalize=True) * 100,
        "Agressor (%)": df_final[f"{prefixo}_agressor"].value_counts(normalize=True) * 100
    }).sort_index()

    tabela.index.name = "Categoria"
    print(f"\n{titulo}")
    print(tabela.round(1))


#%% 1. Calcular a proporção de entrevistas cujo índice alcança cada valor k
y = df_final["indice_violencia"]
limiares = np.arange(0, y.max() + 1)
proporcao_acumulada = [y.ge(k).mean() for k in limiares]

#%% 2. Resumir o índice por relato de problema com drogas ou álcool do agressor
# problema_alcool_drogas_agressor: 0 = não | 1 = sim
grupos = (
    df_final.groupby("problema_alcool_drogas_agressor")["indice_violencia"]
      .agg(
          entrevistas="size",
          positivos=lambda s: s.gt(0).sum(),
          media_positiva=lambda s: s[s.gt(0)].mean()
      )
      .reindex([0, 1])
)

grupos["proporcao_positiva"] = grupos["positivos"] / grupos["entrevistas"]

#%% 3. Montar a figura exploratória
fig, (ax1, ax2, ax3) = plt.subplots(
    1, 3, figsize=(15, 4.5), layout="constrained"
)

cores = ["#516477", "#177773"]
nomes = ["Não", "Sim"]
pergunta = "Problema com drogas ou álcool do agressor"

# Gráfico 1 — Qual percentual da amostra tem indice_violencia >= k?
ax1.step(limiares, proporcao_acumulada, where="post",
         color=cores[1], linewidth=2)

ax1.set_title("Quanto da amostra atinge cada limiar?")
ax1.set_xlabel("Limiar k do índice de violência")
ax1.set_ylabel("Entrevistas com índice ≥ k")
ax1.yaxis.set_major_formatter(PercentFormatter(xmax=1))

# Gráfico 2 — Em cada grupo, qual percentual tem indice_violencia > 0?
proporcoes = grupos["proporcao_positiva"]
barras2 = ax2.bar(nomes, proporcoes, color=cores, width=0.55)

ax2.set_title("Entrevistas com índice positivo")
ax2.set_xlabel(pergunta)
ax2.set_ylabel("Percentual dentro do grupo")
ax2.yaxis.set_major_formatter(PercentFormatter(xmax=1))
ax2.bar_label(
    barras2,
    labels=[f"{p:.1%}".replace(".", ",") for p in proporcoes],
    padding=4
)
ax2.margins(y=0.20)

# Gráfico 3 — Entre as entrevistas positivas, qual é o índice médio?
medias = grupos["media_positiva"]
barras3 = ax3.bar(nomes, medias, color=cores, width=0.55)

ax3.set_title("Média do índice entre os positivos")
ax3.set_xlabel(pergunta)
ax3.set_ylabel("Índice médio de violência")
ax3.bar_label(
    barras3,
    labels=[f"{m:.2f}".replace(".", ",") for m in medias],
    padding=4
)
ax3.margins(y=0.20)

for ax in (ax1, ax2, ax3):
    ax.spines[["top", "right"]].set_visible(False)

plt.show()


#%% Tabela de frequências da variável dependente 'indice_violencia'

contagem = df_final['indice_violencia'].value_counts(dropna=False)
percent = (df_final['indice_violencia'].value_counts(dropna=False, normalize=True)*100).round(2)
table = pd.concat([contagem, percent], axis=1, keys=['contagem', '%'], sort=True)
print(table)


#%% Visualização da tabela 

table_plot = table.reset_index(level=0).rename(columns={'index': 'n', 'indice_violencia': 'n'})

try:
    from tabulate import tabulate
    tabela = tabulate(table_plot, headers='keys', tablefmt='grid', numalign='center')
    plt.figure(figsize=(8, 3))
    plt.text(0.1, 0.1, tabela, {'family': 'monospace', 'size': 12})
    plt.axis('off')
    plt.show()
except ImportError:
    print(table_plot.to_string(index=False))


#%% Histograma da variável dependente 'indice_violencia'

with sns.axes_style("whitegrid"):
    plt.figure(figsize=(15, 10))
    sns.histplot(data=df_final, x='indice_violencia', bins=20,
                 color='dodgerblue', edgecolor='white', kde=False)
    plt.xlabel('Quantidade do Índice de Violência', fontsize=20)
    plt.ylabel('Contagem', fontsize=20)
    plt.xticks(fontsize=14)
    plt.yticks(fontsize=14)
    plt.show()


#%% Diagnóstico preliminar (Equidispersão vs. Superdispersão)

diag_prelim = pd.DataFrame({
    'Média': [df_final.indice_violencia.mean()],
    'Variância': [df_final.indice_violencia.var()],
    'Razão Variância/Média': [df_final.indice_violencia.var() / df_final.indice_violencia.mean()]
})
print(diag_prelim.round(2))


#%% [POISSON]:
##############################################################################
#                         A DISTRIBUIÇÃO DE POISSON                          #
##############################################################################

# Função da distribuição de Poisson para determinados valores de lambda
def poisson_pmf(lmbda, m):
    return ((exp(-lmbda)) * (lmbda ** m)) / factorial(m)

m_seq = np.arange(0, 21)

lmbda_1 = [poisson_pmf(1, item) for item in m_seq]
lmbda_2 = [poisson_pmf(2, item) for item in m_seq]
lmbda_4 = [poisson_pmf(4, item) for item in m_seq]

df_poisson = pd.DataFrame({
    'm': m_seq,
    'lambda_1': lmbda_1,
    'lambda_2': lmbda_2,
    'lambda_4': lmbda_4
})

def smooth_line_plot(x, y):
    x_new = np.linspace(x.min(), x.max(), 500)
    f = interp1d(x, y, kind='quadratic')
    y_smooth = f(x_new)
    return x_new, y_smooth

x_new, lambda_1 = smooth_line_plot(df_poisson.m, df_poisson.lambda_1)
x_new, lambda_2 = smooth_line_plot(df_poisson.m, df_poisson.lambda_2)
x_new, lambda_4 = smooth_line_plot(df_poisson.m, df_poisson.lambda_4)

plt.figure(figsize=(15, 10))
plt.plot(x_new, lambda_1, linewidth=5, color='#404688FF')
plt.plot(x_new, lambda_2, linewidth=5, color='#2C728EFF')
plt.plot(x_new, lambda_4, linewidth=5, color='#20A486FF')
plt.xlabel('m', fontsize=20, style='italic')
plt.ylabel('Probabilidades', fontsize=20)
plt.xticks(fontsize=14)
plt.yticks(fontsize=14)
plt.legend([r'$\lambda$ = 1', r'$\lambda$ = 2', r'$\lambda$ = 4'], fontsize=24)
plt.title('Distribuição Teórica de Poisson para Diferentes Valores de $\lambda$', fontsize=22)
plt.show()


#%% Modelo Poisson (Completo - 12 variáveis) e Seleção de Variáveis Significativas (p < 0.05)

preditores_completos = df_final.columns.drop(["indice_violencia"], errors="ignore")
formula_completa = "indice_violencia ~ " + " + ".join(preditores_completos)

modelo_poisson_completo = sm.Poisson.from_formula(formula_completa, data=df_final).fit()
print("=== MODELO POISSON COMPLETO (12 VARIÁVEIS) ===")
print(modelo_poisson_completo.summary())

# Filtrando apenas as variáveis estatisticamente significativas (p < 0.05) começando pelo Poisson:
# saem 'emprego_integral_agressor' (p = 0.717) e 'interacao_familiar_vitima' (p = 0.336)
preditores = [v for v in preditores_completos if modelo_poisson_completo.pvalues[v] < 0.05]
nao_significativas_poisson = [v for v in preditores_completos if modelo_poisson_completo.pvalues[v] >= 0.05]
print("\nVariáveis removidas por p >= 0.05 no Poisson:", nao_significativas_poisson)
print("Variáveis mantidas (10 preditores com p < 0.05):", preditores)

formula = "indice_violencia ~ " + " + ".join(preditores)

modelo_poisson = sm.Poisson.from_formula(formula, data=df_final).fit()
print("\n=== MODELO POISSON REDUZIDO (APENAS p < 0.05 - 10 VARIÁVEIS) ===")
print(modelo_poisson.summary())


#%% Teste de Superdispersão de Cameron e Trivedi (1990)

try:
    from statstests.tests import overdisp
    overdisp(modelo_poisson, df_final)
except ImportError:
    y_obs = df_final["indice_violencia"].to_numpy(dtype=float)
    y_hat = modelo_poisson.predict().to_numpy(dtype=float)
    y_star = (((y_obs - y_hat) ** 2) - y_obs) / y_hat
    modelo_aux = sm.OLS(y_star, y_hat).fit()
    print("Estimating model...: Cameron-Trivedi Overdispersion Test")
    print(modelo_aux.summary())
    p_val_ct = modelo_aux.pvalues[0]
    print(f"\nResultado: t = {modelo_aux.tvalues[0]:.3f} | p-value = {p_val_ct:.4f}")
    if p_val_ct <= 0.05:
        print("H1: Superdispersão detectada ao nível de 95% de confiança.")


#%% [BINOMIAL NEGATIVA]:
##############################################################################
#                     A DISTRIBUIÇÃO BINOMIAL NEGATIVA                       #
##############################################################################

# Estabelecendo uma função da distribuição binomial negativa (Poisson-Gama) para
# determinados valores de theta e delta
# theta: parâmetro de forma da distribuição Poisson-Gama (binomial negativa)
# delta: parâmetro de taxa de decaimento da distribuição Poisson-Gama

def bneg(theta, delta, m):
    return ((delta ** theta) * (m ** (theta - 1)) * (exp(-m * delta))) / factorial(theta - 1)

# [Binomial Negativa 1]: Plotagem das funções estabelecidas para diferentes valores de
# theta e delta

m = np.arange(0, 21)

bneg_theta2_delta2_raw = [bneg(2, 2, item) for item in m]
bneg_theta3_delta1_raw = [bneg(3, 1, item) for item in m]
bneg_theta3_delta05_raw = [bneg(3, 0.5, item) for item in m]

# Criando um dataframe com m variando de 0 a 20 e diferentes valores de theta e delta
df_bneg = pd.DataFrame({
    'm': m,
    'bneg_theta2_delta2': bneg_theta2_delta2_raw,
    'bneg_theta3_delta1': bneg_theta3_delta1_raw,
    'bneg_theta3_delta05': bneg_theta3_delta05_raw
})

x_new, bneg_theta2_delta2 = smooth_line_plot(df_bneg.m, df_bneg.bneg_theta2_delta2)
x_new, bneg_theta3_delta1 = smooth_line_plot(df_bneg.m, df_bneg.bneg_theta3_delta1)
x_new, bneg_theta3_delta05 = smooth_line_plot(df_bneg.m, df_bneg.bneg_theta3_delta05)

plt.figure(figsize=(15, 10))
plt.plot(x_new, bneg_theta2_delta2, linewidth=5, color='#440154FF')
plt.plot(x_new, bneg_theta3_delta1, linewidth=5, color='#22A884FF')
plt.plot(x_new, bneg_theta3_delta05, linewidth=5, color='#FDE725FF')
plt.xlabel('m', fontsize=20, style='italic')
plt.ylabel('Probabilidades', fontsize=20)
plt.xticks(fontsize=14)
plt.yticks(fontsize=14)
plt.legend([r'$\theta$ = 2 e $\delta$ = 2',
            r'$\theta$ = 3 e $\delta$ = 1',
            r'$\theta$ = 3 e $\delta$ = 0.5'],
           fontsize=24)
plt.title('Distribuição Poisson-Gama (Binomial Negativa) para Diferentes $\\theta$ e $\\delta$', fontsize=22)
plt.show()


#%% Modelo binomial negativo (NB2) — Completo vs. Apenas Variáveis Significativas (p < 0.05)

modelo_bneg_completo = sm.NegativeBinomial.from_formula(formula_completa, data=df_final).fit(maxiter=300, disp=False)
print("=== MODELO BINOMIAL NEGATIVO COMPLETO (12 VARIÁVEIS) ===")
print(modelo_bneg_completo.summary())

# Na BNeg com as 10 variáveis significativas do Poisson:
modelo_bneg_10 = sm.NegativeBinomial.from_formula(formula, data=df_final).fit(maxiter=300, disp=False)
print("\n=== MODELO BINOMIAL NEGATIVO (COM AS 10 VARIÁVEIS DO POISSON) ===")
print(modelo_bneg_10.summary())

# Seleção Backward na Binomial Negativa mantendo apenas p < 0.05:
# Note que na BNeg sem inflação de zeros, o alpha alto (7.18 a 8.23) infla os erros-padrão;
# A 10% (p < 0.10) permanecem 4 variáveis: escolaridade_vitima, participacao_clube_vitima,
# participacao_clube_agressor e problema_alcool_drogas_agressor (AIC = 763.97).
# A 5% estrito (p < 0.05), permanece apenas problema_alcool_drogas_agressor (p = 0.014, AIC = 764.79).
formula_bneg_sig10 = (
    "indice_violencia ~ escolaridade_vitima + participacao_clube_vitima "
    "+ participacao_clube_agressor + problema_alcool_drogas_agressor"
)
modelo_bneg_sig4 = sm.NegativeBinomial.from_formula(formula_bneg_sig10, data=df_final).fit(maxiter=300, disp=False)
print("\n=== MODELO BINOMIAL NEGATIVO REDUZIDO (4 VARIÁVEIS SIGNIFICATIVAS: Edu_v, Club_v, Club_b, Drug_b) ===")
print(modelo_bneg_sig4.summary())

formula_bneg_sig5 = "indice_violencia ~ problema_alcool_drogas_agressor"
modelo_bneg = sm.NegativeBinomial.from_formula(formula_bneg_sig5, data=df_final).fit(maxiter=300, disp=False)
print("\n=== MODELO BINOMIAL NEGATIVO ESTRITO (APENAS p < 0.05: Drug_b) ===")
print(modelo_bneg.summary())


#%% Comparando os modelos Poisson e binomial negativo

print(summary_col([modelo_poisson, modelo_bneg], 
            model_names=["Poisson", "BNeg"],
            stars=True,
            info_dict={
                'N': lambda x: "{0:d}".format(int(x.nobs)),
                'Log-lik': lambda x: "{:.2f}".format(x.llf),
                'AIC': lambda x: "{:.2f}".format(x.aic),
                'BIC': lambda x: "{:.2f}".format(x.bic)
            }))


#%% Definição da função para realização do teste de razão de verossimilhança

def lrtest(modelos, gl=1):
    modelo_1 = modelos[0]
    llk_1 = modelo_1.llnull
    llk_2 = modelo_1.llf
    
    if len(modelos) > 1:
        llk_1 = modelo_1.llf
        llk_2 = modelos[1].llf
    LR_statistic = -2 * (llk_1 - llk_2)
    p_val = stats.chi2.sf(LR_statistic, gl)
    
    print("Likelihood Ratio Test:")
    print(f"-2.(LL0-LLm): {round(LR_statistic, 2)}")
    print(f"p-value: {p_val:.4f}")
    print("")
    print("==================Result======================== \n")
    if p_val <= 0.05:
        print("H1: Different models, favoring the one with the highest Log-Likelihood")
    else:
        print("H0: Models with log-likelihoods that are not statistically different at 95% confidence level")

# Teste de razão de verossimilhança para comparar 'modelo_poisson' e 'modelo_bneg'
lrtest([modelo_poisson, modelo_bneg], gl=1)

# Gráfico para a comparação dos LogLiks dos modelos Poisson e binomial negativo
df_llf = pd.DataFrame({
    'modelo': ['Poisson', 'BNeg'],
    'loglik': [modelo_poisson.llf, modelo_bneg.llf]
})

fig, ax = plt.subplots(figsize=(15, 10))
c = ['indigo', 'goldenrod']
ax1 = ax.barh(df_llf.modelo, df_llf.loglik, color=c)
ax.bar_label(ax1, fmt='%.2f', label_type='center', color='white', fontsize=26)
ax.set_ylabel("Modelo Proposto", fontsize=20)
ax.set_xlabel("LogLik", fontsize=20)
ax.tick_params(axis='y', labelsize=20)
ax.tick_params(axis='x', labelsize=20)
plt.show()


#%% Adicionando os fitted values dos modelos estimados
# Quantidade média esperada de índice de violência

df_final['fitted_poisson'] = modelo_poisson.predict()
df_final['fitted_bneg'] = modelo_bneg.predict()

print(df_final[["indice_violencia", "fitted_poisson", "fitted_bneg"]].head())


#%% [ZIP]:
##############################################################################
#        A DISTRIBUIÇÃO ZERO-INFLATED POISSON (ZIP) - PARTE CONCEITUAL       #
##############################################################################

def zip_lambda1_plogit07_fn(m):
    lmbda = 1
    plogit = 0.7
    if m == 0:
        return (plogit) + ((1 - plogit) * exp(-lmbda))
    else:
        return (1 - plogit) * (((exp(-lmbda)) * (lmbda ** m)) / factorial(m))

m = np.arange(0, 21)
zip_raw = [zip_lambda1_plogit07_fn(i) for i in m]
df_zip = pd.DataFrame({'m': m, 'zip_lambda1_plogit07': zip_raw})

x_new, zip_lambda1_plogit07 = smooth_line_plot(df_zip.m, df_zip.zip_lambda1_plogit07)


#%% Seleção da matriz W (exog_infl) via Logit + Stepwise e Estimação do Modelo ZIP

# 1. Escolha das variáveis para a componente de inflação de zeros (W) via Logit + Stepwise
df_logit = df_final.copy()
df_logit["zero_violencia"] = (df_logit["indice_violencia"] == 0).astype(int)
formula_logit = "zero_violencia ~ " + " + ".join(preditores_completos)
modelo_logit_zero = smf.logit(formula_logit, data=df_logit).fit(disp=False)
print("=== LOGIT BINÁRIO PARA ZERO VIOLÊNCIA (P(Y = 0)) ===")
print(modelo_logit_zero.summary())

try:
    from statstests.process import stepwise
    print("\n=== STEPWISE NO LOGIT DE INFLAÇÃO DE ZEROS (W) ===")
    logit_step = stepwise(modelo_logit_zero, pvalue_limit=0.05)
except ImportError:
    pass

# Matriz X (10 preditores significativos do Poisson) e Matrizes W (Apenas Intercepto vs. Stepwise W)
X = pd.DataFrame(modelo_poisson.model.exog, columns=modelo_poisson.model.exog_names)
W_const = np.ones((len(X), 1))  # W0: Apenas intercepto na inflação de zeros
W_step = sm.add_constant(df_final[["interacao_familiar_agressor"]].astype(float))  # W1: Selecionada pelo Stepwise (p = 0.029)

# ZIP com W = apenas intercepto
modelo_zip_const = sm.ZeroInflatedPoisson(
    endog=modelo_poisson.model.endog,
    exog=X,
    exog_infl=W_const,
    inflation="logit"
).fit(method="bfgs", maxiter=500, disp=False)

# ZIP com X = 10 variáveis do Poisson e W = const + interacao_familiar_agressor
modelo_zip_10 = sm.ZeroInflatedPoisson(
    endog=modelo_poisson.model.endog,
    exog=X,
    exog_infl=W_step,
    inflation="logit"
).fit(method="bfgs", maxiter=500, disp=False)

# Filtrando apenas as variáveis com p < 0.05 no próprio ZIP (saem Edu_b com p=0.513 e Emp_v com p=0.178 -> ficam 8 variáveis todas com p < 0.05!)
preditores_sig_zip = [
    "escolaridade_vitima", "faixa_renda_vitima", "faixa_renda_agressor",
    "interacao_familiar_agressor", "participacao_clube_vitima",
    "participacao_clube_agressor", "problema_alcool_drogas_vitima",
    "problema_alcool_drogas_agressor"
]
X_zip_sig = sm.add_constant(df_final[preditores_sig_zip].astype(float))

modelo_zip = sm.ZeroInflatedPoisson(
    endog=modelo_poisson.model.endog,
    exog=X_zip_sig,
    exog_infl=W_step,
    inflation="logit"
).fit(method="bfgs", maxiter=500, disp=False)

print("\n=== MODELO ZIP (W = APENAS INTERCEPTO, X = 10 VARS) ===")
print(modelo_zip_const.summary())
print("\n=== MODELO ZIP REDUZIDO (APENAS p < 0.05 EM X [8 VARS] E EM W [Fam_b]) ===")
print(modelo_zip.summary())
print("Convergiu:", modelo_zip.mle_retvals["converged"])


#%% Teste de Vuong

def vuong_test(m1, m2):
    from scipy.stats import norm    

    if m1.__class__.__name__ == "GLMResultsWrapper":
        glm_family = modelo_poisson.model.family
        X = pd.DataFrame(data=m1.model.exog, columns=m1.model.exog_names)
        y = pd.Series(m1.model.endog, name=m1.model.endog_names)

        if glm_family.__class__.__name__ == "Poisson":
            m1 = Poisson(endog=y, exog=X).fit()
        if glm_family.__class__.__name__ == "NegativeBinomial":
            m1 = NegativeBinomial(endog=y, exog=X, loglike_method='nb2').fit()

    supported_models = [ZeroInflatedPoisson, ZeroInflatedNegativeBinomialP, Poisson, NegativeBinomial]
    
    if type(m1.model) not in supported_models:
        raise ValueError("Model type not supported for first parameter.")
        
    if type(m2.model) not in supported_models:
        raise ValueError("Model type not supported for second parameter.")
    
    m1_y = m1.model.endog
    m2_y = m2.model.endog

    m1_n = len(m1_y)
    m2_n = len(m2_y)

    if m1_n == 0 or m2_n == 0:
        raise ValueError("Could not extract dependent variables from models.")

    if m1_n != m2_n:
        raise ValueError("Models appear to have different numbers of observations.")

    if np.any(m1_y != m2_y):
        raise ValueError("Models appear to have different values on dependent variables.")
        
    m1_linpred = pd.DataFrame(m1.predict(which="prob"))
    m2_linpred = pd.DataFrame(m2.predict(which="prob"))        

    m1_probs = np.repeat(np.nan, m1_n)
    m2_probs = np.repeat(np.nan, m2_n)

    which_col_m1 = [list(m1_linpred.columns).index(x) if x in list(m1_linpred.columns) else None for x in m1_y]    
    which_col_m2 = [list(m2_linpred.columns).index(x) if x in list(m2_linpred.columns) else None for x in m2_y]

    for i, v in enumerate(m1_probs):
        m1_probs[i] = m1_linpred.iloc[i, which_col_m1[i]]

    for i, v in enumerate(m2_probs):
        m2_probs[i] = m2_linpred.iloc[i, which_col_m2[i]]

    lm1p = np.log(m1_probs)
    lm2p = np.log(m2_probs)

    m = lm2p - lm1p

    v = np.sum(m) / (np.std(m) * np.sqrt(len(m)))

    pval = 1 - norm.cdf(v) if v > 0 else norm.cdf(v)

    print("Vuong Non-Nested Hypothesis Test-Statistic (Raw):")
    print(f"Vuong z-statistic: {round(v, 3)}")
    print(f"p-value: {pval:.4f}")
    print("")
    print("==================Result======================== \n")
    if pval <= 0.05:
        print("H1: Indicates inflation of zeros at 95% confidence level")
    else:
        print("H0: Indicates no inflation of zeros at 95% confidence level")
    return float(v), float(pval)

# Teste de Vuong: Poisson vs. ZIP
vuong_test(modelo_poisson, modelo_zip)


#%% Comparando os modelos Poisson e ZIP

print(summary_col([modelo_poisson, modelo_zip], 
            model_names=["Poisson", "ZIP"],
            stars=True,
            info_dict={
                'N': lambda x: "{0:d}".format(int(x.nobs)),
                'Log-lik': lambda x: "{:.2f}".format(x.llf),
                'AIC': lambda x: "{:.2f}".format(x.aic),
                'BIC': lambda x: "{:.2f}".format(x.bic)
            }))

lrtest([modelo_poisson, modelo_zip], gl=1)

# Gráfico para a comparação dos LogLiks dos modelos Poisson, ZIP e BNeg
df_llf = pd.DataFrame({
    'modelo': ['Poisson', 'ZIP', 'BNeg'],
    'loglik': [modelo_poisson.llf, modelo_zip.llf, modelo_bneg.llf]
})

fig, ax = plt.subplots(figsize=(15, 10))
c = ['indigo', 'deeppink', 'goldenrod']
ax1 = ax.barh(df_llf.modelo, df_llf.loglik, color=c)
ax.bar_label(ax1, fmt='%.2f', label_type='center', color='white', fontsize=26)
ax.set_ylabel("Modelo Proposto", fontsize=20)
ax.set_xlabel("LogLik", fontsize=20)
ax.tick_params(axis='y', labelsize=20)
ax.tick_params(axis='x', labelsize=20)
plt.show()


#%% [ZINB]:
##############################################################################
#  A DISTRIBUIÇÃO ZERO-INFLATED BINOMIAL NEGATIVA (ZINB) - PARTE CONCEITUAL  #
##############################################################################

# Exemplo de uma função da distribuição ZI Binomial Negativa, com theta = 2,
# delta = 2, plogit = 0.7 e lambda_bneg = 1
def zinb_theta2_delta2_plogit07_lambda2_fn(m):
    lambda_bneg = 1
    plogit = 0.7
    theta = 2
    delta = 2
    if m == 0:
        return (plogit) + ((1 - plogit) * (((1) / (1 + 1/theta * lambda_bneg)) ** theta))
    else:
        return (1 - plogit) * ((delta ** theta) * (m ** (theta - 1)) * (exp(-m * delta))) / factorial(theta - 1)

m = np.arange(0, 21)
zinb_raw = [zinb_theta2_delta2_plogit07_lambda2_fn(i) for i in m]
df_zinb = pd.DataFrame({'m': m, 'zinb_theta2_delta2_plogit07_lambda2': zinb_raw})

x_new, zinb_theta2_delta2_plogit07_lambda2 = smooth_line_plot(
    df_zinb.m, df_zinb.zinb_theta2_delta2_plogit07_lambda2
)

# Gráfico para comparar as distribuições Poisson, BNeg, ZIP e ZINB
plt.figure(figsize=(15, 10))
plt.plot(x_new, lambda_1, linewidth=3, color='#404688FF')
plt.plot(x_new, lambda_2, linewidth=3, color='#2C728EFF')
plt.plot(x_new, lambda_4, linewidth=3, color='#20A486FF')
plt.plot(x_new, bneg_theta2_delta2, linewidth=3, color='#75D054FF')
plt.plot(x_new, bneg_theta3_delta1, linewidth=3, color='#C7E020FF')
plt.plot(x_new, bneg_theta3_delta05, linewidth=3, color='#FDE725FF')
plt.plot(x_new, zip_lambda1_plogit07, linewidth=5, color="#440154FF")
plt.plot(x_new, zinb_theta2_delta2_plogit07_lambda2, linewidth=7, color="red")
plt.xlabel('m', fontsize=20, style='italic')
plt.ylabel('Probabilidades', fontsize=20)
plt.xticks(fontsize=14)
plt.yticks(fontsize=14)
plt.legend([r'Poisson: $\lambda$ = 1',
            r'Poisson: $\lambda$ = 2',
            r'Poisson: $\lambda$ = 4',
            r'BNeg: $\theta$ = 2 e $\delta$ = 2',
            r'BNeg: $\theta$ = 3 e $\delta$ = 1',
            r'BNeg: $\theta$ = 3 e $\delta$ = 0.5',
            r'ZIP: $\lambda$ = 1 e plogit = 0.7',
            r'ZINB: $\lambda_{bneg}$ = 1, plogit = 0.7, $\theta$ = 2 e $\delta$ = 2'],
           fontsize=20)
plt.title('Comparação Teórica das 4 Distribuições para Dados de Contagem', fontsize=22)
plt.show()


# %% Modelo binomial negativo zero-inflado (ZINB) — Comparando W = Intercepto vs. W = Stepwise (Fam_b)

# 1. ZINB com W = apenas intercepto
modelo_zinb_const = sm.ZeroInflatedNegativeBinomialP(
    endog=modelo_poisson.model.endog,
    exog=X,
    exog_infl=None,       # Apenas intercepto na inflação
    inflation="logit",
    p=2                   # Mesma parametrização NB2 do modelo_bneg
).fit(method="bfgs", maxiter=500, disp=False)

print("=== MODELO ZINB (W = APENAS INTERCEPTO) ===")
print(modelo_zinb_const.summary())

# 2. ZINB com X = 10 vars e W = const + interacao_familiar_agressor (warm-start do modelo_zinb_const)
inicio_zinb_w = np.r_[
    modelo_zinb_const.params.iloc[0],
    0.0,
    modelo_zinb_const.params.iloc[1:]
]
modelo_zinb_10 = sm.ZeroInflatedNegativeBinomialP(
    endog=modelo_poisson.model.endog,
    exog=X,
    exog_infl=W_step,     # W com interacao_familiar_agressor
    inflation="logit",
    p=2
).fit(start_params=inicio_zinb_w, method="bfgs", maxiter=1000, disp=False)

print("\n=== MODELO ZINB COM X = 10 VARS E W = Fam_b ===")
print(modelo_zinb_10.summary())

# 3. ZINB mantendo apenas as variáveis com p < 0.05 na contagem (Edu_v, Club_v, Club_b, Drug_b) e em W (Fam_b):
preditores_sig_zinb = [
    "escolaridade_vitima",
    "participacao_clube_vitima",
    "participacao_clube_agressor",
    "problema_alcool_drogas_agressor"
]
X_zinb_sig = sm.add_constant(df_final[preditores_sig_zinb].astype(float))
W0_const = sm.add_constant(pd.DataFrame(index=df_final.index))
m_zinb_sig_w0 = sm.ZeroInflatedNegativeBinomialP(
    endog=modelo_poisson.model.endog, exog=X_zinb_sig, exog_infl=W0_const, inflation="logit", p=2
).fit(method="bfgs", maxiter=500, disp=False)

inicio_zinb_sig = np.r_[
    m_zinb_sig_w0.params.iloc[0],
    0.0,
    m_zinb_sig_w0.params.iloc[1:]
]
modelo_zinb = sm.ZeroInflatedNegativeBinomialP(
    endog=modelo_poisson.model.endog,
    exog=X_zinb_sig,
    exog_infl=W_step,
    inflation="logit",
    p=2
).fit(start_params=inicio_zinb_sig, method="bfgs", maxiter=1000, disp=False)

print("\n=== MODELO ZINB REDUZIDO (APENAS p < 0.05 EM X [4 VARS] E EM W [Fam_b]) ===")
print(modelo_zinb.summary())
print("Convergiu:", modelo_zinb.mle_retvals["converged"])


#%% Testes e comparações com o modelo ZINB

# Teste de Vuong: BNeg vs. ZINB
vuong_test(modelo_bneg, modelo_zinb)

# Teste de Razão de Verossimilhança: ZIP vs. ZINB (H0: alpha = 0) e BNeg vs. ZINB
print("\n--- LR Test: ZIP vs. ZINB (Testando superdispersão alpha > 0 sob inflação de zeros) ---")
lrtest([modelo_zip, modelo_zinb], gl=1)

print("\n--- LR Test: BNeg vs. ZINB ---")
lrtest([modelo_bneg, modelo_zinb], gl=1)

# Adicionando fitted values de ZIP e ZINB
df_final['fitted_zip'] = modelo_zip.predict()
df_final['fitted_zinb'] = modelo_zinb.predict()

print(summary_col([modelo_poisson, modelo_bneg, modelo_zip, modelo_zinb], 
            model_names=["Poisson", "BNeg (NB2)", "ZIP", "ZINB"],
            stars=True,
            info_dict={
                'N': lambda x: "{0:d}".format(int(x.nobs)),
                'Log-lik': lambda x: "{:.2f}".format(x.llf),
                'AIC': lambda x: "{:.2f}".format(x.aic),
                'BIC': lambda x: "{:.2f}".format(x.bic)
            }))


#%% Gráfico para a comparação dos LogLiks dos modelos Poisson, BNeg, ZIP e ZINB

df_llf = pd.DataFrame({
    'modelo': ['Poisson', 'ZIP', 'BNeg', 'ZINB'],
    'loglik': [modelo_poisson.llf,
               modelo_zip.llf,
               modelo_bneg.llf,
               modelo_zinb.llf]
})

fig, ax = plt.subplots(figsize=(15, 10))
c = ['indigo', 'deeppink', 'goldenrod', 'darkorange']
ax1 = ax.barh(df_llf.modelo, df_llf.loglik, color=c)
ax.bar_label(ax1, fmt='%.2f', label_type='center', color='white', fontsize=26)
ax.set_ylabel("Modelo Proposto", fontsize=20)
ax.set_xlabel("LogLik", fontsize=20)
ax.tick_params(axis='y', labelsize=20)
ax.tick_params(axis='x', labelsize=20)
plt.show()
