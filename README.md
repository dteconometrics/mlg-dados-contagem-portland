# Modelos Lineares Generalizados (MLG) para Dados de Contagem e Inflação de Zeros

### Estudo Empírico sobre Violência Doméstica em Portland (Poisson, NB2, ZIP e ZINB)

Este repositório apresenta um projeto completo de **Modelagem Estatística para Dados de Contagem** em Python, percorrendo toda a jornada metodológica — da família exponencial e das distribuições de probabilidade às funções de log-verossimilhança ($LL$), seleção de variáveis estatisticamente significativas ($p < 0{,}05$), testes formais de diagnóstico e visualização interativa via **Plotly Dash**.

---

## Contexto e Base de Dados

- **Artigo de Referência:** Famoye, F., & Singh, K. P. (2006). *Zero-Inflated Generalized Poisson Regression Model with an Application to Domestic Violence Data*. Journal of Data Science, 4(1), 117–130.
- **Fonte dos Microdados:** *Portland (Oregon) Domestic Violence Experiment, 1996–1997* — ICPSR Study 3353, Part 12 (*Wave 2 Victim Interview Data*).
- **Amostra:** $n = 214$ entrevistas completas da segunda onda de acompanhamento.
- **Variável Dependente (`indice_violencia`):** soma das frequências de 10 comportamentos de violência severa (**W2Q53 a W2Q62**).
  - **Excesso de Zeros:** $142$ entrevistas com contagem zero ($66{,}36\%$) e $72$ com contagem positiva ($33{,}64\%$, média positiva de $12{,}50$ e máximo de $65$).
  - **Superdispersão Severa:** média global $\bar{y} = 4{,}21$ vs. variância amostral $s^2 = 112{,}39$ (**razão variância/média $= 26{,}72\times$**).

---

## Comparação dos 4 Modelos (Apenas Preditores Significativos $p < 0{,}05$)

| Modelo | Especificação ($p < 0{,}05$) | Log-Likelihood ($LL$) | AIC | BIC | Superdispersão ($\phi = \texttt{alpha}$) |
|:---|:---|---:|---:|---:|---:|
| **1. Poisson** | 10 variáveis na contagem | $-1.377{,}40$ | $2.776{,}79$ | $2.813{,}82$ | — |
| **2. ZIP** | 8 vars em $X$ + `Fam_b` em $W$ | $-638{,}09$ | $1.298{,}18$ | $1.335{,}20$ | — |
| **3. Binomial Negativo (NB2)** | `Drug_b` na contagem | $-379{,}40$ | $764{,}79$ | **$774{,}89$** | $8{,}227$ ($p < 0{,}001$) |
| **4. ZINB (Vencedor)** | 4 vars em $X$ + `Fam_b` em $W$ | **$-370{,}69$** | **$757{,}37$** | $784{,}30$ | $1{,}958$ ($p = 0{,}006$) |

### Testes Formais de Diagnóstico e Seleção

- **Cameron & Trivedi (1990) — Superdispersão no Poisson:** $t = 4{,}1337$ ($p = 0{,}0001$) $\implies$ rejeita equidispersão.
- **Teste de Vuong (Poisson vs. ZIP):** $z = 6{,}249$ ($p < 0{,}0001$) $\implies$ confirma inflação de zeros.
- **Teste de Vuong (BNeg vs. ZINB):** $z = 2{,}223$ ($p = 0{,}0131$) $\implies$ confirma inflação de zeros mesmo controlando superdispersão.
- **Teste de Razão de Verossimilhança (LR):**
  - Poisson vs. BNeg: $\chi^2 = 1.996{,}00$ ($p < 0{,}0001$)
  - ZIP vs. ZINB: $\chi^2 = 534{,}80$ ($p < 0{,}0001$)
  - BNeg vs. ZINB: $\chi^2 = 17{,}42$ ($p < 0{,}0001$)

### Principais Achados Empíricos (Modelo ZINB)

- **Componente de Inflação de Zeros (Logit — $W$):** a **interação familiar do agressor** (`interacao_familiar_agressor`, $\hat{\delta}_1 = +0{,}873, \, p = 0{,}044$) aumenta significativamente a probabilidade de zero estrutural.
- **Componente de Contagem (Binomial Negativa — $X$):**
  - **Problema com álcool/drogas do agressor:** principal fator de risco ($\hat{\beta}_4 = +0{,}953, \, p = 0{,}004$), multiplicando a taxa esperada de episódios por **$2{,}59\times$**.
  - **Escolaridade da vítima** ($\hat{\beta}_1 = -0{,}670, \, p = 0{,}003$) e **participação do agressor em clubes/associações** ($\hat{\beta}_3 = -1{,}148, \, p = 0{,}027$): associam-se à redução expressiva da frequência de episódios.
  - **Participação da vítima em clubes/associações** ($\hat{\beta}_2 = +1{,}117, \, p = 0{,}017$): resultado consistente com **Famoye & Singh (2006)**.

---

## Estrutura do Repositório

- `dados_de_contagem.ipynb` — **Notebook Principal**: introdução, fundamentos de MLG, análise exploratória, estimação dos 4 modelos ($p < 0{,}05$), testes de Vuong/LR, comparação dos Log-Likelihoods e conclusão.
- `dados_de_contagem.pdf` — **Relatório em PDF** exportado diretamente do notebook executado.
- `projeto_contagem.py` — **Script Python completo** (células `#%%`) com todas as etapas do estudo.
- `dashboard.py` — **Dashboard Interativo (Plotly Dash)** com 3 abas: *Visualização dos Dados*, *Comparação dos Modelos* e *Saídas das Regressões*.
- `apresentacao.qmd` & `apresentacao.html` — **Apresentação Executiva (Quarto RevealJS)** em HTML.
- `metodologia_modelos_contagem_favero.pdf` — **Resumo metodológico** com as equações dos 4 modelos.
- `requirements.txt` — Dependências Python do projeto.

---

## Como Executar Localmente

```bash
# 1. Instalar dependências
pip install -r requirements.txt

# 2. Executar o Dashboard Interativo (acessar em http://127.0.0.1:8050)
python dashboard.py

# 3. Abrir o Notebook Jupyter
jupyter notebook dados_de_contagem.ipynb
```
