from __future__ import annotations

import io
import time
import base64
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest, RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, classification_report)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

st.set_page_config(page_title="Nightwatch | Желі қауіпсіздігі", page_icon="◈", layout="wide")

# Nightwatch интерфейсі: голографиялық стиль, қазақша мәтін және оқуға жеңіл қаріптер.
st.markdown("""
<style>
:root{--ink:#f8efff;--muted:#a995b6;--line:#392941;--panel:#151020;--pink:#ff62c7;--mint:#65f1d0}
html,body,[class*="css"]{font-family:'Source Sans','Segoe UI',Arial,sans-serif}
.stApp{background:radial-gradient(ellipse at 72% 4%,rgba(121,47,132,.24),transparent 32%),radial-gradient(ellipse at 28% 47%,rgba(81,36,120,.15),transparent 36%),#0b0812;color:var(--ink)}
.block-container{padding-top:1.45rem;max-width:1500px}
[data-testid="stSidebar"]{background:linear-gradient(180deg,#100b19,#0c0913);border-right:1px solid #32243b}
[data-testid="stSidebar"] *{color:#d8c8e1}
[data-testid="stMetric"]{background:linear-gradient(135deg,rgba(37,25,48,.96),rgba(20,15,31,.96));border:1px solid #46304f;padding:18px 20px;border-radius:17px;box-shadow:0 10px 28px #0002}
[data-testid="stMetricLabel"]{color:#ad9ab9!important;font-size:.78rem}
[data-testid="stMetricValue"]{color:#fff3ff!important}
[data-testid="stFileUploader"]{background:#151020;border:1px dashed #815092;border-radius:15px;padding:12px}
.stButton>button{background:linear-gradient(100deg,#e452b5,#9360f4);border:0;color:white;border-radius:11px;font-weight:800;padding:.55rem 1.2rem;box-shadow:0 5px 22px #e452b533}
.stButton>button:hover{border:0;color:white;filter:brightness(1.12)}
[data-testid="stDataFrame"]{border:1px solid #382940;border-radius:12px;overflow:hidden}
[data-testid="stAlert"]{border-radius:13px}
hr{border-color:#31243a}
.nw-kicker{color:#b68ac8;font-family:Consolas,monospace;font-size:12px;letter-spacing:1.5px}
.nw-title{font-family:Georgia,'Source Serif',serif;font-size:37px;font-weight:800;letter-spacing:-1.5px;margin:0;color:#fff6ff}
.nw-sub{color:#aa99b4;margin-top:4px;font-size:14px}
.nw-chip{display:inline-block;border:1px solid #4c3655;background:#1c1424;border-radius:22px;padding:8px 13px;color:#d9c5e2;font:12px Consolas,monospace}
.nw-card{background:linear-gradient(145deg,rgba(28,20,38,.96),rgba(17,13,25,.96));border:1px solid #3d2c46;border-radius:18px;padding:19px 20px}
.nw-note{color:#9d8ba8;font-size:12px;line-height:1.6}
.nw-pill{display:inline-block;border-radius:20px;padding:5px 10px;font-size:10px;font-weight:800;letter-spacing:.8px}
footer{visibility:hidden}
</style>
""", unsafe_allow_html=True)

# Басты бетте голографиялық зертхана стилі қолданылады.
st.markdown("""
<style>
.stApp{background:radial-gradient(ellipse at 77% 15%,rgba(208,184,245,.32),transparent 34%),linear-gradient(145deg,#f6f3fb,#eff2f9 55%,#f4eff8)!important;color:#352746!important}
[data-testid="stSidebar"]{background:linear-gradient(180deg,#fdfbff,#f2eef8)!important;border-right:1px solid #e2d9ed!important}
[data-testid="stSidebar"] *{color:#55466b!important}
[data-testid="stMetric"]{background:rgba(255,255,255,.78)!important;border:1px solid #e5dced!important;box-shadow:0 12px 32px rgba(88,66,117,.08)!important}
[data-testid="stMetricLabel"]{color:#786889!important}[data-testid="stMetricValue"]{color:#352746!important}
[data-testid="stFileUploader"]{background:rgba(255,255,255,.72)!important;border:1px dashed #c4add9!important}
[data-testid="stFileUploaderDropzone"]{background:rgba(255,255,255,.82)!important;border:1px dashed #c4add9!important}
[data-testid="stFileUploaderDropzone"] *{color:#68547d!important}
[data-testid="stFileUploaderDropzone"] button{min-width:142px;position:relative!important;overflow:hidden!important;background:#fff!important}
[data-testid="stFileUploaderDropzone"] button::before{content:"";position:absolute;inset:1px;border-radius:8px;background:#fff;z-index:1;pointer-events:none}
[data-testid="stFileUploaderDropzone"] button::after{content:"Файлды таңдау";font-size:14px;color:#68547d!important;position:absolute;inset:0;z-index:2;display:grid;place-items:center;pointer-events:none}
[data-testid="stFileUploaderDropzoneInstructions"]{display:none!important}
[data-testid="stFileUploaderDropzone"] small{display:none!important}
[data-testid="stDataFrame"]{border:1px solid #e4dced!important}
[data-testid="stExpander"]{background:rgba(255,255,255,.78)!important;border:1px solid #e3d8ed!important;border-radius:16px!important;overflow:hidden}
[data-testid="stExpander"] summary,[data-testid="stExpander"] summary p{background:transparent!important;color:#49365f!important}
[data-testid="stExpander"] label,[data-testid="stExpander"] label p{color:#55466b!important}
[data-testid="stSelectbox"] div[data-baseweb="select"]>div{background:#fff!important;color:#49365f!important;border-color:#d9cbe5!important}
[data-testid="stSlider"] label,[data-testid="stSlider"] label p{color:#55466b!important}
header[data-testid="stHeader"]{background:transparent!important}
.nw-kicker{color:#8a63ac!important}.nw-title{color:#352746!important}.nw-sub{color:#776989!important}
.nw-chip{border-color:#e3d8ed!important;background:rgba(255,255,255,.6)!important;color:#68547d!important}
.nw-card{background:rgba(255,255,255,.7)!important;border-color:#e3d8ed!important}.nw-note{color:#786b84!important}
.nw-panel-art{width:100%;height:auto;max-height:190px;object-fit:contain;display:block;margin:0 auto 8px;filter:drop-shadow(0 12px 22px rgba(102,77,143,.11));border-radius:18px}
</style>
""", unsafe_allow_html=True)

@st.cache_data(show_spinner=False)
def make_demo_data(n: int = 1800) -> pd.DataFrame:
    """Create clearly labelled synthetic flows so the app works before a CSV is uploaded."""
    rng = np.random.default_rng(24)
    y = rng.binomial(1, .16, n)
    duration = np.where(y == 1, rng.lognormal(1.1, .9, n), rng.lognormal(.0, .7, n))
    packets = np.where(y == 1, rng.poisson(180, n), rng.poisson(42, n))
    byte_count = np.where(y == 1, rng.lognormal(10.7, 1.0, n), rng.lognormal(8.8, 1.0, n))
    rate = packets / np.maximum(duration, .01)
    return pd.DataFrame({"Flow Duration": duration, "Total Fwd Packets": packets,
                         "Flow Bytes/s": byte_count / np.maximum(duration, .01),
                         "Flow Packets/s": rate,
                         "Average Packet Size": byte_count / np.maximum(packets, 1),
                         "Label": np.where(y == 1, "Шабуыл", "Қалыпты")})

@st.cache_data(show_spinner=False)
def read_csv_bytes(data: bytes, sample_limit: int = 50000) -> tuple[pd.DataFrame, int, bool]:
    """Read large CSVs in chunks and keep a reproducible sample for the interactive analysis."""
    if len(data) <= 50 * 1024 * 1024:
        try:
            frame = pd.read_csv(io.BytesIO(data), low_memory=False)
        except UnicodeDecodeError:
            frame = pd.read_csv(io.BytesIO(data), encoding="latin-1", low_memory=False)
        return frame, len(frame), False

    def sampled_chunks(encoding: str | None) -> tuple[pd.DataFrame, int]:
        pieces = []
        total_rows = 0
        for chunk in pd.read_csv(io.BytesIO(data), chunksize=100_000, low_memory=False, encoding=encoding):
            total_rows += len(chunk)
            pieces.append(chunk.sample(n=min(2000, len(chunk)), random_state=42))
        return pd.concat(pieces, ignore_index=True), total_rows

    try:
        frame, total_rows = sampled_chunks("utf-8")
    except UnicodeDecodeError:
        frame, total_rows = sampled_chunks("latin-1")
    sampled = len(frame) > sample_limit or total_rows > sample_limit
    if len(frame) > sample_limit:
        frame = frame.sample(n=sample_limit, random_state=42)
    return frame.reset_index(drop=True), total_rows, sampled


def style_fig(fig, height=270):
    fig.update_layout(height=height, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(family="Source Sans, Segoe UI, sans-serif", color="#6f607f", size=12),
                      margin=dict(l=8, r=8, t=12, b=8), legend=dict(font=dict(color="#6f607f")))
    fig.update_xaxes(gridcolor="rgba(118,96,140,.14)", zerolinecolor="rgba(118,96,140,.14)")
    fig.update_yaxes(gridcolor="rgba(118,96,140,.14)", zerolinecolor="rgba(118,96,140,.14)")
    return fig

with st.sidebar:
    st.markdown("<div style='display:flex;align-items:center;gap:10px;margin:8px 2px 28px'><div style='background:linear-gradient(135deg,#ff62c7,#9462f6);border-radius:12px;width:36px;height:36px;display:grid;place-items:center;color:white;font-size:20px'>◈</div><div><b style='font-size:16px;letter-spacing:1px'>NIGHTWATCH</b><br><span style='font-size:10px;letter-spacing:1px;color:#9e85ac'>ЖЕЛІ ҚАУІПСІЗДІГІ</span></div></div>", unsafe_allow_html=True)
    st.caption("БАСҚАРУ ПАНЕЛІ")
    page = st.radio("Бөлімді таңда", ["Басты бет", "Деректер зертханасы", "Жоба жайлы"], label_visibility="collapsed", key="nav_page")
    st.markdown("**📂 Трафик файлы**")
    uploaded = st.file_uploader("CSV файлын таңда", type=["csv"], help="CIC-IDS2017 сияқты желілік ағын деректерінің CSV файлы", label_visibility="collapsed", key="traffic_csv")
    st.caption("CSV · 512 МБ-қа дейін · файл осы талдауға ғана қолданылады.")
    st.divider()
    st.markdown("**◉ Талдау жүйесі дайын**")
    st.caption("Машиналық оқыту · интерактивті демо")

if uploaded:
    try:
        with st.spinner("Үлкен CSV файлы жадқа үнемді түрде оқылып жатыр…"):
            df, source_rows, was_sampled = read_csv_bytes(uploaded.getvalue())
        df.columns = [str(c).strip() for c in df.columns]
        data_origin = f"Жүктелген файл · {uploaded.name}"
    except Exception as exc:
        st.error(f"CSV файлын оқу мүмкін болмады: {exc}")
        st.stop()
else:
    df = make_demo_data()
    source_rows, was_sampled = len(df), False
    data_origin = "Сынақ дерегі · синтетикалық үлгі"

# Drop empty and duplicate columns safely; preserve the unmodified row index for display.
df = df.loc[:, ~df.columns.duplicated()].copy()
df = df.dropna(axis=1, how="all")

if page == "Басты бет":
    st.markdown("<div class='nw-kicker'>NIGHTWATCH · ЖЕЛІ ҚАУІПСІЗДІГІ</div>", unsafe_allow_html=True)
    st.markdown("<div class='nw-title'>Желілік оқиғалар панелі</div><div class='nw-sub'>CSV трафигі, модель көрсеткіштері және күдікті қосылымдар.</div>", unsafe_allow_html=True)
elif page == "Деректер зертханасы":
    st.markdown("<div class='nw-kicker'>NIGHTWATCH · ДЕРЕКТЕР</div>", unsafe_allow_html=True)
    st.markdown("<div class='nw-title'>Деректер зертханасы</div><div class='nw-sub'>Файлдың жолдарын, бағандарын және бос ұяшықтарын тексеріңіз.</div>", unsafe_allow_html=True)
else:
    st.markdown("<div class='nw-kicker'>NIGHTWATCH · ЖОБА</div>", unsafe_allow_html=True)
    st.markdown("<div class='nw-title'>Жоба туралы</div><div class='nw-sub'>Жобаның мақсаты, дерек көзі және модельдердің шектеулері.</div>", unsafe_allow_html=True)
st.markdown(f"<div style='margin:12px 0 16px'><span class='nw-chip'>ДЕРЕК КӨЗІ · {data_origin}</span></div>", unsafe_allow_html=True)
if was_sampled:
    st.info(f"Файл көлемі үлкен болғандықтан, талдау үшін {len(df):,} жол кездейсоқ іріктелді (файлда барлығы {source_rows:,} жол). Метрикалар осы іріктемеге есептеледі.")

if page == "Басты бет":
    hero_path = Path(__file__).parent / "assets" / "orbit-hero.svg"
    hero_b64 = base64.b64encode(hero_path.read_bytes()).decode("ascii")

if page == "Жоба жайлы":
    st.markdown("### Құралдың мақсаты")
    st.write("Nightwatch жүктелген CSV файлындағы желі ағындарын талдап, модель күмәнді деп белгілеген жолдарды көрсетеді. Жоба трафикті тоқтатпайды; әр ескертуді маман тексеруі керек.")
    st.markdown("#### Жұмыс тәртібі")
    st.markdown("1. **Дерек жүктеу:** CIC-IDS2017 CSV файлын таңда.\n2. **Деректі шолу:** кластарды, бос мәндерді және белгілерді қара.\n3. **Модельді іске қосу:** белгісі бар деректе қарапайым бастапқы үлгі, Random Forest және Gradient Boosting салыстырылады.\n4. **Күдікті ағындарды қарау:** аномалия режимінде Isolation Forest сирек үлгілерді бөлек көрсетеді.\n5. **Қорытынды жасау:** дәлдік, нақтылық, толықтық, F1 өлшемі және қате болжамдарын талда.")
    st.markdown("#### Кім қолдана алады?")
    st.write("Студенттер модельдерді салыстырып, аномалияны анықтау тәсілін үйрене алады. Желі маманы күмәнді деп белгіленген жолдарды бастапқы тексеруге пайдалана алады.")
    st.markdown("#### Дерек көзі")
    st.markdown("[CIC-IDS2017 ресми деректер беті — Канаданың киберқауіпсіздік институты](https://www.unb.ca/cic/datasets/ids-2017.html)")
    st.info("Шектеуі: дерек жиыны зертханалық ортада жиналған. Нәтиже нақты желідегі дәлдікті кепілдемейді; сынып теңгерімсіздігі мен қате дабылдарды міндетті түрде талдау керек.")
    st.stop()

if page == "Деректер зертханасы":
    st.markdown("### Файл мазмұны")
    st.caption("Дерек көлемін, бағандарды, бос мәндерді және сандық белгілердің үлестірімін тексер. Үлкен файлда талдау жылдамырақ болуы үшін үлгі қолданылады.")
    left, right = st.columns([1.45, 1])
    with left:
        st.dataframe(df.head(12), use_container_width=True, height=350)
    with right:
        numeric = df.select_dtypes(include=np.number)
        st.metric("Талдаудағы жол саны", f"{len(df):,}")
        st.metric("Баған саны", f"{df.shape[1]:,}")
        st.metric("Бос ұяшық саны", f"{int(df.isna().sum().sum()):,}")
        st.metric("Қайталанған жол", f"{int(df.duplicated().sum()):,}")
        if not numeric.empty:
            feature = st.selectbox("Сандық бағанды таңдаңыз", numeric.columns)
            fig = px.histogram(df, x=feature, nbins=35, color_discrete_sequence=["#da69d7"])
            st.plotly_chart(style_fig(fig, 260), use_container_width=True)
    missing = df.isna().sum().rename("Бос мән саны").to_frame()
    missing["Бос мән үлесі"] = (missing["Бос мән саны"] / max(len(df), 1)).map(lambda value: f"{value:.1%}")
    missing = missing[missing["Бос мән саны"] > 0].sort_values("Бос мән саны", ascending=False)
    with st.expander("Бағандар бойынша бос мәндер есебі", expanded=not missing.empty):
        if missing.empty:
            st.success("Бос мән табылмады.")
        else:
            st.dataframe(missing, use_container_width=True)
    if not numeric.empty:
        with st.expander("Сандық белгілердің статистикасы"):
            st.dataframe(numeric.describe().T, use_container_width=True)
    st.caption("Қайталанған ағындар есепте көрсетіледі, автоматты түрде өшірілмейді: бірдей сипаттамалы желі оқиғалары деректе бірнеше рет кездесуі мүмкін.")
    st.stop()

# Main overview
numeric = df.select_dtypes(include=np.number).replace([np.inf, -np.inf], np.nan)
label_candidates = [c for c in df.columns if c.lower() in {"label", "class", "attack", "target", "category"}]
with st.container(border=True):
    st.markdown("**Сүзгілер**")
    filter_label, filter_rows, filter_normal = st.columns([1.35, 1.1, 1.25], vertical_alignment="bottom")
    with filter_label:
        label_col = st.selectbox("Талдау режимі немесе класс бағаны", ["Белгісіз аномалияны іздеу"] + list(df.columns), index=(1 + df.columns.get_loc(label_candidates[0])) if label_candidates else 0)
    with filter_rows:
        max_rows = st.select_slider("Талдауға алынатын жол", options=[1000, 5000, 12000, 20000, 30000], value=12000, format_func=lambda value: f"{value:,}")
    normal_label = None
    if label_col != "Белгісіз аномалияны іздеу":
        label_values = sorted(df[label_col].dropna().astype(str).unique().tolist())
        normal_candidates = {"BENIGN", "BENIGN TRAFFIC", "NORMAL", "NORMAL TRAFFIC", "0", "ҚАЛЫПТЫ"}
        detected_normal = next((v for v in label_values if v.strip().upper() in normal_candidates), None)
        normal_options = ["Автоматты анықтау"] + label_values
        default_index = normal_options.index(detected_normal) if detected_normal in normal_options else 0
        with filter_normal:
            normal_label = st.selectbox("Қалыпты трафик класы", normal_options, index=default_index,
                                        help="Осы кластан бөлек болжамдар күдікті тізімге шығады.")
    else:
        with filter_normal:
            st.caption("Класс белгісі жоқ · аномалия іздеу режимі")

has_label = label_col != "Белгісіз аномалияны іздеу"
if has_label:
    n_classes = df[label_col].nunique(dropna=True)
    st.markdown("<div class='nw-note'>Режим: белгіленген дерек. Бастапқы үлгі, Random Forest және Gradient Boosting салыстырылады.</div>", unsafe_allow_html=True)
else:
    n_classes = 0
    st.markdown("<div class='nw-note'>Режим: белгісіз аномалияны іздеу. Isolation Forest ерекше ағындарды белгілейді; нақты жауап белгісі болмаса, сапа метрикалары есептелмейді.</div>", unsafe_allow_html=True)

# Summary strip
s1,s2,s3,s4=st.columns(4)
s1.metric("Талдаудағы жол", f"{len(df):,}")
s2.metric("Сандық баған", f"{numeric.shape[1]:,}")
s3.metric("Класс саны", f"{n_classes:,}" if has_label else "Белгі жоқ")
s4.metric("Бос ұяшық", f"{int(df.isna().sum().sum()):,}")

port_aliases = {"destination port", "dst port", "dest port", "destination_port", "dst_port"}
protocol_aliases = {"protocol", "proto"}
port_col = next((c for c in df.columns if c.strip().lower() in port_aliases), None)
protocol_col = next((c for c in df.columns if c.strip().lower() in protocol_aliases), None)

left, right = st.columns([1.45, 1], gap="large")
with left:
    with st.container(border=True):
        st.markdown("#### Кластар бойынша қосылым саны")
        if has_label:
            counts = df[label_col].fillna("Белгісіз").astype(str).value_counts().head(12).rename_axis("Класс атауы").reset_index(name="Қосылым саны")
            fig=px.bar(counts, x="Қосылым саны", y="Класс атауы", orientation="h", color="Қосылым саны", color_continuous_scale=[[0,"#7045a7"],[1,"#ff62c7"]], text_auto=".2s")
            fig.update_layout(coloraxis_showscale=False, yaxis={"categoryorder":"total ascending"})
            st.plotly_chart(style_fig(fig, 300), use_container_width=True)
        elif not numeric.empty:
            feat=numeric.columns[:min(5,len(numeric.columns))].tolist()
            trend=df[feat].head(120).reset_index(drop=True).reset_index(names="Жол реті")
            fig=px.line(trend, x="Жол реті", y=feat, color_discrete_sequence=["#f15fca","#8b69ff","#5de0c7","#ffba69","#7aaeff"])
            st.plotly_chart(style_fig(fig,300), use_container_width=True)
        else:
            st.info("Бұл файлда графикке жарайтын сандық баған жоқ.")
with right:
    with st.container(border=True):
        st.markdown("#### Желі белсенділігінің күйі")
        if page == "Басты бет":
            st.markdown(f'<img class="nw-panel-art" alt="Желі байланыстары бейнеленген голографиялық планета" src="data:image/svg+xml;base64,{hero_b64}">', unsafe_allow_html=True)
        if has_label:
            display_labels = df[label_col].fillna("Белгісіз").astype(str)
            normal_candidates = {"BENIGN", "BENIGN TRAFFIC", "NORMAL", "NORMAL TRAFFIC", "0", "ҚАЛЫПТЫ"}
            chart_normal = normal_label if normal_label and normal_label != "Автоматты анықтау" else next((v for v in display_labels.unique() if v.strip().upper() in normal_candidates), None)
            if chart_normal:
                other_share = (display_labels != str(chart_normal)).mean()
                st.metric("Қалыпты кластан тыс үлес", f"{other_share:.1%}")
                st.caption("Файлдағы класс белгісі бойынша есептелген. Бұл модель болжамы емес.")
            else:
                st.info("Қалыпты трафик класы анықталмады. Оны сүзгіден таңдаңыз.")
        else:
            st.markdown("**Isolation Forest**")
            st.caption("Белгіленбеген деректерден өзгеше қосылымдарды іздейді. Талдау үшін төмендегі батырманы басыңыз.")

service_col = port_col or protocol_col
if service_col:
    with st.container(border=True):
        service_title = "Жиі кездесетін тағайындалған порттар" if service_col == port_col else "Протоколдар бойынша қосылым саны"
        st.markdown(f"#### {service_title}")
        services = df[service_col].fillna("Белгісіз").astype(str).value_counts().head(10).rename_axis("Мән").reset_index(name="Қосылым саны")
        service_fig = px.bar(services, x="Қосылым саны", y="Мән", orientation="h", color="Қосылым саны", color_continuous_scale=[[0,"#7045a7"],[1,"#ff62c7"]], text_auto=".2s")
        service_fig.update_layout(coloraxis_showscale=False, yaxis={"categoryorder":"total ascending"})
        st.plotly_chart(style_fig(service_fig,240), use_container_width=True)

st.markdown("#### Модель нәтижелері")
run = st.button("Талдауды бастау", type="primary", use_container_width=False)
if run:
    if numeric.shape[1] == 0:
        st.error("Модельге жарайтын сандық белгі бағаны табылмады.")
    else:
        clean = df.copy()
        clean[numeric.columns] = numeric
        if len(clean) > max_rows:
            clean = clean.sample(max_rows, random_state=42)
        feature_columns = [column for column in numeric.columns if not has_label or column != label_col]
        X = clean[feature_columns].replace([np.inf, -np.inf], np.nan)
        X = X.dropna(axis=1, how="all")
        if X.shape[1] == 0:
            st.error("Нысана белгісінен бөлек, модельге жарайтын сандық баған табылмады.")
        elif has_label:
            y_raw = clean[label_col].astype("string")
            labelled = y_raw.notna()
            X = X.loc[labelled]
            y_raw = y_raw.loc[labelled].astype(str)
            class_sizes = y_raw.value_counts()
            keep = y_raw.isin(class_sizes[class_sizes >= 2].index)
            X, y_raw = X.loc[keep], y_raw.loc[keep]
            if y_raw.nunique() < 2:
                st.error("Салыстыру үшін нысана бағанында кемінде екі класс және әр класта екіден көп мысал болуы керек.")
            else:
                enc = LabelEncoder()
                y = enc.fit_transform(y_raw)
                test_rows = int(np.ceil(.25 * len(y)))
                class_count = len(enc.classes_)
                strat = y if (pd.Series(y).value_counts().min() >= 2 and
                              test_rows >= class_count and len(y) - test_rows >= class_count) else None
                Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.25, random_state=42, stratify=strat)
                if strat is None:
                    st.warning("Дерек көлемі әр класты екі жиынға да жеткілікті бөлмеді. Тест метрикаларын осы шектеумен түсіндіріңіз.")
                # Impute from training data only to avoid leaking test-set information.
                medians = Xtr.median().fillna(0)
                Xtr = Xtr.fillna(medians).fillna(0).clip(lower=-1e12, upper=1e12)
                Xte = Xte.fillna(medians).fillna(0).clip(lower=-1e12, upper=1e12)
                missing_rows = int(clean[feature_columns].isna().any(axis=1).sum()) if feature_columns else 0
                st.caption(f"Дайындық: бос белгі мәндері оқыту жиынының медианасымен толтырылды; түгел бос сандық бағандар алынып тасталды. Бос мәні болған бастапқы жол: {missing_rows:,}.")
                models={"Бастапқы үлгі · ең жиі класс":DummyClassifier(strategy="most_frequent"),"Random Forest":RandomForestClassifier(n_estimators=120,max_depth=18,class_weight="balanced",n_jobs=-1,random_state=42),"Gradient Boosting":HistGradientBoostingClassifier(max_iter=100,learning_rate=.1,random_state=42)}
                results=[]; predictions={}; timings={}
                progress=st.progress(0)
                for i,(name,model) in enumerate(models.items()):
                    start=time.perf_counter(); model.fit(Xtr,ytr); pred=model.predict(Xte); timings[name]=time.perf_counter()-start
                    predictions[name]=pred
                    results.append({"Модель":name,"Дәлдік":accuracy_score(yte,pred),"Нақтылық (Precision)":precision_score(yte,pred,average="macro",zero_division=0),"Толықтық (Recall)":recall_score(yte,pred,average="macro",zero_division=0),"F1 өлшемі":f1_score(yte,pred,average="macro",zero_division=0),"Оқыту, сек":round(timings[name],2)})
                    progress.progress((i+1)/len(models))
                res=pd.DataFrame(results).sort_values("F1 өлшемі",ascending=False)
                st.success(f"Модельдерді салыстыру аяқталды. Тексерілген жол: {len(Xte):,}.")
                st.dataframe(res.style.format({c:"{:.3f}" for c in ["Дәлдік","Нақтылық (Precision)","Толықтық (Recall)","F1 өлшемі"]}),use_container_width=True,hide_index=True)
                score_fig = px.bar(res, x="F1 өлшемі", y="Модель", orientation="h", color="F1 өлшемі",
                                   text="F1 өлшемі", color_continuous_scale=[[0,"#8060b5"],[1,"#e452b5"]],
                                   title="Тест жиынындағы F1 салыстыруы")
                score_fig.update_traces(texttemplate="%{text:.3f}", textposition="outside")
                score_fig.update_layout(coloraxis_showscale=False, yaxis={"categoryorder":"total ascending"})
                st.plotly_chart(style_fig(score_fig, 260), use_container_width=True)
                st.download_button("Салыстыру кестесін жүктеу", res.to_csv(index=False).encode("utf-8-sig"),
                                   file_name="nightwatch_model_comparison.csv", mime="text/csv")
                chosen=st.selectbox("Нәтижесін және күдікті болжамдарын қарайтын модель",list(models.keys()),index=list(models.keys()).index(res.iloc[0]["Модель"]))
                selected_model = models[chosen]
                if hasattr(selected_model, "feature_importances_"):
                    importance = pd.Series(selected_model.feature_importances_, index=Xtr.columns, name="Маңыздылық")
                    importance = importance.nlargest(12).sort_values().rename_axis("Белгі").reset_index()
                    importance_fig = px.bar(importance, x="Маңыздылық", y="Белгі", orientation="h",
                                            color="Маңыздылық", color_continuous_scale=[[0,"#8060b5"],[1,"#e452b5"]],
                                            title="Random Forest үшін маңызды белгілер")
                    importance_fig.update_layout(coloraxis_showscale=False)
                    st.plotly_chart(style_fig(importance_fig, 320), use_container_width=True)
                    st.caption("Белгінің маңыздылығы модель шешіміндегі үлесті көрсетеді; ол себеп-салдарды дәлелдемейді.")
                cm=confusion_matrix(yte,predictions[chosen],labels=np.arange(len(enc.classes_)))
                cf=px.imshow(cm,text_auto=True,x=[str(c) for c in enc.classes_],y=[str(c) for c in enc.classes_],color_continuous_scale=[[0,"#1a1423"],[1,"#ed57bd"]],labels=dict(x="Болжанған класс",y="Нақты класс",color="Саны"),aspect="auto")
                st.plotly_chart(style_fig(cf,330),use_container_width=True)
                predicted_labels=enc.inverse_transform(predictions[chosen]).astype(str)
                actual_labels=enc.inverse_transform(yte).astype(str)
                report_values = classification_report(yte, predictions[chosen], labels=np.arange(len(enc.classes_)),
                                                      target_names=[str(value) for value in enc.classes_],
                                                      output_dict=True, zero_division=0)
                report = pd.DataFrame([{"Класс": name, "Нақтылық": values["precision"],
                                        "Толықтық": values["recall"], "F1": values["f1-score"],
                                        "Мысал саны": values["support"]}
                                       for name, values in report_values.items() if isinstance(values, dict)])
                st.markdown("#### Класс бойынша бағалау")
                st.dataframe(report.style.format({"Нақтылық":"{:.3f}","Толықтық":"{:.3f}","F1":"{:.3f}","Мысал саны":"{:.0f}"}),
                             use_container_width=True)
                error_mask = predicted_labels != actual_labels
                errors = Xte.loc[error_mask].copy()
                errors.insert(0,"CSV жолы",errors.index + 2)
                errors.insert(0,"Нақты класс",actual_labels[error_mask])
                errors.insert(1,"Болжанған класс",predicted_labels[error_mask])
                st.markdown("#### Қате болжамдар")
                st.caption(f"Тест жиынында {len(errors):,} қате болжам бар. Төмендегі жолдар қай кластардың шатасқанын көрсетеді.")
                st.caption("CSV жолы бағаны файлдағы тақырып жолын есепке алады; үлкен файлда ол жүктелген іріктеменің жолын көрсетеді.")
                if errors.empty:
                    st.success("Таңдалған модель тест жиынындағы жолдарды қате жіктемеді.")
                else:
                    st.dataframe(errors.head(100),use_container_width=True,hide_index=True)
                    st.download_button("Қате болжамдарды жүктеу", errors.to_csv(index=False).encode("utf-8-sig"),
                                       file_name="nightwatch_misclassified_flows.csv", mime="text/csv")
                normal_value=normal_label if normal_label and normal_label != "Автоматты анықтау" else next((str(c) for c in enc.classes_ if str(c).strip().upper() in {"BENIGN","BENIGN TRAFFIC","NORMAL","NORMAL TRAFFIC","0"}), None)
                st.markdown("#### Күдікті деп белгіленген қосылымдар")
                if normal_value is None:
                    st.warning("Қалыпты трафик класы автоматты анықталмады. Сол жақтағы «Талдау параметрлері» бөлімінен қалыпты классты таңдасаң, қалған болжамдар осы тізімге шығады.")
                else:
                    alert_mask=predicted_labels != str(normal_value)
                    alerts=Xte.loc[alert_mask].copy()
                    alerts.insert(0,"CSV жолы",alerts.index + 2)
                    alerts.insert(0,"Нақты класс",actual_labels[alert_mask])
                    alerts.insert(1,"Модель болжамы",predicted_labels[alert_mask])
                    if alerts.empty:
                        st.success("Тест жиынында күдікті деп белгіленген қосылым жоқ.")
                    else:
                        st.warning(f"Қалыпты емес деп болжанған қосылым саны: {len(alerts):,}. Әр жолды тексеріңіз.")
                        st.dataframe(alerts.head(100),use_container_width=True,hide_index=True)
                st.caption("Ескерту: тест бөлінісі жүктелген файлдан алынған. Жолдардың уақыты ескерілмесе, жаңа желідегі сапа бұдан төмен болуы мүмкін. Болжам шабуылдың дәлелі емес.")
        else:
            X = X.fillna(X.median()).fillna(0).clip(lower=-1e12, upper=1e12)
            if len(X)<30:
                st.error("Аномалия моделін үйрету үшін кемінде 30 жарамды жол керек.")
            else:
                model=IsolationForest(n_estimators=180,contamination="auto",random_state=42,n_jobs=-1)
                start=time.perf_counter(); pred=model.fit_predict(X); elapsed=time.perf_counter()-start
                score=-model.score_samples(X)
                out=df.loc[X.index].copy(); out["Аномалия ұпайы"]=score; out["Модель нәтижесі"]=np.where(pred==-1,"КҮМӘНДІ","ҚАЛЫПТЫ")
                out.insert(0,"CSV жолы",out.index + 2)
                flagged=out[out["Модель нәтижесі"]=="КҮМӘНДІ"].sort_values("Аномалия ұпайы",ascending=False)
                if not flagged.empty:
                    high_cut=out["Аномалия ұпайы"].quantile(.99)
                    medium_cut=out["Аномалия ұпайы"].quantile(.95)
                    flagged["Тексеру басымдығы"]=np.select(
                        [flagged["Аномалия ұпайы"]>=high_cut,flagged["Аномалия ұпайы"]>=medium_cut],
                        ["Жоғары","Орташа"],default="Қарау керек")
                st.success(f"Талдау аяқталды · {len(X):,} ағын · {elapsed:.2f} сек")
                a,b,c=st.columns(3); a.metric("Күмәнді белгі",f"{len(flagged):,}"); b.metric("Қалыпты белгі",f"{len(X)-len(flagged):,}"); c.metric("Үлес",f"{len(flagged)/len(X):.1%}")
                st.markdown("#### Күдікті қосылымдар")
                st.caption("Тексеру басымдығы аномалия ұпайының осы файлдағы үлестіріміне сүйенеді. Бұл баға қауіптің нақты деңгейін немесе шабуылды дәлелдемейді.")
                st.dataframe(flagged.head(100),use_container_width=True,hide_index=True)
                st.download_button("Күдікті ағындарды жүктеу", flagged.to_csv(index=False).encode("utf-8-sig"),
                                   file_name="nightwatch_suspicious_flows.csv", mime="text/csv")

st.divider()
st.markdown("<div class='nw-note'>Оқу жобасының прототипі · Күмәнді белгі қосымша тексеруді қажет етеді. Сандық мәндер нақты файлды талдағаннан кейін есептеледі.</div>",unsafe_allow_html=True)


