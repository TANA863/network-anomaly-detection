from __future__ import annotations

import io
import time
import base64
from datetime import datetime
from pathlib import Path
from html import escape

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest, RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, classification_report,
                             roc_curve, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from nightwatch_supabase import create_supabase_client, get_supabase_config, log_activity, validate_signup

st.set_page_config(page_title="Nightwatch | Желі қауіпсіздігі", page_icon="◈", layout="wide")

# Keep a stable language choice across Streamlit reruns. Page logic retains its
# original internal identifiers; only labels shown to the user are translated.
LANGS = {"Қазақша": "kk", "Русский": "ru", "English": "en"}
LANG_TEXT = {
    "kk": {},
    "ru": {
        "Қош келдіңіз":"Добро пожаловать", "Жалғастыру үшін аккаунтқа кіріңіз немесе жаңасын жасаңыз.":"Войдите в аккаунт или создайте новый, чтобы продолжить.",
        "ҚАУІПСІЗ КІРУ":"БЕЗОПАСНЫЙ ВХОД", "Кіру":"Войти", "Тіркелу":"Регистрация", "Құпиясөз":"Пароль",
        "Электрондық пошта":"Электронная почта", "Құпиясөзді ұмыттыңыз ба?":"Забыли пароль?", "Қалпына келтіру":"Восстановить пароль",
        "Жаңа құпиясөз":"Новый пароль", "Жаңа құпиясөзді сақтау":"Сохранить новый пароль", "Құпиясөз жаңартылды. Енді кіре аласыз.":"Пароль обновлён. Теперь можно войти.",
        "Қалпына келтіру сілтемесі жіберілді. Поштаңызды тексеріңіз.":"Ссылка для восстановления отправлена. Проверьте почту.",
        "Шығу":"Выйти", "БАСҚАРУ ПАНЕЛІ":"ПАНЕЛЬ УПРАВЛЕНИЯ", "Бөлімді таңда":"Выберите раздел",
        "Басты бет":"Главная", "Анықтау":"Обнаружение", "Қолмен тексеру":"Ручная проверка", "Тірі симуляция":"Живая симуляция",
        "Модельдер":"Модели", "Деректер зертханасы":"Лаборатория данных", "Жоба жайлы":"О проекте",
        "CSV файлын таңда":"Выберите CSV-файл", "Оқу мақсатындағы синтетикалық желі ағындары негізінде жұмыс істейтін демонстрация.":"Демонстрация для обучения на синтетических сетевых потоках.",
        "Талдауды бастау":"Начать анализ", "Жоба туралы":"О проекте", "Құралдың мақсаты":"Назначение инструмента",
        "Файл көлемі үлкен болғандықтан, талдау үшін":"Файл большой, поэтому для анализа случайно выбрано",
        "Дайын тест деректерін қолдану":"Использовать тестовые данные", "Нәтижені CSV ретінде жүктеу":"Скачать результат в CSV",
        "Тексеру":"Проверить", "Аккаунт жасау":"Создать аккаунт", "Құпиясөзді қайталаңыз":"Повторите пароль",
        "Құпиясөз (кемінде 10 таңба)":"Пароль (не менее 10 символов)", "Қалпына келтіру кодын жіберу":"Отправить код восстановления",
        "Кіру орындалмады. Пошта мен құпиясөзді тексеріңіз немесе электрондық поштаңызды растаңыз.":"Не удалось войти. Проверьте почту и пароль или подтвердите адрес электронной почты.",
        "Пошта немесе құпиясөз қате.":"Неверная почта или пароль.", "Бұл пошта тіркелген болуы мүмкін немесе email растамасы күтіліп тұр.":"Почта уже зарегистрирована или ожидает подтверждения.",
        "Аккаунт жасау орындалмады.":"Не удалось создать аккаунт.", "Хатты жіберу мүмкін болмады. Пошта мекенжайын тексеріп, кейін қайталап көріңіз.":"Не удалось отправить письмо. Проверьте адрес и попробуйте ещё раз.",
        "Поштаңызға қалпына келтіру коды жіберіледі. Кодты енгізіп, жаңа құпиясөз орнатыңыз.":"На почту придёт код восстановления. Введите его и задайте новый пароль.",
        "Email-дегі қалпына келтіру коды":"Код восстановления из письма", "Талдаудағы жол саны":"Строк в анализе", "Баған саны":"Столбцов", "Бос ұяшық саны":"Пустых ячеек", "Қайталанған жол":"Повторяющихся строк",
        "Бағандар бойынша бос мәндер есебі":"Пустые значения по столбцам", "Сандық бағанды таңдаңыз":"Выберите числовой столбец", "Сандық белгілердің статистикасы":"Статистика числовых признаков",
        "Талдау режимі немесе класс бағаны":"Режим анализа или столбец класса", "Талдауға алынатын жол":"Строк для анализа", "Қалыпты трафик класы":"Класс обычного трафика",
        "Кластар бойынша қосылым саны":"Число соединений по классам", "Желі белсенділігінің күйі":"Состояние сетевой активности", "Модель нәтижелері":"Результаты моделей",
        "Қате болжамдар":"Ошибочные прогнозы", "Класс бойынша бағалау":"Оценка по классам", "Күдікті қосылымдар":"Подозрительные соединения",
        "Талдау режимі немесе класс бағаны":"Режим анализа или столбец класса", "Салыстыру кестесін жүктеу":"Скачать таблицу сравнения", "Қате болжамдарды жүктеу":"Скачать ошибки прогноза",
        "Күдікті ағындарды жүктеу":"Скачать подозрительные потоки", "Оқу жобасының прототипі":"Учебный прототип проекта",
        "Бос мән табылмады.":"Пустых значений не найдено.", "Талдауды бастау":"Начать анализ", "Старт басылғанда тест ағындары секунд сайын келіп, соңғы оқиғалар журналға жазылады.":"После нажатия «Старт» тестовые потоки поступают каждую секунду, последние события попадают в журнал.",
        "Негізгі белгілерді енгізіп, ағынды тексеріңіз.":"Введите основные признаки и проверьте поток.", "Аномалия шегі":"Порог аномалии", "Шек":"Порог",
        "CSV · 512 МБ-қа дейін · файл осы талдауға ғана қолданылады.":"CSV · до 512 МБ · файл используется только для этого анализа.", "БАСҚАРУ ПАНЕЛІ":"ПАНЕЛЬ УПРАВЛЕНИЯ",
        "Модельдерді салыстыру":"Сравнение моделей", "Жоба туралы":"О проекте", "Деректер зертханасы":"Лаборатория данных",
        "Оқу мақсатындағы синтетикалық желі ағындары негізінде жұмыс істейтін демонстрация.":"Учебная демонстрация на синтетических сетевых потоках.",
        "Файл мазмұны":"Содержимое файла", "Қайталанған ағындар есепте көрсетіледі, автоматты түрде өшірілмейді: бірдей сипаттамалы желі оқиғалары деректе бірнеше рет кездесуі мүмкін.":"Повторяющиеся потоки показываются в отчёте и не удаляются автоматически: одинаковые сетевые события могут встречаться несколько раз.",
        "Талдауды бастау":"Начать анализ", "Нәтижені CSV ретінде жүктеу":"Скачать результат в CSV",
    },
    "en": {
        "Қош келдіңіз":"Welcome", "Жалғастыру үшін аккаунтқа кіріңіз немесе жаңасын жасаңыз.":"Sign in or create an account to continue.",
        "ҚАУІПСІЗ КІРУ":"SECURE SIGN IN", "Кіру":"Sign in", "Тіркелу":"Sign up", "Құпиясөз":"Password",
        "Электрондық пошта":"Email", "Құпиясөзді ұмыттыңыз ба?":"Forgot password?", "Қалпына келтіру":"Reset password",
        "Жаңа құпиясөз":"New password", "Жаңа құпиясөзді сақтау":"Save new password", "Құпиясөз жаңартылды. Енді кіре аласыз.":"Password updated. You can now sign in.",
        "Қалпына келтіру сілтемесі жіберілді. Поштаңызды тексеріңіз.":"A recovery link was sent. Check your email.",
        "Шығу":"Sign out", "БАСҚАРУ ПАНЕЛІ":"DASHBOARD", "Бөлімді таңда":"Choose a section",
        "Басты бет":"Home", "Анықтау":"Detection", "Қолмен тексеру":"Manual check", "Тірі симуляция":"Live simulation",
        "Модельдер":"Models", "Деректер зертханасы":"Data lab", "Жоба жайлы":"About",
        "CSV файлын таңда":"Choose a CSV file", "Оқу мақсатындағы синтетикалық желі ағындары негізінде жұмыс істейтін демонстрация.":"A learning demo using synthetic network traffic.",
        "Талдауды бастау":"Start analysis", "Жоба туралы":"About the project", "Құралдың мақсаты":"Tool purpose",
        "Дайын тест деректерін қолдану":"Use demo test data", "Нәтижені CSV ретінде жүктеу":"Download result as CSV",
        "Тексеру":"Check", "Аккаунт жасау":"Create account", "Құпиясөзді қайталаңыз":"Confirm password",
        "Құпиясөз (кемінде 10 таңба)":"Password (at least 10 characters)", "Қалпына келтіру кодын жіберу":"Send recovery code",
        "Кіру орындалмады. Пошта мен құпиясөзді тексеріңіз немесе электрондық поштаңызды растаңыз.":"Sign-in failed. Check your email and password, or confirm your email address.",
        "Пошта немесе құпиясөз қате.":"Incorrect email or password.", "Бұл пошта тіркелген болуы мүмкін немесе email растамасы күтіліп тұр.":"This email may already be registered or awaiting confirmation.",
        "Аккаунт жасау орындалмады.":"Could not create the account.", "Хатты жіберу мүмкін болмады. Пошта мекенжайын тексеріп, кейін қайталап көріңіз.":"Could not send the email. Check the address and try again.",
        "Поштаңызға қалпына келтіру коды жіберіледі. Кодты енгізіп, жаңа құпиясөз орнатыңыз.":"A recovery code will be emailed to you. Enter it and choose a new password.",
        "Email-дегі қалпына келтіру коды":"Recovery code from email", "Талдаудағы жол саны":"Rows analyzed", "Баған саны":"Columns", "Бос ұяшық саны":"Empty cells", "Қайталанған жол":"Duplicate rows",
        "Бағандар бойынша бос мәндер есебі":"Missing values by column", "Сандық бағанды таңдаңыз":"Choose a numeric column", "Сандық белгілердің статистикасы":"Numeric feature statistics",
        "Талдау режимі немесе класс бағаны":"Analysis mode or class column", "Талдауға алынатын жол":"Rows to analyze", "Қалыпты трафик класы":"Normal traffic class",
        "Кластар бойынша қосылым саны":"Connections by class", "Желі белсенділігінің күйі":"Network activity status", "Модель нәтижелері":"Model results",
        "Қате болжамдар":"Incorrect predictions", "Класс бойынша бағалау":"Evaluation by class", "Күдікті қосылымдар":"Suspicious connections",
        "Салыстыру кестесін жүктеу":"Download comparison table", "Қате болжамдарды жүктеу":"Download incorrect predictions", "Күдікті ағындарды жүктеу":"Download suspicious flows",
        "Бос мән табылмады.":"No missing values found.", "Негізгі белгілерді енгізіп, ағынды тексеріңіз.":"Enter the main features to check a flow.", "Аномалия шегі":"Anomaly threshold", "Шек":"Threshold",
        "CSV · 512 МБ-қа дейін · файл осы талдауға ғана қолданылады.":"CSV · up to 512 MB · used only for this analysis.", "Модельдерді салыстыру":"Compare models", "Деректер зертханасы":"Data lab", "Жоба туралы":"About the project",
        "Талдауды бастау":"Start analysis", "Файл мазмұны":"File contents",
        "Қайталанған ағындар есепте көрсетіледі, автоматты түрде өшірілмейді: бірдей сипаттамалы желі оқиғалары деректе бірнеше рет кездесуі мүмкін.":"Duplicate flows appear in the report and are not removed automatically; identical network events can occur more than once.",
    },
}
lang_code = st.session_state.get("language", "kk")

def tr(value):
    if not isinstance(value, str):
        return value
    mapping = LANG_TEXT[lang_code]
    if value in mapping:
        return mapping[value]
    for source, target in mapping.items():
        value = value.replace(source, target)
    return value

# Translate static Streamlit copy centrally, including text rendered later in
# each dashboard section. Data and model values are left intact.
for _method in ("markdown", "write", "title", "header", "subheader", "caption", "info", "success", "warning", "error", "button", "form_submit_button", "text_input", "selectbox", "slider", "number_input", "file_uploader", "download_button", "metric", "tabs", "expander", "spinner"):
    _original = getattr(st, _method)
    def _translated_call(*args, __original=_original, **kwargs):
        args = tuple(tr(x) if isinstance(x, str) else ([tr(y) for y in x] if isinstance(x, list) and all(isinstance(y, str) for y in x) else x) for x in args)
        kwargs = {k: (tr(v) if isinstance(v, str) else v) for k, v in kwargs.items()}
        return __original(*args, **kwargs)
    setattr(st, _method, _translated_call)

# Nightwatch: голографиялық желі зертханасының визуалды жүйесі.
st.markdown("""
<style>
:root{--ink:#eff4ff;--muted:#9aa7c6;--line:rgba(157,179,255,.16);--panel:rgba(17,23,43,.76);--cyan:#70eaff;--violet:#a58bff;--pink:#f58de0}
html,body,[class*="css"]{font-family:'Segoe UI',Arial,sans-serif}
.stApp{background:radial-gradient(ellipse at 78% 4%,rgba(86,77,193,.28),transparent 28%),radial-gradient(ellipse at 16% 36%,rgba(38,139,176,.13),transparent 30%),#080b16;color:var(--ink)}
.block-container{padding-top:1.1rem;padding-bottom:3rem;max-width:1500px}
[data-testid="stSidebar"]{background:linear-gradient(180deg,rgba(13,19,37,.98),rgba(8,12,25,.98));border-right:1px solid var(--line)}
[data-testid="stSidebar"] *{color:#d9e2fb}
[data-testid="stSidebar"] [data-testid="stRadio"] label{border:1px solid transparent;border-radius:10px;padding:7px 10px;transition:.2s ease}
[data-testid="stSidebar"] [data-testid="stRadio"] label:hover{background:rgba(117,143,255,.1);border-color:var(--line)}
[data-testid="stMetric"]{background:linear-gradient(145deg,rgba(25,33,58,.88),rgba(12,18,34,.92));border:1px solid var(--line);padding:18px 20px;border-radius:18px;box-shadow:0 14px 38px rgba(0,0,0,.2);backdrop-filter:blur(12px)}
[data-testid="stMetricLabel"]{color:#9cabc9!important;font-size:.76rem;letter-spacing:.08em;text-transform:uppercase}
[data-testid="stMetricValue"]{color:#f5f7ff!important;font-weight:700}
[data-testid="stFileUploader"]{background:rgba(17,24,44,.68);border:1px dashed rgba(112,234,255,.48);border-radius:16px;padding:12px}
[data-testid="stFileUploaderDropzone"]{background:rgba(14,20,39,.78);border-color:rgba(112,234,255,.32)}
[data-testid="stFileUploaderDropzone"] *{color:#c6d1ed!important}
.stButton>button,[data-testid="stDownloadButton"] button{background:linear-gradient(105deg,#397fbc,#7454cd 58%,#bd5eb8);border:1px solid rgba(180,201,255,.25);color:#fff;border-radius:11px;font-weight:700;padding:.58rem 1.1rem;box-shadow:0 6px 24px rgba(99,92,218,.2);transition:.2s ease}
.stButton>button:hover,[data-testid="stDownloadButton"] button:hover{border-color:rgba(112,234,255,.7);filter:brightness(1.12);transform:translateY(-1px)}
[data-testid="stDataFrame"]{border:1px solid var(--line);border-radius:14px;overflow:hidden;background:rgba(16,22,41,.65)}
[data-testid="stAlert"]{border-radius:13px;background:rgba(21,28,49,.85)}
[data-testid="stExpander"]{background:rgba(17,24,44,.64);border:1px solid var(--line);border-radius:15px;overflow:hidden}
[data-testid="stExpander"] summary,[data-testid="stExpander"] summary p{background:transparent!important;color:#e2eaff!important}
[data-testid="stSelectbox"] div[data-baseweb="select"]>div{background:#121a30!important;color:#e7edff!important;border-color:rgba(157,179,255,.2)!important;border-radius:10px}
[data-testid="stSlider"] label,[data-testid="stSlider"] label p{color:#bbc8e7!important}
header[data-testid="stHeader"]{background:transparent}
hr{border-color:var(--line)}
.nw-kicker{color:var(--cyan);font-family:Consolas,monospace;font-size:11px;letter-spacing:2px;text-transform:uppercase}
.nw-title{font-family:Georgia,'Times New Roman',serif;font-size:38px;font-weight:700;letter-spacing:-1.2px;margin:0;color:#f5f6ff}
.nw-sub{color:#aab6d2;margin-top:5px;font-size:14px}
.nw-chip{display:inline-flex;align-items:center;gap:8px;border:1px solid rgba(112,234,255,.24);background:rgba(18,33,52,.64);border-radius:30px;padding:7px 12px;color:#bfefff;font:11px Consolas,monospace;letter-spacing:.04em}
.nw-note{color:#96a4c2;font-size:12px;line-height:1.65}
.nw-hero{position:relative;isolation:isolate;overflow:hidden;display:grid;grid-template-columns:1.05fr .95fr;align-items:center;gap:22px;min-height:355px;margin:18px 0 28px;padding:30px 34px;border:1px solid rgba(153,179,255,.2);border-radius:26px;background:radial-gradient(ellipse at 78% 48%,rgba(72,154,196,.16),transparent 38%),radial-gradient(ellipse at 9% 3%,rgba(244,182,112,.10),transparent 35%),linear-gradient(115deg,rgba(18,27,50,.97),rgba(13,18,36,.94) 58%,rgba(30,23,57,.9));box-shadow:0 24px 70px rgba(0,0,0,.28),inset 0 1px rgba(255,255,255,.06)}
.nw-hero:before{content:"";position:absolute;inset:-50%;z-index:-1;background:repeating-radial-gradient(ellipse at 73% 54%,transparent 0 62px,rgba(112,234,255,.055) 63px 64px,transparent 65px 102px);transform:rotate(-17deg);animation:nw-drift 34s linear infinite}
.nw-hero:after{content:"";position:absolute;left:0;right:0;bottom:0;height:1px;background:linear-gradient(90deg,transparent,rgba(112,234,255,.65),rgba(165,139,255,.5),transparent)}
.nw-hero-copy{position:relative;z-index:2;max-width:590px}
.nw-hero-kicker{display:flex;align-items:center;gap:10px;color:#8fa4c8;font:10px Consolas,monospace;letter-spacing:1.7px;text-transform:uppercase}
.nw-live-dot{width:7px;height:7px;border-radius:50%;background:#69f4cf;box-shadow:0 0 14px #69f4cf;animation:nw-pulse 1.8s ease-in-out infinite}
.nw-hero-title{margin:24px 0 12px;font-family:Georgia,'Times New Roman',serif;font-size:clamp(36px,4.4vw,62px);line-height:.98;letter-spacing:-2px;color:#f3f5ff}
.nw-hero-title span{display:block;background:linear-gradient(95deg,#8aeaff 4%,#b3a4ff 48%,#f2a4ec 92%);-webkit-background-clip:text;background-clip:text;color:transparent}
.nw-hero-description{max-width:470px;color:#aab8d5;font-size:14px;line-height:1.75}
.nw-hero-actions{display:flex;align-items:center;gap:16px;margin-top:19px}
.nw-hero-primary{display:inline-flex;align-items:center;gap:16px;padding:10px 15px;border:1px solid rgba(255,224,173,.48);border-radius:999px;background:linear-gradient(110deg,#f4d5a0,#fff0d2);box-shadow:0 8px 24px rgba(244,193,116,.18);color:#1a1b2b!important;font-size:11px;font-weight:750;text-decoration:none;transition:transform .2s ease,box-shadow .2s ease}
.nw-hero-primary:hover{transform:translateY(-2px);box-shadow:0 12px 30px rgba(244,193,116,.28)}
.nw-hero-secondary{color:#9daac8;font:10px Consolas,monospace;letter-spacing:1px}
.nw-hero-stats{display:flex;gap:26px;margin-top:24px;padding-top:17px;border-top:1px solid rgba(157,179,255,.14)}
.nw-hero-stat strong{display:block;color:#f2f5ff;font:700 22px Consolas,monospace}
.nw-hero-stat span{display:block;margin-top:4px;color:#8292b4;font:9px Consolas,monospace;letter-spacing:1px;text-transform:uppercase}
.nw-hero-visual{position:relative;min-width:0;display:grid;place-items:center}
.nw-hero-visual:before,.nw-hero-visual:after{content:"";position:absolute;width:min(35vw,390px);aspect-ratio:1;border:1px solid rgba(112,234,255,.24);border-radius:50%;transform:rotate(-24deg) scaleY(.34);box-shadow:0 0 22px rgba(112,234,255,.12);animation:nw-orbit 20s linear infinite}
.nw-hero-visual:after{width:min(30vw,330px);border-color:rgba(245,141,224,.28);transform:rotate(25deg) scaleY(.42);animation-direction:reverse;animation-duration:28s}
.nw-hero-art{position:relative;z-index:1;width:min(100%,470px);height:auto;max-height:300px;object-fit:contain;border-radius:22px;filter:drop-shadow(0 12px 34px rgba(94,208,255,.18));mix-blend-mode:screen}
.nw-hero-tag{position:absolute;right:18px;bottom:9px;color:#8ea4c8;font:9px Consolas,monospace;letter-spacing:1.4px}
.nw-home-nav{display:flex;align-items:center;justify-content:flex-end;gap:22px;margin:2px 4px 12px;color:#9eaaca;font-size:11px;letter-spacing:.05em}
.nw-home-nav a{color:#b9c5e1;text-decoration:none;transition:color .2s ease}
.nw-home-nav a:hover{color:#ffe0a3}
.nw-home-nav .nw-nav-brand{margin-right:auto;color:#eef3ff;font-weight:750;letter-spacing:.18em}
.nw-home-nav .nw-nav-pill{padding:8px 14px;border:1px solid rgba(255,218,157,.3);border-radius:999px;background:rgba(255,211,142,.07);color:#ffe2ad}
.nw-section-kicker{margin:4px 0 6px;color:#f4cf92;font:10px Consolas,monospace;letter-spacing:1.8px;text-transform:uppercase}
.nw-section-title{margin:0 0 16px;color:#f4f5ff;font:700 25px Georgia,'Times New Roman',serif;letter-spacing:-.5px}
.nw-services{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px;margin:12px 0 16px}
.nw-service-card{position:relative;overflow:hidden;min-height:155px;padding:17px 16px;border:1px solid rgba(172,187,235,.2);border-radius:18px;background:linear-gradient(145deg,rgba(31,39,67,.78),rgba(16,21,40,.8));box-shadow:0 12px 30px rgba(0,0,0,.16);backdrop-filter:blur(14px);transition:transform .22s ease,border-color .22s ease,box-shadow .22s ease}
.nw-service-card:before{content:"";position:absolute;inset:0 auto auto 0;width:90px;height:1px;background:linear-gradient(90deg,#ffd99b,transparent);opacity:.8}
.nw-service-card:hover{transform:translateY(-3px);border-color:rgba(255,217,155,.42);box-shadow:0 18px 36px rgba(0,0,0,.25)}
.nw-service-icon{display:grid;place-items:center;width:34px;height:34px;margin-bottom:12px;border:1px solid rgba(255,219,164,.24);border-radius:11px;background:linear-gradient(145deg,rgba(255,220,166,.16),rgba(112,234,255,.08));color:#ffe2ad;font-size:16px}
.nw-service-title{margin:0 0 5px;color:#f0f3ff;font-size:13px;font-weight:700}
.nw-service-copy{margin:0;color:#a1aecb;font-size:10px;line-height:1.55}
.nw-home-cta{display:flex;align-items:center;justify-content:space-between;gap:20px;margin:6px 0 24px;padding:16px 19px;border:1px solid rgba(255,218,157,.18);border-radius:18px;background:radial-gradient(ellipse at 100% 0,rgba(245,171,105,.12),transparent 44%),linear-gradient(105deg,rgba(28,34,57,.86),rgba(17,22,41,.83));}
.nw-home-cta strong{display:block;color:#f6f4ff;font:700 17px Georgia,'Times New Roman',serif}
.nw-home-cta span{display:block;margin-top:4px;color:#a3afcb;font-size:11px}
.nw-home-cta .nw-cta-note{color:#ffdfaa;font:10px Consolas,monospace;letter-spacing:1px;white-space:nowrap}
.nw-home-nav{padding:12px 16px;border:1px solid rgba(157,179,255,.15);border-radius:16px;background:rgba(13,18,35,.68);backdrop-filter:blur(16px)}
.nw-hero{min-height:440px;margin:16px 0 42px;padding:42px 46px;border-radius:30px}
.nw-hero-copy{max-width:620px}
.nw-hero-title{font-size:clamp(44px,5.2vw,72px);line-height:.94;letter-spacing:-2.8px}
.nw-hero-description{font-size:15px;max-width:510px}
.nw-hero-primary{padding:12px 18px;border-radius:999px}
.nw-hero-visual{min-height:345px}
.nw-hero-art{max-height:370px;width:min(100%,510px)}
.nw-section-kicker{margin-top:38px;font-size:10px}
.nw-section-title{font-size:30px;margin-bottom:20px}
.nw-services{gap:14px;margin:16px 0 26px}
.nw-service-card{min-height:185px;padding:20px;border-radius:20px}
.nw-service-icon{width:44px;height:44px;border-radius:14px;font-size:19px}
.nw-service-title{font-size:15px}
.nw-service-copy{font-size:12px;line-height:1.65}
.nw-proof-strip{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));margin:24px 0 46px;padding:18px 12px;border:1px solid rgba(255,218,157,.2);border-radius:20px;background:linear-gradient(100deg,rgba(22,29,51,.9),rgba(35,26,55,.82));box-shadow:0 16px 40px rgba(0,0,0,.2)}
.nw-proof-item{padding:4px 20px;border-right:1px solid rgba(176,188,226,.14)}
.nw-proof-item:last-child{border:0}
.nw-proof-item strong{display:block;color:#f4f5ff;font:700 25px Georgia,'Times New Roman',serif}
.nw-proof-item span{display:block;margin-top:5px;color:#9eaccb;font-size:11px}
.nw-feature-card{position:relative;overflow:hidden;min-height:200px;padding:20px;border:1px solid rgba(172,187,235,.19);border-radius:20px;background:linear-gradient(145deg,rgba(29,37,63,.9),rgba(14,20,38,.88));box-shadow:0 14px 34px rgba(0,0,0,.16);backdrop-filter:blur(14px)}
.nw-feature-card:after{content:"";position:absolute;inset:auto -20px -44px auto;width:130px;height:130px;border:1px solid rgba(112,234,255,.14);border-radius:50%;box-shadow:0 0 0 14px rgba(112,234,255,.025),0 0 0 29px rgba(165,139,255,.025)}
.nw-feature-index{color:#ffdfa5;font:10px Consolas,monospace;letter-spacing:1.5px}
.nw-feature-card h3{margin:16px 0 8px;color:#f2f4ff;font:700 20px Georgia,'Times New Roman',serif}
.nw-feature-card p{max-width:290px;min-height:56px;margin:0;color:#a4b0cd;font-size:12px;line-height:1.65}
.nw-feature-visual{height:34px;margin-top:16px;display:flex;align-items:flex-end;gap:6px}
.nw-feature-visual i{display:block;width:11px;border-radius:5px 5px 2px 2px;background:linear-gradient(180deg,#80eaff,#8d7cff);box-shadow:0 0 14px rgba(112,234,255,.2)}
.nw-feature-visual i:nth-child(1){height:13px}.nw-feature-visual i:nth-child(2){height:24px}.nw-feature-visual i:nth-child(3){height:18px}.nw-feature-visual i:nth-child(4){height:30px}.nw-feature-visual i:nth-child(5){height:21px}.nw-feature-visual i:nth-child(6){height:34px}
.nw-feature-label{margin-left:8px;color:#8494b5;font:9px Consolas,monospace;letter-spacing:1px}
.nw-home-cta{margin:28px 0 44px;padding:23px 26px;border-radius:20px}
.nw-home-cta strong{font-size:20px}
.nw-home-cta span{font-size:12px}
@keyframes nw-pulse{50%{opacity:.45;box-shadow:0 0 5px #69f4cf}}
@keyframes nw-orbit{to{rotate:360deg}}
@keyframes nw-drift{to{transform:rotate(343deg)}}
@media(max-width:850px){.nw-hero{grid-template-columns:1fr;padding:25px;gap:8px;min-height:0}.nw-hero-visual{min-height:220px}.nw-hero-art{max-height:270px}.nw-hero-title{font-size:42px}.nw-hero-stats{gap:18px}.nw-services{grid-template-columns:repeat(2,minmax(0,1fr))}.nw-home-nav{gap:12px;flex-wrap:wrap}.nw-proof-strip{grid-template-columns:repeat(2,minmax(0,1fr));row-gap:18px}.nw-proof-item:nth-child(2){border:0}}
@media(max-width:520px){.nw-services{grid-template-columns:1fr}.nw-home-cta{align-items:flex-start;flex-direction:column}.nw-home-nav a:not(.nw-nav-brand):not(.nw-nav-pill){display:none}.nw-proof-strip{grid-template-columns:repeat(2,minmax(0,1fr));padding:15px 8px}.nw-proof-item{padding:4px 12px}.nw-proof-item strong{font-size:21px}.nw-feature-card{min-height:180px}}
@media(prefers-reduced-motion:reduce){.nw-hero:before,.nw-live-dot,.nw-hero-visual:before,.nw-hero-visual:after{animation:none}}
footer{visibility:hidden}
</style>
""", unsafe_allow_html=True)

# Supabase Auth owns account credentials; this app never stores raw passwords.
supabase_config = get_supabase_config()
if not supabase_config:
    st.error("Supabase параметрлері табылмады. `.streamlit/secrets.toml` файлына жоба URL-і мен publishable key мәндерін енгізіңіз.")
    st.code('[supabase]\nurl = "https://YOUR_PROJECT.supabase.co"\npublishable_key = "sb_publishable_..."', language="toml")
    st.stop()

try:
    if "supabase_client" not in st.session_state:
        st.session_state.supabase_client = create_supabase_client(*supabase_config)
    supabase = st.session_state.supabase_client
except Exception as exc:
    st.error(f"Supabase-пен байланыс орнатылмады: {exc}")
    st.stop()

if "supabase_user" not in st.session_state:
    st.session_state.supabase_user = None

if not st.session_state.supabase_user:
    chosen_language = st.selectbox("Тіл / Язык / Language", list(LANGS), index=list(LANGS.values()).index(lang_code), key="auth_language")
    if LANGS[chosen_language] != lang_code:
        st.session_state.language = LANGS[chosen_language]
        st.rerun()
    st.markdown("<div class='nw-kicker'>NIGHTWATCH · ҚАУІПСІЗ КІРУ</div>", unsafe_allow_html=True)
    st.markdown("<div class='nw-title'>Қош келдіңіз</div><div class='nw-sub'>Жалғастыру үшін аккаунтқа кіріңіз немесе жаңасын жасаңыз.</div>", unsafe_allow_html=True)
    if st.session_state.get("auth_notice"):
        st.success(st.session_state.pop("auth_notice"))
    login_tab, signup_tab, recovery_tab = st.tabs(["Кіру", "Тіркелу", "Құпиясөзді ұмыттыңыз ба?"])
    with login_tab:
        with st.form("login_form"):
            login_email = st.text_input("Электрондық пошта", key="login_email")
            login_password = st.text_input("Құпиясөз", type="password", key="login_password")
            login_submit = st.form_submit_button("Кіру", type="primary", use_container_width=True)
        if login_submit:
            try:
                response = supabase.auth.sign_in_with_password({"email": login_email.strip().lower(), "password": login_password})
                user = response.user
                if user is None:
                    st.error("Пошта немесе құпиясөз қате.")
                else:
                    st.session_state.supabase_user = {"id": user.id, "email": user.email}
                    try:
                        log_activity(supabase, "login")
                    except Exception:
                        st.warning("Жүйеге кірдіңіз, бірақ кіру журналын жазу мүмкін болмады. `supabase_schema.sql` SQL Editor-де орындалғанын тексеріңіз.")
                    st.rerun()
            except Exception:
                st.error("Кіру орындалмады. Пошта мен құпиясөзді тексеріңіз немесе электрондық поштаңызды растаңыз.")
    with signup_tab:
        with st.form("signup_form"):
            signup_email = st.text_input("Электрондық пошта", key="signup_email")
            signup_password = st.text_input("Құпиясөз (кемінде 10 таңба)", type="password", key="signup_password")
            signup_confirm = st.text_input("Құпиясөзді қайталаңыз", type="password", key="signup_confirm")
            signup_submit = st.form_submit_button("Аккаунт жасау", type="primary", use_container_width=True)
        if signup_submit:
            error = validate_signup(signup_email, signup_password, signup_confirm)
            if error:
                st.error(error)
            else:
                try:
                    response = supabase.auth.sign_up({"email": signup_email.strip().lower(), "password": signup_password})
                    if response.session and response.user:
                        st.session_state.supabase_user = {"id": response.user.id, "email": response.user.email}
                        try:
                            log_activity(supabase, "login")
                        except Exception:
                            pass
                        st.rerun()
                    st.session_state.auth_notice = "Аккаунт жасалды. Электрондық поштаға келген сілтемемен оны растаңыз, содан кейін кіріңіз."
                    st.rerun()
                except Exception:
                    st.error("Аккаунт жасау орындалмады. Бұл пошта тіркелген болуы мүмкін немесе email растамасы күтіліп тұр.")
    with recovery_tab:
        st.write("Поштаңызға қалпына келтіру коды жіберіледі. Кодты енгізіп, жаңа құпиясөз орнатыңыз.")
        with st.form("recovery_request_form"):
            recovery_email = st.text_input("Электрондық пошта", key="recovery_email")
            send_recovery = st.form_submit_button("Қалпына келтіру кодын жіберу", type="primary", use_container_width=True)
        if send_recovery:
            try:
                supabase.auth.reset_password_for_email(recovery_email.strip().lower())
                st.session_state.recovery_sent = True
                st.success("Егер бұл пошта аккаунтқа тіркелген болса, қалпына келтіру хаты жіберілді.")
            except Exception:
                st.error("Хатты жіберу мүмкін болмады. Пошта мекенжайын тексеріп, кейін қайталап көріңіз.")
        if st.session_state.get("recovery_sent"):
            with st.form("recovery_finish_form"):
                recovery_code = st.text_input("Email-дегі қалпына келтіру коды", key="recovery_code")
                new_password = st.text_input("Жаңа құпиясөз (кемінде 10 таңба)", type="password", key="recovery_new_password")
                finish_recovery = st.form_submit_button("Жаңа құпиясөзді сақтау", type="primary", use_container_width=True)
            if finish_recovery:
                if len(new_password) < 10:
                    st.error("Құпиясөз кемінде 10 таңбадан тұруы керек.")
                else:
                    try:
                        supabase.auth.verify_otp({"email": st.session_state.get("recovery_email", "").strip().lower(), "token": recovery_code.strip(), "type": "recovery"})
                        supabase.auth.update_user({"password": new_password})
                        st.session_state.recovery_sent = False
                        st.success("Құпиясөз жаңартылды. Енді кіре аласыз.")
                    except Exception:
                        st.error("Код жарамсыз немесе мерзімі өткен. Жаңа код сұратыңыз.")
    st.stop()

@st.cache_data(show_spinner=False)
def make_demo_data(n: int = 1800) -> pd.DataFrame:
    """Create clearly labelled synthetic flows so the app works before a CSV is uploaded."""
    rng = np.random.default_rng(24)
    y = rng.binomial(1, .16, n)
    duration = np.where(y == 1, rng.lognormal(1.1, .9, n), rng.lognormal(.0, .7, n))
    packets = np.where(y == 1, rng.poisson(180, n), rng.poisson(42, n))
    byte_count = np.where(y == 1, rng.lognormal(10.7, 1.0, n), rng.lognormal(8.8, 1.0, n))
    rate = packets / np.maximum(duration, .01)
    src_bytes = byte_count * rng.uniform(.25, .8, n)
    dst_bytes = byte_count - src_bytes
    flow_count = np.where(y == 1, rng.poisson(95, n), rng.poisson(24, n))
    protocol_type = rng.choice([0, 1, 2], n, p=[.72, .24, .04])
    return pd.DataFrame({"Flow Duration": duration, "Total Fwd Packets": packets,
                         "Flow Bytes/s": byte_count / np.maximum(duration, .01),
                         "Flow Packets/s": rate,
                         "Average Packet Size": byte_count / np.maximum(packets, 1),
                         "src_bytes": src_bytes, "dst_bytes": dst_bytes,
                         "count": flow_count, "protocol_type": protocol_type,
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
                      font=dict(family="Segoe UI, sans-serif", color="#c3cde5", size=12),
                      margin=dict(l=8, r=8, t=12, b=8), legend=dict(font=dict(color="#c3cde5")))
    fig.update_xaxes(gridcolor="rgba(168,187,230,.12)", zerolinecolor="rgba(168,187,230,.12)", color="#aebbd8")
    fig.update_yaxes(gridcolor="rgba(168,187,230,.12)", zerolinecolor="rgba(168,187,230,.12)", color="#aebbd8")
    return fig

def go_to_page(target):
    """Navigate from a home-page service card using the existing sidebar radio."""
    st.session_state["nav_page"] = target

with st.sidebar:
    chosen_language = st.selectbox("Тіл / Язык / Language", list(LANGS), index=list(LANGS.values()).index(lang_code), key="app_language")
    if LANGS[chosen_language] != lang_code:
        st.session_state.language = LANGS[chosen_language]
        st.rerun()
    st.markdown("<div style='display:flex;align-items:center;gap:10px;margin:8px 2px 28px'><div style='background:linear-gradient(135deg,#ff62c7,#9462f6);border-radius:12px;width:36px;height:36px;display:grid;place-items:center;color:white;font-size:20px'>◈</div><div><b style='font-size:16px;letter-spacing:1px'>NIGHTWATCH</b><br><span style='font-size:10px;letter-spacing:1px;color:#9e85ac'>ЖЕЛІ ҚАУІПСІЗДІГІ</span></div></div>", unsafe_allow_html=True)
    st.caption(f"Аккаунт: {st.session_state.supabase_user['email']}")
    if st.button("Шығу", use_container_width=True):
        try:
            log_activity(supabase, "logout")
        except Exception:
            pass
        try:
            supabase.auth.sign_out()
        finally:
            st.session_state.supabase_user = None
        st.rerun()
    st.caption("БАСҚАРУ ПАНЕЛІ")
    page_ids = ["Басты бет", "Анықтау", "Қолмен тексеру", "Тірі симуляция", "Модельдер", "Деректер зертханасы", "Жоба жайлы"]
    selected_page = st.radio("Бөлімді таңда", page_ids, format_func=tr, label_visibility="collapsed", key="nav_page")
    page = selected_page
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

@st.cache_resource
def demo_detector():
    sample = make_demo_data(3000)
    features = ["Flow Duration", "Total Fwd Packets", "Flow Bytes/s", "Flow Packets/s", "Average Packet Size", "src_bytes", "dst_bytes", "count", "protocol_type"]
    X = sample[features].replace([np.inf, -np.inf], np.nan)
    X = X.fillna(X.median()).fillna(0)
    y = (sample["Label"] == "Шабуыл").astype(int)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=.25, random_state=42, stratify=y)
    model = RandomForestClassifier(n_estimators=120, class_weight="balanced", random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)
    return model, features, X_test, y_test

if page in {"Анықтау", "Қолмен тексеру", "Тірі симуляция"}:
    detector, detector_features, eval_X, eval_y = demo_detector()
    st.markdown(f"<div class='nw-kicker'>NIGHTWATCH · {page.upper()}</div>", unsafe_allow_html=True)
    st.markdown(f"<div class='nw-title'>{page}</div><div class='nw-sub'>Оқу мақсатындағы синтетикалық желі ағындары негізінде жұмыс істейтін демонстрация.</div>", unsafe_allow_html=True)
    if page == "Анықтау":
        st.write("CSV файлын жүктеңіз немесе дайын тест дерегін қолданыңыз. Модель әр жолға аномалия ықтималдығын есептейді.")
        test_threshold = st.slider("Аномалия шегі", 0.05, 0.95, 0.50, 0.01, key="detect_threshold")
        eval_prob = detector.predict_proba(eval_X)[:, 1]
        eval_pred = (eval_prob >= test_threshold).astype(int)
        pcol, rcol = st.columns(2)
        pcol.metric("Precision", f"{precision_score(eval_y, eval_pred, zero_division=0):.1%}")
        rcol.metric("Recall", f"{recall_score(eval_y, eval_pred, zero_division=0):.1%}")
        st.caption("Precision пен Recall осы демоның белгіленген тест бөлігінен есептеледі.")
        use_demo = st.button("Дайын тест деректерін қолдану", type="primary")
        if use_demo:
            input_df = make_demo_data(160).drop(columns="Label")
        elif uploaded:
            try:
                input_df, _, _ = read_csv_bytes(uploaded.getvalue())
                input_df = input_df.drop(columns=[c for c in input_df.columns if c.lower() in {"label", "class", "attack", "target"}], errors="ignore")
            except Exception as exc:
                st.error(f"CSV оқу қатесі: {exc}"); input_df = None
        else:
            input_df = None
            st.info("Дайын деректі қолдану батырмасын басыңыз немесе сол жақтан CSV жүктеңіз.")
        if input_df is not None:
            numeric_input = input_df.select_dtypes(include=np.number).copy()
            # Accept demo features directly; for other numeric CSVs, map the first columns and report the fallback.
            if not set(detector_features).issubset(numeric_input.columns):
                st.warning("Жүктелген CSV бағандары демо моделінің белгілеріне сәйкес келмейді. Алғашқы сандық бағандар сәйкестендіріліп көрсетіледі; мағыналы бағалау үшін демо деректі не осы белгілері бар файлды қолданыңыз.")
                mapped = pd.DataFrame(index=numeric_input.index)
                for i, feature in enumerate(detector_features):
                    mapped[feature] = numeric_input.iloc[:, i] if i < numeric_input.shape[1] else 0
                numeric_input = mapped
            model_input = numeric_input[detector_features].replace([np.inf, -np.inf], np.nan).fillna(eval_X.median()).fillna(0)
            probs = detector.predict_proba(model_input)[:, 1]
            result = input_df.copy()
            result["Болжам"] = np.where(probs >= test_threshold, "Anomaly", "Normal")
            result["Аномалия ықтималдығы (%)"] = (probs * 100).round(2)
            st.dataframe(result.style.apply(lambda row: ["background-color: rgba(255,75,110,.22)"] * len(row) if row["Болжам"] == "Anomaly" else [""] * len(row), axis=1), use_container_width=True, height=440)
            st.download_button("Нәтижені CSV ретінде жүктеу", result.to_csv(index=False).encode("utf-8-sig"), "nightwatch_predictions.csv", "text/csv")
    elif page == "Қолмен тексеру":
        st.write("Негізгі белгілерді енгізіп, ағынды тексеріңіз.")
        examples = {"Қалыпты трафик мысалы": [1.2, 38, 9000, 32, 240, 5000, 4000, 22, "tcp"], "DDoS мысалы": [5.5, 220, 85000, 45, 380, 70000, 15000, 160, "tcp"], "Port scan мысалы": [0.2, 180, 1100, 900, 12, 900, 200, 120, "icmp"]}
        ec = st.columns(3)
        widget_keys = ["sc_duration", "sc_packets", "sc_bytes", "sc_packets_s", "sc_avg", "sc_src", "sc_dst", "sc_count", "sc_protocol"]
        for i, (label, vals) in enumerate(examples.items()):
            if ec[i].button(label):
                st.session_state["single_values"] = vals
                for key, value in zip(widget_keys, vals):
                    st.session_state[key] = value
        values = st.session_state.get("single_values", [1.0, 40, 8000, 40, 200, 4500, 3500, 20, "tcp"])
        with st.form("single_check"):
            c1,c2,c3 = st.columns(3)
            duration = c1.number_input("duration (сек)", 0.0, value=float(values[0]), key="sc_duration")
            packets = c2.number_input("Total Fwd Packets", 0, value=int(values[1]), key="sc_packets")
            bytes_s = c3.number_input("Flow Bytes/s", 0.0, value=float(values[2]), key="sc_bytes")
            packets_s = c1.number_input("Flow Packets/s", 0.0, value=float(values[3]), key="sc_packets_s")
            avg_size = c2.number_input("Average Packet Size", 0.0, value=float(values[4]), key="sc_avg")
            src = c1.number_input("src_bytes", 0.0, value=float(values[5]), key="sc_src")
            dst = c2.number_input("dst_bytes", 0.0, value=float(values[6]), key="sc_dst")
            count = c3.number_input("count", 0, value=int(values[7]), key="sc_count")
            protocol = c1.selectbox("protocol_type", ["tcp", "udp", "icmp"], index=["tcp", "udp", "icmp"].index(values[8]), key="sc_protocol")
            threshold = c3.slider("Шек", 0.05, 0.95, 0.5, 0.01, key="single_threshold")
            checked = st.form_submit_button("Тексеру", type="primary")
        if checked:
            protocol_code = {"tcp": 0, "udp": 1, "icmp": 2}[protocol]
            row = pd.DataFrame([[duration, packets, bytes_s, packets_s, avg_size, src, dst, count, protocol_code]], columns=detector_features)
            probability = detector.predict_proba(row)[0, 1]
            if probability >= threshold:
                st.error(f"🚨 Аномалия · ықтималдығы {probability:.1%}")
            else:
                st.success(f"✅ Қалыпты · аномалия ықтималдығы {probability:.1%}")
    else:
        st.write("Старт басылғанда тест ағындары секунд сайын келіп, соңғы оқиғалар журналға жазылады.")
        if st.button("▶ Старт", type="primary"):
            chart = st.empty(); log = st.empty(); alert = st.empty()
            rng = np.random.default_rng()
            total = 0; points = []; events = []
            for tick in range(20):
                batch = make_demo_data(1)
                row = batch[detector_features]
                probability = float(detector.predict_proba(row)[0, 1])
                anomaly = probability >= .5
                total += int(anomaly); points.append({"Уақыт (сек)": tick + 1, "Аномалия саны": total})
                events.insert(0, {"Уақыт": f"{tick+1:02d} сек", "Нәтиже": "🚨 Anomaly" if anomaly else "✅ Normal", "Ықтималдық": f"{probability:.1%}"})
                chart.plotly_chart(style_fig(px.line(pd.DataFrame(points), x="Уақыт (сек)", y="Аномалия саны", markers=True), 260), use_container_width=True)
                log.dataframe(pd.DataFrame(events[:10]), use_container_width=True, hide_index=True)
                if anomaly:
                    alert.error(f"Аномалия анықталды · {probability:.1%}")
                time.sleep(1)
            # Export the full simulation history; the on-screen table remains limited to 10 latest events.
            from reportlab.lib import colors
            from reportlab.lib.enums import TA_CENTER
            from reportlab.lib.pagesizes import A4
            from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
            from reportlab.lib.units import mm
            from reportlab.pdfbase import pdfmetrics
            from reportlab.pdfbase.ttfonts import TTFont
            from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle

            pdf_buffer = io.BytesIO()
            pdf_doc = SimpleDocTemplate(pdf_buffer, pagesize=A4, rightMargin=18*mm, leftMargin=18*mm, topMargin=18*mm, bottomMargin=18*mm)
            font_candidates = [Path("C:/Windows/Fonts/arial.ttf"), Path("C:/Windows/Fonts/calibri.ttf"),
                               Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
                               Path("/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf")]
            body_font = "Helvetica"
            for font_path in font_candidates:
                if font_path.exists():
                    try:
                        pdfmetrics.registerFont(TTFont("NightwatchUnicode", str(font_path)))
                        body_font = "NightwatchUnicode"
                        break
                    except Exception:
                        pass
            styles = getSampleStyleSheet()
            title_style = ParagraphStyle("NightwatchTitle", parent=styles["Title"], fontName=body_font, fontSize=17, leading=22, alignment=TA_CENTER, textColor=colors.HexColor("#263b70"))
            body_style = ParagraphStyle("NightwatchBody", parent=styles["Normal"], fontName=body_font, fontSize=9, leading=13)
            pdf_story = [Paragraph("NIGHTWATCH — Тірі симуляция журналы", title_style), Spacer(1, 5*mm),
                         Paragraph(f"Құрылған уақыты: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", body_style),
                         Paragraph(f"Оқиға саны: {len(events)} · Аномалия саны: {total}", body_style), Spacer(1, 5*mm)]
            table_rows = [["Уақыт", "Нәтиже", "Ықтималдық"]]
            table_rows.extend([[event["Уақыт"], "АНОМАЛИЯ" if "Anomaly" in event["Нәтиже"] else "Қалыпты", event["Ықтималдық"]] for event in reversed(events)])
            pdf_table = Table(table_rows, colWidths=[35*mm, 75*mm, 40*mm], repeatRows=1)
            pdf_table_style = [
                ("FONTNAME", (0, 0), (-1, -1), body_font), ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#24375e")), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f2f5fb")]),
                ("GRID", (0, 0), (-1, -1), .35, colors.HexColor("#c8d0df")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("TOPPADDING", (0, 0), (-1, -1), 7),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
            ]
            for row_index, event in enumerate(reversed(events), start=1):
                if "Anomaly" in event["Нәтиже"]:
                    pdf_table_style.extend([
                        ("BACKGROUND", (0, row_index), (-1, row_index), colors.HexColor("#fff0f2")),
                        ("TEXTCOLOR", (1, row_index), (1, row_index), colors.HexColor("#b4233d")),
                    ])
            pdf_table.setStyle(TableStyle(pdf_table_style))
            pdf_story.append(pdf_table)
            pdf_doc.build(pdf_story)
            st.session_state["live_pdf_bytes"] = pdf_buffer.getvalue()
            st.session_state["live_pdf_name"] = f"nightwatch_live_log_{datetime.now():%Y%m%d_%H%M%S}.pdf"
        if st.session_state.get("live_pdf_bytes"):
            st.download_button("📄 Журналды PDF ретінде сақтау", st.session_state["live_pdf_bytes"],
                               file_name=st.session_state["live_pdf_name"], mime="application/pdf")
    st.stop()

if page == "Басты бет":
    st.markdown("<div class='nw-kicker'>NIGHTWATCH · ЖЕЛІ ҚАУІПСІЗДІГІ</div>", unsafe_allow_html=True)
elif page == "Деректер зертханасы":
    st.markdown("<div class='nw-kicker'>NIGHTWATCH · ДЕРЕКТЕР</div>", unsafe_allow_html=True)
    st.markdown("<div class='nw-title'>Деректер зертханасы</div><div class='nw-sub'>Файлдың жолдарын, бағандарын және бос ұяшықтарын тексеріңіз.</div>", unsafe_allow_html=True)
elif page == "Модельдер":
    st.markdown("<div class='nw-kicker'>NIGHTWATCH · МОДЕЛЬДЕР</div>", unsafe_allow_html=True)
    st.markdown("<div class='nw-title'>Модельдерді салыстыру</div><div class='nw-sub'>Сапа өлшемдерін, шатасу матрицасын және белгілердің маңызын қараңыз.</div>", unsafe_allow_html=True)
else:
    st.markdown("<div class='nw-kicker'>NIGHTWATCH · ЖОБА</div>", unsafe_allow_html=True)
    st.markdown("<div class='nw-title'>Жоба туралы</div><div class='nw-sub'>Жобаның мақсаты, дерек көзі және модельдердің шектеулері.</div>", unsafe_allow_html=True)
st.markdown(f"<div style='margin:12px 0 16px'><span class='nw-chip'>◉ ДЕРЕК КӨЗІ · {escape(data_origin)}</span></div>", unsafe_allow_html=True)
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

if page == "Басты бет":
    st.markdown(f"""
    <nav class="nw-home-nav" aria-label="Басты бет навигациясы">
      <a class="nw-nav-brand" href="#nw-top">◈ NIGHTWATCH</a>
      <a href="#nw-services">Қызметтер</a>
      <a href="#nw-projects">Зерттеу бөлімдері</a>
      <a href="#nw-about">Жоба туралы</a>
      <a class="nw-nav-pill" href="#nw-overview">Талдауды бастау ↗</a>
    </nav>
    <div id="nw-top"></div>
    <section class="nw-hero">
      <div class="nw-hero-copy">
        <div class="nw-hero-kicker"><span class="nw-live-dot"></span> NIGHTWATCH · ЖЕЛІ ҚАУІПСІЗДІГІ ЗЕРТХАНАСЫ</div>
        <div class="nw-hero-title">Желі трафигін<br><span>жаңа қырынан зертте.</span></div>
        <div class="nw-hero-description">Әр қосылымның өз ізі бар. Деректерді зерттеп, машиналық оқыту модельдерін салыстырып, күмәнді ағындарды интерактивті панельден талдаңыз.</div>
        <div class="nw-hero-actions"><a class="nw-hero-primary" href="#nw-overview">Зерттеуді бастау <span>↗</span></a><span class="nw-hero-secondary">ДЕРЕК · МОДЕЛЬ · ТАЛДАУ</span></div>
        <div class="nw-hero-stats">
          <div class="nw-hero-stat"><strong>01</strong><span>CSV дерек көзі</span></div>
          <div class="nw-hero-stat"><strong>03</strong><span>салыстырмалы модель</span></div>
          <div class="nw-hero-stat"><strong>∞</strong><span>зерттеу мүмкіндігі</span></div>
        </div>
      </div>
      <div class="nw-hero-visual">
        <img class="nw-hero-art" alt="Голографиялық планетадағы желі ағындары" src="data:image/svg+xml;base64,{hero_b64}">
        <div class="nw-hero-tag">N/W · ЖЕЛІ АҒЫНДАРЫ · 01</div>
      </div>
    </section>
    <div id="nw-services"></div>
    """, unsafe_allow_html=True)
    st.markdown("<div class='nw-section-kicker'>БІР ПАНЕЛЬДЕГІ ҚҰРАЛДАР</div><h2 class='nw-section-title'>Трафикті толық зерттеуге арналған мүмкіндіктер</h2>", unsafe_allow_html=True)
    service_cols = st.columns(4, gap="small")
    service_cards = [
        ("◌", "Деректерді зерттеу", "CSV сапасын, бос мәндерді, белгілер мен кластарды EDA арқылы шолу.", "Деректер зертханасы"),
        ("✳", "ML модельдері", "Random Forest пен Gradient Boosting нәтижелерін салыстырып бағалау.", "Модельдер"),
        ("⌁", "Аномалияны табу", "Күмәнді ағындарды белгілеп, ықтималдығы мен белгілерін тексеру.", "Анықтау"),
        ("◎", "Қолмен тексеру", "Бір желілік ағынның параметрлерін енгізіп, модельдің жауабын көру.", "Қолмен тексеру"),
    ]
    for col, (icon, title, copy, target) in zip(service_cols, service_cards):
        with col:
            st.markdown(f"<article class='nw-service-card'><div class='nw-service-icon'>{icon}</div><h3 class='nw-service-title'>{title}</h3><p class='nw-service-copy'>{copy}</p></article>", unsafe_allow_html=True)
            st.button(f"{title} →", key=f"home_go_{target}", use_container_width=True, on_click=go_to_page, args=(target,))
    st.markdown(f"""
    <div class="nw-proof-strip" aria-label="Жоба көрсеткіштері">
      <div class="nw-proof-item"><strong>{len(df):,}</strong><span>қазір талдаудағы ағын</span></div>
      <div class="nw-proof-item"><strong>{df.shape[1]:02d}</strong><span>дерек белгісі</span></div>
      <div class="nw-proof-item"><strong>03</strong><span>жіктеу моделі</span></div>
      <div class="nw-proof-item"><strong>02</strong><span>анықтау тәсілі</span></div>
    </div>
    <div id="nw-projects"></div>
    <div class="nw-section-kicker">ЖОБАНЫҢ ЗЕРТТЕУ БӨЛІМДЕРІ</div>
    <h2 class="nw-section-title">Бір дерек. Үш түрлі талдау бағыты.</h2>
    """, unsafe_allow_html=True)
    feature_cols = st.columns(3, gap="medium")
    features = [
        ("01 / EDA", "Дерек картасы", "Баған, класс, бос мән және желі белгілерінің үлестірімін бір жерден зерттеңіз.", "Деректер зертханасы"),
        ("02 / MACHINE LEARNING", "Модельдер жарысы", "Бастапқы үлгіні Random Forest және Gradient Boosting нәтижелерімен салыстырыңыз.", "Модельдер"),
        ("03 / ANOMALY RADAR", "Ағын радары", "Белгіленген деректе классты болжаңыз немесе белгісіз ағыннан аномалияға ұқсасын табыңыз.", "Анықтау"),
    ]
    for col, (index, title, copy, target) in zip(feature_cols, features):
        with col:
            st.markdown(f"<article class='nw-feature-card'><div class='nw-feature-index'>{index}</div><h3>{title}</h3><p>{copy}</p><div class='nw-feature-visual'>{''.join('<i></i>' for _ in range(6))}<span class='nw-feature-label'>FLOW SIGNAL</span></div></article>", unsafe_allow_html=True)
            st.button("Бөлімді ашу ↗", key=f"home_feature_{target}", use_container_width=True, on_click=go_to_page, args=(target,))
    st.markdown("<section class='nw-home-cta' id='nw-about'><div><strong>Көрсеткіштерді қараңыз. Үлгілерді салыстырыңыз. Қорытындыны өзіңіз тексеріңіз.</strong><span>Демо дерекпен бірден бастаңыз немесе сол жақ панельден желілік ағын CSV файлын жүктеңіз.</span></div><div class='nw-cta-note'>ЗЕРТТЕ · САЛЫСТЫР · ТЕКСЕР</div></section><div id='nw-overview'></div>", unsafe_allow_html=True)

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
if page == "Басты бет":
    if has_label:
        normal_set = {"BENIGN", "BENIGN TRAFFIC", "NORMAL", "NORMAL TRAFFIC", "0", "ҚАЛЫПТЫ"}
        label_text = df[label_col].fillna("Белгісіз").astype(str)
        normal_name = next((v for v in label_text.unique() if v.strip().upper() in normal_set), None)
        anomaly_count = int((label_text != normal_name).sum()) if normal_name else 0
        anomaly_ratio = anomaly_count / max(len(df), 1)
        s1.metric("Барлық жазба", f"{len(df):,}")
        s2.metric("Аномалия саны", f"{anomaly_count:,}")
        s3.metric("Аномалия үлесі", f"{anomaly_ratio:.1%}")
        s4.metric("F1 / Recall", "Талдаудан кейін")
    else:
        s1.metric("Барлық жазба", f"{len(df):,}")
        s2.metric("Аномалия саны", "Талдаудан кейін")
        s3.metric("Аномалия үлесі", "Талдаудан кейін")
        s4.metric("F1 / Recall", "Белгі жоқ")
else:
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
            if page == "Басты бет":
                if normal_name:
                    pie = pd.DataFrame({"Күй": ["Қалыпты", "Аномалия"], "Саны": [int((label_text == normal_name).sum()), anomaly_count]})
                    pie_fig = px.pie(pie, names="Күй", values="Саны", hole=.58, color="Күй", color_discrete_map={"Қалыпты":"#5de0c7", "Аномалия":"#ff62c7"})
                    st.plotly_chart(style_fig(pie_fig, 250), use_container_width=True)
                else:
                    st.info("Қалыпты/аномалия pie графигі үшін BENIGN, NORMAL не Қалыпты деп аталатын класс керек.")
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
                    try:
                        probabilities = model.predict_proba(Xte)
                        auc = roc_auc_score(yte, probabilities[:, 1]) if len(enc.classes_) == 2 else roc_auc_score(yte, probabilities, multi_class="ovr", average="macro", labels=np.arange(len(enc.classes_)))
                    except (ValueError, AttributeError):
                        auc = np.nan
                    results.append({"Модель":name,"Accuracy":accuracy_score(yte,pred),"Precision":precision_score(yte,pred,average="macro",zero_division=0),"Recall":recall_score(yte,pred,average="macro",zero_division=0),"F1":f1_score(yte,pred,average="macro",zero_division=0),"ROC-AUC":auc,"Оқыту, сек":round(timings[name],2)})
                    progress.progress((i+1)/len(models))
                res=pd.DataFrame(results).sort_values("F1",ascending=False)
                st.success(f"Модельдерді салыстыру аяқталды. Тексерілген жол: {len(Xte):,}.")
                st.dataframe(res.style.format({c:"{:.3f}" for c in ["Accuracy","Precision","Recall","F1","ROC-AUC"]}),use_container_width=True,hide_index=True)
                score_fig = px.bar(res, x="F1", y="Модель", orientation="h", color="F1",
                                   text="F1", color_continuous_scale=[[0,"#8060b5"],[1,"#e452b5"]],
                                   title="Тест жиынындағы F1 салыстыруы")
                score_fig.update_traces(texttemplate="%{text:.3f}", textposition="outside")
                score_fig.update_layout(coloraxis_showscale=False, yaxis={"categoryorder":"total ascending"})
                st.plotly_chart(style_fig(score_fig, 260), use_container_width=True)
                st.download_button("Салыстыру кестесін жүктеу", res.to_csv(index=False).encode("utf-8-sig"),
                                   file_name="nightwatch_model_comparison.csv", mime="text/csv")
                chosen=st.selectbox("Нәтижесін және күдікті болжамдарын қарайтын модель",list(models.keys()),index=list(models.keys()).index(res.iloc[0]["Модель"]))
                selected_model = models[chosen]
                mc1, mc2 = st.columns(2)
                mc1.metric("Таңдалған модель · F1", f"{f1_score(yte, predictions[chosen], average='macro', zero_division=0):.3f}")
                mc2.metric("Таңдалған модель · Recall", f"{recall_score(yte, predictions[chosen], average='macro', zero_division=0):.3f}")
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
                if len(enc.classes_) == 2 and hasattr(selected_model, "predict_proba"):
                    selected_probs = selected_model.predict_proba(Xte)[:, 1]
                    fpr, tpr, _ = roc_curve(yte, selected_probs)
                    roc_fig = go.Figure()
                    roc_fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"ROC-AUC {roc_auc_score(yte, selected_probs):.3f}", line=dict(color="#ff62c7", width=3)))
                    roc_fig.add_trace(go.Scatter(x=[0,1], y=[0,1], mode="lines", name="Кездейсоқ деңгей", line=dict(color="#8793b0", dash="dash")))
                    roc_fig.update_layout(title="ROC қисығы · оң класс аномалия деп қаралады", xaxis_title="False Positive Rate", yaxis_title="True Positive Rate")
                    st.plotly_chart(style_fig(roc_fig, 320), use_container_width=True)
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




