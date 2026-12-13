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
from nightwatch_sqlite import (ADMIN_EMAIL, authenticate, create_user, delete_upload, log_activity,
                               admin_snapshot, fetch_upload, set_blocked, store_upload,
                               validate_signup)

st.set_page_config(page_title="DAAQ | Желі қауіпсіздігі", page_icon="◈", layout="wide")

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

# DAAQ: қауіпсіздік платформасының визуалды жүйесі.
st.markdown("""
<style>
:root{--ink:#251a38;--muted:#766a86;--line:#eee2f1;--panel:rgba(255,255,255,.82);--cyan:#d46bc5;--violet:#8b5fc8;--pink:#e56cab}
html,body,[class*="css"]{font-family:'Segoe UI',Arial,sans-serif;color:var(--ink)}
.stApp{background:radial-gradient(ellipse at 78% 7%,rgba(197,156,235,.3),transparent 27%),radial-gradient(ellipse at 20% 20%,rgba(242,178,220,.25),transparent 29%),linear-gradient(180deg,#fcf8ff,#f8f1fb 56%,#fff8fb);color:var(--ink)}
.block-container{padding-top:1.1rem;padding-bottom:3rem;max-width:1500px}
[data-testid="stSidebar"]{background:linear-gradient(180deg,rgba(255,255,255,.97),rgba(250,244,252,.97));border-right:1px solid #eee2f1;box-shadow:8px 0 36px rgba(115,72,135,.07)}
[data-testid="stSidebar"] *{color:#34415f}
[data-testid="stSidebar"] [data-testid="stRadio"] label{border:1px solid transparent;border-radius:13px;padding:9px 11px;transition:.2s ease}
[data-testid="stSidebar"] [data-testid="stRadio"] label:hover{background:linear-gradient(100deg,#fff0f8,#f3eaff);border-color:#ead9f0}
[data-testid="stMetric"]{background:linear-gradient(145deg,rgba(255,255,255,.97),rgba(252,245,252,.92));border:1px solid #eee2f1;padding:18px 20px;border-radius:20px;box-shadow:0 15px 40px rgba(115,72,135,.09);backdrop-filter:blur(12px)}
[data-testid="stMetricLabel"]{color:#77829e!important;font-size:.76rem;letter-spacing:.08em;text-transform:uppercase}
[data-testid="stMetricValue"]{color:#202e4d!important;font-weight:750}
[data-testid="stFileUploader"]{background:rgba(255,255,255,.82);border:1px dashed #d889c4;border-radius:18px;padding:12px}
[data-testid="stFileUploaderDropzone"]{background:linear-gradient(135deg,#fff4fa,#f5efff);border-color:#ebc5df}
[data-testid="stFileUploaderDropzone"] *{color:#53617f!important}
.stButton>button,[data-testid="stDownloadButton"] button{background:linear-gradient(105deg,#9b65cc,#bd60bd 58%,#ec78a9);border:1px solid rgba(255,255,255,.78);color:#fff;border-radius:13px;font-weight:700;padding:.62rem 1.2rem;box-shadow:0 9px 24px rgba(166,91,178,.23);transition:.2s ease}
.stButton>button:hover,[data-testid="stDownloadButton"] button:hover{filter:saturate(1.16) brightness(1.04);transform:translateY(-2px);box-shadow:0 13px 30px rgba(166,91,178,.28)}
[data-testid="stDataFrame"]{border:1px solid #e1e7f3;border-radius:15px;overflow:hidden;background:rgba(255,255,255,.86)}
[data-testid="stAlert"]{border-radius:14px;background:rgba(255,255,255,.92)}
[data-testid="stExpander"]{background:rgba(255,255,255,.76);border:1px solid #e2e8f4;border-radius:16px;overflow:hidden}
[data-testid="stExpander"] summary,[data-testid="stExpander"] summary p{background:transparent!important;color:#263452!important}
[data-testid="stSelectbox"] div[data-baseweb="select"]>div{background:#fff!important;color:#263452!important;border-color:#dce4f2!important;border-radius:11px}
[data-testid="stSlider"] label,[data-testid="stSlider"] label p{color:#53617f!important}
header[data-testid="stHeader"]{background:transparent}
hr{border-color:#e3e8f3}
.nw-kicker{color:#a34d99;font-family:Consolas,monospace;font-size:11px;letter-spacing:2px;text-transform:uppercase}
.nw-title{font-family:Georgia,'Times New Roman',serif;font-size:38px;font-weight:700;letter-spacing:-1.2px;margin:0;color:#1b2947}
.nw-sub{color:#6e7a96;margin-top:5px;font-size:14px}
.nw-chip{display:inline-flex;align-items:center;gap:8px;border:1px solid #d8e4f6;background:rgba(255,255,255,.76);border-radius:30px;padding:7px 12px;color:#45638a;font:11px Consolas,monospace;letter-spacing:.04em}
.nw-note{color:#6c7892;font-size:12px;line-height:1.65}
.nw-hero{position:relative;isolation:isolate;overflow:hidden;display:grid;grid-template-columns:.92fr 1.08fr;align-items:center;gap:12px;min-height:470px;margin:18px 0 30px;padding:34px 38px;border:1px solid rgba(255,255,255,.88);border-radius:32px;background:radial-gradient(ellipse at 78% 45%,rgba(239,174,219,.6),transparent 40%),radial-gradient(ellipse at 84% 17%,rgba(199,165,237,.62),transparent 36%),linear-gradient(118deg,#fff 0%,#fbf2fc 44%,#f6e8f5 100%);box-shadow:0 30px 78px rgba(112,71,132,.15),inset 0 1px #fff}
.nw-hero:before{content:"";position:absolute;inset:-40%;z-index:-1;background:repeating-radial-gradient(ellipse at 73% 54%,transparent 0 62px,rgba(163,86,157,.07) 63px 64px,transparent 65px 102px);transform:rotate(-17deg);animation:nw-drift 34s linear infinite}
.nw-hero:after{content:"";position:absolute;left:6%;right:6%;bottom:0;height:2px;background:linear-gradient(90deg,transparent,#d477c9,#a88aef,#ed9bd7,transparent)}
.nw-hero-copy{position:relative;z-index:2;max-width:600px}
.nw-hero-kicker{display:flex;align-items:center;gap:10px;color:#78617f;font:10px Consolas,monospace;letter-spacing:1.7px;text-transform:uppercase}
.nw-live-dot{width:8px;height:8px;border-radius:50%;background:#d46bc5;box-shadow:0 0 14px #ed9bd7;animation:nw-pulse 1.8s ease-in-out infinite}
.nw-hero-title{margin:24px 0 12px;font-family:Georgia,'Times New Roman',serif;font-size:clamp(40px,4.4vw,68px);line-height:.98;letter-spacing:-2.4px;color:#30223e}
.nw-hero-title span{display:block;background:linear-gradient(95deg,#a45fc8 4%,#8b5fc8 52%,#e56cab 92%);-webkit-background-clip:text;background-clip:text;color:transparent}
.nw-hero-description{max-width:490px;color:#61708e;font-size:14px;line-height:1.8}
.nw-hero-stats{display:flex;gap:26px;margin-top:26px;padding-top:18px;border-top:1px solid rgba(109,132,183,.2)}
.nw-hero-stat strong{display:block;color:#253654;font:700 22px Consolas,monospace}
.nw-hero-stat span{display:block;margin-top:4px;color:#7b87a0;font:9px Consolas,monospace;letter-spacing:1px;text-transform:uppercase}
.nw-hero-visual{position:relative;min-width:0;display:grid;place-items:center}
.nw-hero-visual:before,.nw-hero-visual:after{content:"";position:absolute;width:min(37vw,450px);aspect-ratio:1;border:1px solid rgba(192,112,185,.28);border-radius:50%;transform:rotate(-24deg) scaleY(.34);box-shadow:0 0 36px rgba(215,126,193,.2);animation:nw-orbit 26s linear infinite}
.nw-hero-visual:after{width:min(32vw,380px);border-color:rgba(151,108,201,.32);transform:rotate(25deg) scaleY(.42);animation-direction:reverse;animation-duration:34s}
.nw-hero-art{position:relative;z-index:1;width:min(112%,650px);height:auto;max-height:430px;object-fit:contain;filter:drop-shadow(0 24px 36px rgba(151,87,166,.2));mix-blend-mode:normal}
.nw-hero-tag{position:absolute;right:8px;bottom:2px;color:#63799f;font:9px Consolas,monospace;letter-spacing:1.4px}
.daaq-home{position:relative;isolation:isolate;overflow:hidden;min-height:690px;margin:16px 0 28px;padding:38px clamp(24px,6vw,84px) 46px;border:1px solid rgba(231,116,237,.48);border-radius:28px;background:radial-gradient(ellipse at 86% 46%,rgba(154,60,176,.34),transparent 42%),radial-gradient(ellipse at 20% 7%,rgba(129,65,160,.4),transparent 35%),linear-gradient(132deg,#28123c,#1e0d2c 64%,#35123f);box-shadow:0 28px 80px rgba(46,15,57,.3),inset 0 1px rgba(255,255,255,.1);color:#fff}
.daaq-home:before{content:"";position:absolute;z-index:-1;inset:0;background:radial-gradient(circle at 44% 28%,rgba(203,94,217,.16),transparent 2.5%),radial-gradient(circle at 48% 76%,rgba(203,94,217,.2),transparent 2.8%),radial-gradient(circle at 72% 16%,rgba(230,135,235,.19),transparent 2.2%),radial-gradient(circle at 25% 57%,rgba(203,94,217,.14),transparent 2%);filter:blur(9px)}
.daaq-nav{display:flex;align-items:center;justify-content:space-between;gap:24px;margin:0 0 68px;color:#fff}
.daaq-brand{display:flex;align-items:center;gap:10px;color:#fff;font-weight:750;letter-spacing:.04em}
.daaq-brand a{color:inherit!important;text-decoration:none!important}
.daaq-brand-mark{display:grid;place-items:center;width:29px;height:29px;border-radius:50%;background:#f5eaf9;color:#712d8b;font-size:17px}
.daaq-links{display:flex;align-items:center;gap:clamp(18px,4vw,54px);color:rgba(255,255,255,.82);font-size:13px}
.daaq-links a{color:inherit;text-decoration:none}
.daaq-links a:hover{color:#f0a4ef}
.daaq-signin{padding:10px 22px;border:1px solid rgba(255,255,255,.8);border-radius:12px;color:#fff!important}
.daaq-hero-grid{position:relative;display:grid;grid-template-columns:1.15fr .85fr;align-items:center;min-height:440px;gap:26px}
.daaq-copy{position:relative;z-index:2;max-width:690px}
.daaq-eyebrow{color:#d79be3;font:10px Consolas,monospace;letter-spacing:2px;text-transform:uppercase}
.daaq-title{margin:24px 0 20px;color:#fff;font:750 clamp(38px,5.1vw,72px)/1.08 'Segoe UI',Arial,sans-serif;letter-spacing:-2.7px}
.daaq-title span{display:block;background:linear-gradient(95deg,#fff 8%,#f2d6fb 48%,#dc7ce5);-webkit-background-clip:text;background-clip:text;color:transparent}
.daaq-description{max-width:490px;color:rgba(249,237,252,.76);font-size:14px;line-height:1.85}
.daaq-cta{display:inline-block;margin-top:24px;padding:13px 23px;border-radius:13px;background:linear-gradient(100deg,#9a39c1,#d23ab1);box-shadow:0 12px 28px rgba(203,54,192,.26);color:#fff!important;text-decoration:none!important;font-size:13px;font-weight:700}
.daaq-visual{position:relative;display:grid;place-items:center;min-height:390px;overflow:hidden}
.daaq-orbit{position:absolute;width:min(39vw,440px);aspect-ratio:1;border:1px dashed rgba(226,118,231,.75);border-radius:50%;transform:rotate(-24deg) scaleY(.62)}
.daaq-orbit:before,.daaq-orbit:after{content:"";position:absolute;inset:12%;border:1px solid rgba(222,143,238,.42);border-radius:50%;transform:rotate(26deg) scaleY(.66)}
.daaq-orbit:after{inset:25%;border-color:rgba(222,143,238,.27);transform:rotate(-40deg) scaleY(.7)}
.daaq-core{position:relative;z-index:1;display:grid;place-items:center;width:170px;aspect-ratio:1;border:1px solid rgba(255,255,255,.5);border-radius:50%;background:radial-gradient(circle at 35% 28%,#e2b9f0,#9a45c2 62%,#61217e);box-shadow:0 0 0 18px rgba(187,93,210,.1),0 0 80px rgba(212,107,233,.4);font-size:66px}
.daaq-core{animation:daaq-breathe 3.6s ease-in-out infinite}
.daaq-visual.has-video .daaq-core{display:none}
.daaq-video{position:absolute;z-index:1;width:min(100%,440px);aspect-ratio:1;object-fit:cover;clip-path:circle(43% at 50% 50%);opacity:.9;filter:saturate(.86) contrast(1.04);mix-blend-mode:screen}
.daaq-node{position:absolute;z-index:2;display:grid;place-items:center;width:54px;aspect-ratio:1;border:1px solid rgba(250,224,255,.65);border-radius:50%;background:linear-gradient(145deg,#bd63d5,#732a9d);box-shadow:0 0 0 10px rgba(194,94,214,.12);font-size:23px}
.daaq-node{animation:daaq-node-pulse 3.4s ease-in-out infinite}
.daaq-node.one{top:17%;left:24%}.daaq-node.two{top:30%;right:7%;width:44px}.daaq-node.three{bottom:12%;left:18%;width:46px}
.daaq-orb-crop{position:absolute;right:-18%;bottom:-50%;width:63%;aspect-ratio:1;border:30px solid #fbf6fc;border-radius:50%;background:radial-gradient(circle,#e9c8f3 0 52%,#d86bd4 53% 70%,#9b43ba 71%);box-shadow:0 0 48px rgba(244,210,255,.2)}
body:has(.daaq-home) .stApp{background:radial-gradient(ellipse at 82% 20%,rgba(100,34,119,.34),transparent 37%),linear-gradient(145deg,#170a20,#21102b 60%,#2b1030);color:#fff}
body:has(.daaq-home) [data-testid="stSidebar"]{display:none}
body:has(.daaq-home) .block-container{max-width:1280px;padding-top:1.25rem}
body:has(.daaq-home) [data-testid="stMetric"]{background:linear-gradient(145deg,rgba(56,30,69,.92),rgba(39,19,50,.9));border-color:rgba(214,147,227,.22);box-shadow:0 12px 36px rgba(12,5,17,.22)}
body:has(.daaq-home) [data-testid="stMetricLabel"]{color:#c9acce!important}
body:has(.daaq-home) [data-testid="stMetricValue"]{color:#fff!important}
body:has(.daaq-home) [data-testid="stMarkdownContainer"] p,body:has(.daaq-home) [data-testid="stMarkdownContainer"] strong{color:#f6eefa}
body:has(.daaq-home) [data-testid="stSelectbox"] div[data-baseweb="select"]>div{background:#321c3f!important;color:#fff!important;border-color:#694879!important}
body:has(.daaq-home) [data-testid="stSlider"] label,body:has(.daaq-home) [data-testid="stSlider"] label p{color:#ead9f0!important}
@media(max-width:850px){.daaq-home{padding:28px 24px;min-height:0}.daaq-nav{margin-bottom:38px}.daaq-links{gap:14px}.daaq-hero-grid{grid-template-columns:1fr;gap:0}.daaq-title{letter-spacing:-1.4px}.daaq-visual{min-height:310px}.daaq-core{width:130px}.daaq-orbit{width:min(72vw,360px)}}
@keyframes daaq-breathe{50%{transform:scale(1.06);box-shadow:0 0 0 25px rgba(187,93,210,.08),0 0 100px rgba(212,107,233,.48)}}
@keyframes daaq-node-pulse{50%{box-shadow:0 0 0 15px rgba(194,94,214,.06);filter:brightness(1.2)}}
@keyframes nw-pulse{50%{opacity:.45;box-shadow:0 0 5px #69f4cf}}
@keyframes nw-orbit{to{rotate:360deg}}
@keyframes nw-drift{to{transform:rotate(343deg)}}
@media(max-width:850px){.nw-hero{grid-template-columns:1fr;padding:25px;gap:8px;min-height:0}.nw-hero-visual{min-height:290px}.nw-hero-art{max-height:280px}.nw-hero-title{font-size:42px}.nw-hero-stats{gap:18px}}
@media(prefers-reduced-motion:reduce){.nw-hero:before,.nw-live-dot,.nw-hero-visual:before,.nw-hero-visual:after{animation:none}}
footer{visibility:hidden}
</style>
""", unsafe_allow_html=True)

if "current_user" not in st.session_state:
    st.session_state.current_user = None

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
                      font=dict(family="Segoe UI, sans-serif", color="#65566e", size=12),
                      margin=dict(l=8, r=8, t=12, b=8), legend=dict(font=dict(color="#65566e")))
    fig.update_xaxes(gridcolor="rgba(139,95,159,.14)", zerolinecolor="rgba(139,95,159,.18)", color="#786a7f")
    fig.update_yaxes(gridcolor="rgba(139,95,159,.14)", zerolinecolor="rgba(139,95,159,.18)", color="#786a7f")
    return fig


def open_account_page():
    """Navigate through a callback so Streamlit can update the radio state safely."""
    st.session_state.nav_page = "Аккаунт"

def clear_page_route():
    """Let the sidebar take control after a routed landing-page navigation."""
    if "page" in st.query_params:
        st.query_params.pop("page", None)

requested_page = st.query_params.get("page")
requested_page_map = {"home": "Басты бет", "account": "Аккаунт", "project": "Жоба жайлы", "detection": "Анықтау"}
if requested_page in requested_page_map:
    st.session_state.nav_page = requested_page_map[requested_page]

with st.sidebar:
    chosen_language = st.selectbox("Тіл / Язык / Language", list(LANGS), index=list(LANGS.values()).index(lang_code), key="app_language")
    if LANGS[chosen_language] != lang_code:
        st.session_state.language = LANGS[chosen_language]
        st.rerun()
    st.markdown("<div style='display:flex;align-items:center;gap:10px;margin:8px 2px 28px'><div style='background:linear-gradient(135deg,#ab50c7,#d43db1);border-radius:12px;width:36px;height:36px;display:grid;place-items:center;color:white;font-size:20px'>◈</div><div><b style='font-size:16px;letter-spacing:1px'>DAAQ</b><br><span style='font-size:10px;letter-spacing:1px;color:#9e85ac'>ЖЕЛІ ҚАУІПСІЗДІГІ</span></div></div>", unsafe_allow_html=True)
    current_user = st.session_state.current_user
    if current_user:
        st.caption(f"Аккаунт: {current_user['email']}")
        if current_user.get("role") == "admin":
            st.success("Әкімші")
        if st.button("Шығу", use_container_width=True):
            log_activity(current_user, "logout")
            st.session_state.current_user = None
            st.rerun()
    elif st.button("👤 Кіру / тіркелу", use_container_width=True, type="primary", on_click=open_account_page):
        pass
    st.caption("БАСҚАРУ ПАНЕЛІ")
    page_ids = ["Басты бет", "Анықтау", "Қолмен тексеру", "Тірі симуляция", "Модельдер", "Деректер зертханасы", "Жоба жайлы"]
    if current_user and current_user.get("role") == "admin":
        page_ids.append("Әкімші панелі")
    page_ids.append("Аккаунт")
    selected_page = st.radio("Бөлімді таңда", page_ids, format_func=tr, label_visibility="collapsed", key="nav_page", on_change=clear_page_route)
    routed_page = requested_page_map.get(requested_page)
    if routed_page and selected_page != routed_page:
        st.session_state.nav_page = routed_page
        st.rerun()
    page = requested_page_map.get(requested_page, selected_page)
    st.markdown("**📂 Трафик файлы**")
    if current_user:
        uploaded = st.file_uploader("CSV файлын таңда", type=["csv"], help="CIC-IDS2017 сияқты желілік ағын деректерінің CSV файлы", label_visibility="collapsed", key="traffic_csv")
        st.caption("CSV · 512 МБ-қа дейін · SQLite базасына сақталады.")
    else:
        uploaded = None
        st.caption("CSV жүктеу үшін аккаунтқа кіріңіз.")
        st.button("🔒 Кіру және файл жүктеу", use_container_width=True, on_click=open_account_page)
    st.divider()
    st.markdown("**◉ Талдау жүйесі дайын**")
    st.caption("Машиналық оқыту · интерактивті демо")

if page == "Аккаунт":
    st.markdown("<div class='nw-kicker'>DAAQ · ЖЕРГІЛІКТІ АККАУНТ</div>", unsafe_allow_html=True)
    st.markdown("<div class='nw-title'>Қош келдіңіз</div><div class='nw-sub'>Сайтты аккаунтсыз көре аласыз. CSV датасетін жүктеу үшін кіріңіз немесе тіркеліңіз.</div>", unsafe_allow_html=True)
    if st.session_state.current_user:
        st.success(f"Сіз {st.session_state.current_user['email']} аккаунтымен кіріп тұрсыз.")
        st.info("Файл жүктеу үшін сол жақ панельдегі CSV өрісін пайдаланыңыз.")
        st.stop()
    login_tab, signup_tab = st.tabs(["Кіру", "Тіркелу"])
    with login_tab:
        with st.form("login_form"):
            login_email = st.text_input("Электрондық пошта", key="login_email")
            login_password = st.text_input("Құпиясөз", type="password", key="login_password")
            login_submit = st.form_submit_button("Кіру", type="primary", use_container_width=True)
        if login_submit:
            user, message = authenticate(login_email, login_password)
            if user:
                st.session_state.current_user = user
                st.rerun()
            st.error(message)
    with signup_tab:
        signup_email = st.text_input("Электрондық пошта", key="signup_email")
        with st.form("signup_form"):
            signup_password = st.text_input("Құпиясөз (кемінде 10 таңба)", type="password", key="signup_password")
            signup_confirm = st.text_input("Құпиясөзді қайталаңыз", type="password", key="signup_confirm")
            if signup_email.strip().lower() == ADMIN_EMAIL:
                signup_admin_key = st.text_input("Әкімші setup кілті (міндетті емес)", type="password", key="signup_admin_key", help="Кілтсіз тіркелсеңіз, кәдімгі пайдаланушы аккаунты ашылады.")
            else:
                signup_admin_key = ""
            signup_submit = st.form_submit_button("Аккаунт жасау", type="primary", use_container_width=True)
        if signup_submit:
            error = validate_signup(signup_email, signup_password, signup_confirm)
            if error:
                st.error(error)
            else:
                user, message = create_user(signup_email, signup_password, signup_admin_key)
                if user:
                    st.session_state.current_user = user
                    st.rerun()
                st.error(message or "Аккаунт жасау орындалмады.")
    st.stop()

if uploaded:
    try:
        store_upload(st.session_state.current_user, uploaded.name, uploaded.getvalue())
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

if page == "Әкімші панелі" and st.session_state.current_user.get("role") == "admin":
    st.markdown("<div class='nw-kicker'>DAAQ · ҚОЛЖЕТІМДІЛІК ЖӘНЕ АУДИТ</div>", unsafe_allow_html=True)
    st.markdown("<div class='nw-title'>Әкімші панелі</div><div class='nw-sub'>Аккаунттар, кіру әрекеттері және жүктелген CSV файлдары SQLite базасынан оқылады.</div>", unsafe_allow_html=True)
    users, events, uploads = admin_snapshot()
    m1,m2,m3 = st.columns(3)
    m1.metric("Аккаунт",len(users)); m2.metric("Журнал оқиғасы",len(events)); m3.metric("Сақталған файл",len(uploads))
    st.subheader("Аккаунттарға қолжетімділік")
    st.dataframe(pd.DataFrame(users).rename(columns={"email":"Email","role":"Рөл","is_blocked":"Бұғатталған","created_at":"Тіркелген уақыты"}),use_container_width=True,hide_index=True)
    candidates = [u for u in users if u["role"] != "admin"]
    if candidates:
        selected = st.selectbox("Басқарылатын аккаунт",candidates,format_func=lambda u:f"{u['email']} · {'бұғатталған' if u['is_blocked'] else 'белсенді'}",key="admin_user")
        c1,c2 = st.columns(2)
        if selected["is_blocked"]:
            if c1.button("Қолжетімділікті ашу",type="primary"):
                set_blocked(st.session_state.current_user,selected["id"],False); st.rerun()
        elif c1.button("Қолжетімділікті бұғаттау"):
            set_blocked(st.session_state.current_user,selected["id"],True); st.rerun()
    st.subheader("Жүктелген файлдар")
    if uploads:
        st.dataframe(pd.DataFrame(uploads).rename(columns={"email":"Жүктеген аккаунт","filename":"Файл","byte_count":"Байт","sha256":"SHA-256","created_at":"Жүктелген уақыты"}),use_container_width=True,hide_index=True)
        file_choices = {f"{u['filename']} · {u['email']} · {u['created_at']}":u["id"] for u in uploads}
        selected_file = st.selectbox("SQLite ішінен жүктеп алу",list(file_choices),key="admin_download")
        stored = fetch_upload(file_choices[selected_file])
        if stored:
            st.download_button("Файлды жүктеу",stored[1],stored[0],mime="text/csv")
        if st.button("Таңдалған файлды өшіру"):
            delete_upload(st.session_state.current_user,file_choices[selected_file]); st.rerun()
    else:
        st.info("Әзірге сақталған файл жоқ.")
    st.subheader("Кіру және әрекеттер журналы")
    st.dataframe(pd.DataFrame(events).rename(columns={"email":"Email","event":"Оқиға","created_at":"Уақыты","details":"Толығырақ"}),use_container_width=True,hide_index=True)
    st.stop()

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
    st.markdown(f"<div class='nw-kicker'>DAAQ · {page.upper()}</div>", unsafe_allow_html=True)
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
            pdf_story = [Paragraph("DAAQ — Тірі симуляция журналы", title_style), Spacer(1, 5*mm),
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
    pass
elif page == "Деректер зертханасы":
    st.markdown("<div class='nw-kicker'>DAAQ · ДЕРЕКТЕР</div>", unsafe_allow_html=True)
    st.markdown("<div class='nw-title'>Деректер зертханасы</div><div class='nw-sub'>Файлдың жолдарын, бағандарын және бос ұяшықтарын тексеріңіз.</div>", unsafe_allow_html=True)
elif page == "Модельдер":
    st.markdown("<div class='nw-kicker'>DAAQ · МОДЕЛЬДЕР</div>", unsafe_allow_html=True)
    st.markdown("<div class='nw-title'>Модельдерді салыстыру</div><div class='nw-sub'>Сапа өлшемдерін, шатасу матрицасын және белгілердің маңызын қараңыз.</div>", unsafe_allow_html=True)
else:
    st.markdown("<div class='nw-kicker'>DAAQ · ЖОБА</div>", unsafe_allow_html=True)
    st.markdown("<div class='nw-title'>Жоба туралы</div><div class='nw-sub'>Жобаның мақсаты, дерек көзі және модельдердің шектеулері.</div>", unsafe_allow_html=True)
if page != "Басты бет":
    st.markdown(f"<div style='margin:12px 0 16px'><span class='nw-chip'>◉ ДЕРЕК КӨЗІ · {escape(data_origin)}</span></div>", unsafe_allow_html=True)
if was_sampled and page != "Басты бет":
    st.info(f"Файл көлемі үлкен болғандықтан, талдау үшін {len(df):,} жол кездейсоқ іріктелді (файлда барлығы {source_rows:,} жол). Метрикалар осы іріктемеге есептеледі.")

if page == "Жоба жайлы":
    st.markdown("### Мәселе және өзектілік")
    st.write("Желілік трафиктегі шабуылдарды қолмен қарау көп уақыт алады, ал сирек шабуыл белгілері қалыпты трафиктің арасында байқалмай қалуы мүмкін. Бұл жоба CSV желі ағындарын модельдермен сүзгілеп, күмәнді жолдарды әрі қарай тексеруге ұсынады.")
    st.markdown("### Мақсат пен міндеттер")
    st.write("**Мақсат:** белгіленген ағындарда бірнеше классикалық ML әдісін бірдей train/test бөлінісінде салыстыру және белгі жоқ деректе аномалия іздеуді көрсету.")
    st.markdown("- CSV дерегін жүктеп, бағандар мен белгілерін зерттеу.\n- Бос, шексіз және жарамсыз мәндерді өңдеу; қайталанған жолдарды есепте көрсету.\n- Dummy baseline, Random Forest және Gradient Boosting нәтижелерін салыстыру.\n- Isolation Forest арқылы белгілері жоқ деректегі ықтимал ауытқуларды табу.\n- Метрикаларды, қате болжамдарды, шектеулерді және жүктелетін нәтижелерді ұсыну.")
    st.markdown("### Деректер жиыны және дайындау")
    st.write(f"Қазіргі жұмыс дерегі: **{data_origin}** · {source_rows:,} бастапқы жол · {df.shape[1]} баған. Жобаға нақты CSV жүктелмесе, интерфейс белгіленген синтетикалық демонстрациялық деректі қолданады; ол нақты желі өлшемі болып саналмайды.")
    st.markdown("CIC-IDS2017 — қалыпты ағындармен бірге бірнеше шабуыл түрі белгіленген зертханалық желі жиыны. CSV файлдарын ресми дерек беттен алуға болады: [CIC-IDS2017](https://www.unb.ca/cic/datasets/ids-2017.html). Баған атаулары тазартылады; модельге дейін сандық белгілер алынып, инф/NaN мәндері өңделеді. Медиана тек train бөлігінен есептеледі, сондықтан test дерегі алдын ала өңдеуге араласпайды.")
    st.markdown("### Әдебиеттерге шолу және әдісті таңдау")
    st.markdown("- CIC-IDS2017 деректерін сипаттайтын Sharafaldin, Lashkari және Ghorbani еңбегі белгіленген ағындар мен шабуыл түрлерін жобаның дерек негізі ретінде түсіндіреді ([мақала және дерек](https://www.unb.ca/cic/datasets/ids-2017.html)).\n- Breiman-ның Random Forest еңбегі ансамбльдік ағаштарды жіктеуге қолдануды негіздейді ([2001, DOI](https://doi.org/10.1023/A:1010933404324)).\n- Friedman Gradient Boosting-ті функция кеңістігіндегі кезеңдік оңтайландыру ретінде ұсынады ([2001, DOI](https://doi.org/10.1214/aos/1013203451)).\n- Liu, Ting және Zhou Isolation Forest-ті аномалияларды оқшаулау арқылы іздеу тәсілі ретінде сипаттайды ([2008, DOI](https://doi.org/10.1109/ICDM.2008.17)).")
    st.markdown("**Неге осы модельдер?** Dummy baseline модельдердің көпшілік класын болжау арқылы қарапайым бастапқы деңгейді көрсетеді. Random Forest пен Gradient Boosting — табличалық сандық белгілерге арналған екі түрлі ағаш ансамблі; нәтижелері бірдей бөліністе салыстырылады. Isolation Forest жеке режимде қолданылады, өйткені ол класс белгісін талап етпейді.")
    st.markdown("### Оқыту, тестілеу және метрикалар")
    st.write("Белгіленген дерек 75/25 train/test болып бөлінеді; класстар жеткілікті болғанда stratify қолданылады, random_state=42 нәтижені қайталауға көмектеседі. Салыстыруда Accuracy, macro Precision, macro Recall, macro F1, ROC-AUC және оқыту уақыты беріледі. Қосымшада confusion matrix, класс бойынша есеп және қате жіктелген жолдар көрсетіледі. Модельдер беті нақты жүктелген файлдан есептелген нәтижелерді көрсетеді; жүктелген дерек болмаса, нәтижелер демоға ғана қатысты.")
    st.markdown("### Нәтижені қолдану және шектеулер")
    st.write("Қолданушы CSV жүктеп, деректер зертханасында құрылымын қарайды, содан соң модельдер бетінде салыстыруды іске қосады; нәтижені CSV ретінде жүктей алады. Жүйе трафикті блоктамайды және өндірістік IDS орнына жүрмейді. CIC-IDS2017 зертханалық ортаға тән, кластар теңгерімсіз болуы мүмкін, кездейсоқ бөлу уақыттық тәуелділікті ескермейді, сондықтан қате дабыл мен өткізіп алған шабуылдарды маман тексеруі тиіс.")
    st.markdown("### Келесі дамыту қадамдары")
    st.write("Уақыт бойынша train/test бөлу, бірнеше тәуелсіз датасетте сыртқы тексеру, кросс-валидация, ықтималдықты калибрлеу және қолданушыға арналған модель есебін қосу.")
    st.markdown("### Технологиялар және құжаттама")
    st.write("Python, pandas және NumPy деректерді өңдеуге; scikit-learn модельдер мен метрикаларға; Streamlit интерфейске; Plotly графиктерге; SQLite аккаунт пен аудит деректеріне пайдаланылады. Жоба мақсаты, іске қосу, дерек дайындау, әдістер, шектеулер және сілтемелер README-де жазылған.")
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
    video_path = Path(__file__).parent / "assets" / "daaq-anomaly-intro.mp4"
    if video_path.exists():
        video_b64 = base64.b64encode(video_path.read_bytes()).decode("ascii")
        visual_class = "daaq-visual has-video"
        visual_markup = f'<video class="daaq-video" autoplay muted loop playsinline preload="metadata" aria-label="Желілік аномалияны анықтау видеосы"><source src="data:video/mp4;base64,{video_b64}" type="video/mp4"></video>'
    else:
        visual_class = "daaq-visual"
        visual_markup = '<div class="daaq-core">⌁</div>'
    st.markdown(f"""
    <section class="daaq-home">
      <nav class="daaq-nav">
        <div class="daaq-brand"><span class="daaq-brand-mark">◆</span><a href="?page=home">DAAQ</a></div>
        <div class="daaq-links"><a href="?page=project#about">Жоба</a><a href="?page=detection#features">Мүмкіндіктер</a><a href="?page=detection#features">Талдау</a><a class="daaq-signin" href="?page=account">Кіру</a></div>
      </nav>
      <div class="daaq-hero-grid">
      <div class="daaq-copy">
        <div class="daaq-eyebrow">● ЖЕЛІ ҚАУІПСІЗДІГІ · ЖҮЙЕ ДАЙЫН</div>
        <div class="daaq-title">Желіңіз қауіпсіз бе,<br><span>тексеріп көріңіз</span></div>
        <div class="daaq-description">DAAQ желілік ағындарды талдап, күмәнді белсенділікті көрсетеді. Демо режимінде синтетикалық дерек қолданылады; CSV файлыңызды жүктеп, нәтижені өз дерегіңізден тексере аласыз.</div>
        <a class="daaq-cta" href="?page=detection#features">Талдауды бастау&nbsp; →</a>
        <div class="nw-hero-stats">
          <div class="nw-hero-stat"><strong>{len(df):,}</strong><span>ағын бақылауда</span></div>
          <div class="nw-hero-stat"><strong>{df.shape[1]:02d}</strong><span>дерек бағаны</span></div>
          <div class="nw-hero-stat"><strong>04</strong><span>талдау моделі</span></div>
        </div>
      </div>
      <div class="{visual_class}" aria-hidden="true">
        <div class="daaq-orbit"></div>{visual_markup}<div class="daaq-node one">♧</div><div class="daaq-node two">◎</div><div class="daaq-node three">⌂</div><div class="daaq-orb-crop"></div>
      </div>
      </div>
    </section>
    """, unsafe_allow_html=True)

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
                    pie_fig = px.pie(pie, names="Күй", values="Саны", hole=.58, color="Күй", color_discrete_map={"Қалыпты":"#c997d0", "Аномалия":"#e56cab"})
                    st.plotly_chart(style_fig(pie_fig, 250), use_container_width=True)
                else:
                    st.info("Қалыпты/аномалия pie графигі үшін BENIGN, NORMAL не Қалыпты деп аталатын класс керек.")
        elif not numeric.empty:
            feat=numeric.columns[:min(5,len(numeric.columns))].tolist()
            trend=df[feat].head(120).reset_index(drop=True).reset_index(names="Жол реті")
            fig=px.line(trend, x="Жол реті", y=feat, color_discrete_sequence=["#e56cab","#8b69ff","#c997d0","#ffba69","#b77bc6"])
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




