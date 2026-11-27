import streamlit as st
import pandas as pd
import numpy as np
import requests
import yfinance as yf
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from scanner import generate_signals, scan_watchlist

st.set_page_config(
    page_title="台股日K 買賣訊號",
    page_icon="📈",
    layout="centered",
    initial_sidebar_state="collapsed",
)

st.title("📈 台股日K 買賣訊號")
st.caption("手機優先｜搜尋、自選股、買賣訊號與 ATR 風控")

TWSE_LIST_URL = "https://openapi.twse.com.tw/v1/exchangeReport/STOCK_DAY_ALL"

DEFAULT_WATCHLIST = {
    "2330": "台積電",
    "2454": "聯發科",
    "1216": "統一",
    "2317": "鴻海",
}


@st.cache_data(ttl=3600, show_spinner="載入台股清單中…")
def load_stock_list() -> pd.DataFrame:
    try:
        response = requests.get(TWSE_LIST_URL, timeout=25)
        response.raise_for_status()
        rows = response.json()
    except Exception:
        return pd.DataFrame(columns=[
            "stock_id", "stock_name", "close", "volume", "search_text"
        ])

    df = pd.DataFrame(rows)
    if df.empty:
        return df

    df = df.rename(columns={
        "Code": "stock_id",
        "Name": "stock_name",
        "TradeVolume": "volume",
        "ClosingPrice": "close",
    })

    for col in ["volume", "close"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["close"])
    df["stock_id"] = df["stock_id"].astype(str)
    df["stock_name"] = df["stock_name"].astype(str)
    df["search_text"] = df["stock_id"] + " " + df["stock_name"]

    return df[["stock_id", "stock_name", "close", "volume", "search_text"]]


@st.cache_data(ttl=900, show_spinner="載入日K資料中…")
def load_daily_history(stock_id: str, period: str = "2y") -> pd.DataFrame:
    symbol = f"{stock_id}.TW"

    df = yf.download(
        symbol,
        period=period,
        interval="1d",
        auto_adjust=False,
        progress=False,
    )

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [column[0] for column in df.columns]

    df = df.rename(columns={
        "Open": "open",
        "High": "high",
        "Low": "low",
        "Close": "close",
        "Volume": "volume",
    })

    required = ["open", "high", "low", "close", "volume"]
    df = df[required].dropna()
    df.index.name = "date"
    return df


def init_state():
    if "watchlist" not in st.session_state:
        st.session_state.watchlist = DEFAULT_WATCHLIST.copy()

    if "account_value" not in st.session_state:
        st.session_state.account_value = 300000

    if "risk_pct" not in st.session_state:
        st.session_state.risk_pct = 1.0


def search_stocks(keyword: str, stock_list: pd.DataFrame, limit: int = 25):
    keyword = str(keyword).strip()
    if not keyword or stock_list.empty:
        return stock_list.head(limit)

    mask = stock_list["search_text"].str.contains(
        keyword,
        case=False,
        na=False,
    )

    return stock_list[mask].head(limit)


def add_watchlist(stock_id: str, stock_name: str):
    st.session_state.watchlist[stock_id] = stock_name


def remove_watchlist(stock_id: str):
    st.session_state.watchlist.pop(stock_id, None)


def position_size(entry: float, stop: float, account_value: float, risk_pct: float) -> int:
    risk_per_share = abs(entry - stop)
    if risk_per_share <= 0:
        return 0

    return int((account_value * risk_pct / 100) // risk_per_share)


def build_mobile_chart(df: pd.DataFrame, stock_id: str, stock_name: str):
    recent = df.tail(120).copy()

    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.035,
        row_heights=[0.62, 0.18, 0.20],
    )

    fig.add_trace(
        go.Candlestick(
            x=recent.index,
            open=recent["open"],
            high=recent["high"],
            low=recent["low"],
            close=recent["close"],
            name="日K",
            increasing_line_color="#e53935",
            decreasing_line_color="#26a69a",
            increasing_fillcolor="#e53935",
            decreasing_fillcolor="#26a69a",
        ),
        row=1,
        col=1,
    )

    fig.add_trace(
        go.Scatter(
            x=recent.index,
            y=recent["ema20"],
            name="EMA20",
            line=dict(color="#ffb300", width=1.6),
        ),
        row=1,
        col=1,
    )

    fig.add_trace(
        go.Scatter(
            x=recent.index,
            y=recent["ema50"],
            name="EMA50",
            line=dict(color="#42a5f5", width=1.6),
        ),
        row=1,
        col=1,
    )

    buys = recent[recent["signal"] == "BUY"]
    for date, row in buys.iterrows():
        fig.add_annotation(
            x=date,
            y=row["low"] * 0.985,
            xref="x",
            yref="y",
            text="買",
            showarrow=True,
            arrowhead=2,
            arrowsize=1.15,
            arrowwidth=2,
            arrowcolor="#e53935",
            ax=0,
            ay=30,
            font=dict(color="#ffffff", size=12),
            bgcolor="#e53935",
            bordercolor="#e53935",
            borderpad=3,
        )

    sells = recent[recent["signal"] == "SELL"]
    for date, row in sells.iterrows():
        fig.add_annotation(
            x=date,
            y=row["high"] * 1.015,
            xref="x",
            yref="y",
            text="賣",
            showarrow=True,
            arrowhead=2,
            arrowsize=1.15,
            arrowwidth=2,
            arrowcolor="#26a69a",
            ax=0,
            ay=-30,
            font=dict(color="#ffffff", size=12),
            bgcolor="#26a69a",
            bordercolor="#26a69a",
            borderpad=3,
        )

    fig.add_trace(
        go.Bar(
            x=recent.index,
            y=recent["volume"],
            name="成交量",
            marker_color="#78909c",
        ),
        row=2,
        col=1,
    )

    fig.add_trace(
        go.Scatter(
            x=recent.index,
            y=recent["rsi"],
            name="RSI14",
            line=dict(color="#ab47bc", width=1.8),
        ),
        row=3,
        col=1,
    )

    fig.add_hline(y=70, line_dash="dot", line_color="#ef5350", row=3, col=1)
    fig.add_hline(y=30, line_dash="dot", line_color="#26a69a", row=3, col=1)

    fig.update_layout(
        title=f"{stock_id} {stock_name}｜日K 買賣訊號",
        height=700,
        margin=dict(l=10, r=10, t=50, b=10),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0,
        ),
        xaxis_rangeslider_visible=False,
        paper_bgcolor="#0e1117",
        plot_bgcolor="#0e1117",
        font=dict(color="#e0e0e0", size=11),
    )

    fig.update_yaxes(title_text="價格", row=1, col=1)
    fig.update_yaxes(title_text="成交量", row=2, col=1)
    fig.update_yaxes(title_text="RSI", row=3, col=1)

    return fig


init_state()
stock_list = load_stock_list()

tab_scan, tab_watch, tab_chart, tab_settings = st.tabs([
    "🔍 掃描",
    "⭐ 自選股",
    "📈 日K",
    "⚙️ 設定",
])

with tab_scan:
    st.subheader("台股買賣訊號掃描")

    keyword = st.text_input(
        "搜尋股票代號或名稱",
        placeholder="輸入 2330、台積電、聯發科…",
    )

    results = search_stocks(keyword, stock_list)

    if results.empty:
        st.warning("找不到符合條件的台股，或台股清單載入失敗。")
    else:
        for _, row in results.iterrows():
            stock_id = str(row["stock_id"])
            stock_name = str(row["stock_name"])

            col1, col2, col3 = st.columns([2, 5, 2])
            col1.write(f"**{stock_id}**")
            col2.write(stock_name)

            if col3.button("＋ 自選", key=f"add_{stock_id}"):
                add_watchlist(stock_id, stock_name)
                st.success(f"已加入 {stock_id} {stock_name}")

    st.divider()
    st.subheader("自選股訊號")

    if st.button("🔄 掃描自選股"):
        with st.spinner("計算技術指標與買賣訊號…"):
            st.session_state.scan_results = scan_watchlist(
                st.session_state.watchlist,
                load_daily_history,
            )

    scan_results = st.session_state.get("scan_results", pd.DataFrame())

    if scan_results.empty:
        st.info("請先按下「掃描自選股」，系統將以日K資料計算訊號。")
    else:
        buy_signals = scan_results[scan_results["signal"] == "BUY"]
        sell_signals = scan_results[scan_results["signal"] == "SELL"]

        st.markdown("### 🔴 買進訊號")
        if buy_signals.empty:
            st.info("目前沒有買進訊號。")
        else:
            st.dataframe(
                buy_signals,
                use_container_width=True,
                hide_index=True,
            )

        st.markdown("### 🟢 賣出訊號")
        if sell_signals.empty:
            st.info("目前沒有賣出訊號。")
        else:
            st.dataframe(
                sell_signals,
                use_container_width=True,
                hide_index=True,
            )

with tab_watch:
    st.subheader("⭐ 我的自選股")

    if not st.session_state.watchlist:
        st.info("尚未加入自選股。請到「掃描」搜尋並加入股票。")
    else:
        for stock_id, stock_name in list(st.session_state.watchlist.items()):
            col1, col2, col3 = st.columns([2, 5, 2])
            col1.write(f"**{stock_id}**")
            col2.write(stock_name)

            if col3.button("移除", key=f"remove_{stock_id}"):
                remove_watchlist(stock_id)
                st.rerun()

with tab_chart:
    st.subheader("📈 個股日K")

    if not st.session_state.watchlist:
        st.info("請先加入自選股。")
    else:
        selected_id = st.selectbox(
            "選擇股票",
            list(st.session_state.watchlist.keys()),
            format_func=lambda stock_id: (
                f"{stock_id} {st.session_state.watchlist[stock_id]}"
            ),
        )

        selected_name = st.session_state.watchlist[selected_id]
        history = load_daily_history(selected_id)

        if history.empty or len(history) < 60:
            st.error("無法取得足夠的日K資料，請確認代號是否為上市股票。")
        else:
            signals_df = generate_signals(history)
            latest = signals_df.iloc[-1]

            if latest["signal"] == "BUY":
                st.error("🔴 買進訊號")
            elif latest["signal"] == "SELL":
                st.success("🟢 賣出訊號")
            else:
                st.info("⚪ 目前觀望，等待完整條件確認。")

            col1, col2 = st.columns(2)
            col1.metric("收盤價", f"{latest['close']:.2f}")
            col2.metric("RSI14", f"{latest['rsi']:.1f}")

            col3, col4 = st.columns(2)
            col3.metric("EMA20", f"{latest['ema20']:.2f}")
            col4.metric("EMA50", f"{latest['ema50']:.2f}")

            if latest["signal"] in ["BUY", "SELL"]:
                shares = position_size(
                    latest["entry_price"],
                    latest["stop_loss"],
                    st.session_state.account_value,
                    st.session_state.risk_pct,
                )

                st.success(
                    f"**進場價：{latest['entry_price']:.2f}**\n\n"
                    f"**停損價：{latest['stop_loss']:.2f}**\n\n"
                    f"**停利參考：{latest['take_profit']:.2f}**\n\n"
                    f"**建議部位：{shares} 股**"
                )

            st.plotly_chart(
                build_mobile_chart(signals_df, selected_id, selected_name),
                use_container_width=True,
                config={"displayModeBar": False},
            )

            with st.expander("📋 最近訊號紀錄"):
                recent_signals = signals_df[signals_df["signal"] != "HOLD"].tail(20)

                if recent_signals.empty:
                    st.write("最近 20 筆訊號內沒有觸發紀錄。")
                else:
                    st.dataframe(
                        recent_signals[[
                            "close",
                            "signal",
                            "entry_price",
                            "stop_loss",
                            "take_profit",
                            "rsi",
                            "atr",
                        ]],
                        use_container_width=True,
                    )

with tab_settings:
    st.subheader("⚙️ 風險設定")

    st.session_state.account_value = st.number_input(
        "帳戶資金（NTD）",
        min_value=10000,
        value=st.session_state.account_value,
        step=10000,
    )

    st.session_state.risk_pct = st.slider(
        "單筆風險比例（%）",
        min_value=0.2,
        max_value=2.0,
        value=st.session_state.risk_pct,
        step=0.1,
    )

    st.caption(
        "建議單筆風險控制在帳戶資金的 0.5% 至 1%。"
        "系統會依進場價與 ATR 停損距離計算建議股數。"
    )

st.caption(
    "本 App 僅供技術分析與教育用途，不構成投資建議。"
    "實際交易請確認流動性、漲跌停、手續費、證交稅與自身風險承受度。"
)
