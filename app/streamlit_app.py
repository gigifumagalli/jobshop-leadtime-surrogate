"""Web app for the job-shop lead-time surrogate: choose a shop, get the delivery date it can promise.

The large date comes from the service on AWS. The charts need about 40 answers, so the app calculates them itself, with the same
model and the same rules (shop.py). Run from the repository root: uv run --no-project --python 3.11 --with-requirements
app/requirements.txt streamlit run app/streamlit_app.py
"""

import sys
import time

import plotly.graph_objects as go
import streamlit as st

WAIT_S = 2.5  # after a pause the service needs longer to start: then the app calculates the date itself
PAUSE_S = 10  # and asks the service again after this time
GITHUB = "https://github.com/gigifumagalli/jobshop-leadtime-surrogate"
API = "https://b3wasnfmkckeiszcfg4hhme4pq0jbhvc.lambda-url.eu-north-1.on.aws/docs"
LINKEDIN = "https://www.linkedin.com/in/luigi-fumagalli/"

st.set_page_config(page_title="Which delivery date can this factory promise?", page_icon=":material/factory:", layout="wide",
                   initial_sidebar_state="collapsed")

# Loading the model takes some seconds, but only for the first visitor after a restart. Only that visitor sees the message
starting = st.empty()
if "shop" not in sys.modules:
    starting.info("**The app is starting, please wait a few seconds.** This happens only on the first visit after a break.", icon=":material/hourglass_top:")
from shop import EXAMPLES, MAX_LOAD, RANGES, ROOT, WARNING_LOAD, ask_service, decide, demand_curve, improvements  # noqa: E402

# The charts are drawn here for one look. The button below reports the look that the visitor really sees; before its first report ask Streamlit
DARK = st.session_state.get("theme_button", {}).get("dark")
if DARK is None:
    DARK = st.context.theme.type == "dark"
if DARK:
    INK, MUTED, GRID, ACCENT, BAR, TRACK = "#EDF2F7", "#9FB0C4", "#263140", "#60A5FA", "#4C93F0", "#1B2E4B"
    WARN, WARN_FILL, STOP, STOP_FILL, GOOD, GOOD_FILL, PAPER = "#F5A24B", "#312314", "#AEBAC9", "#252E3B", "#4ADE80", "#153326", "#181F29"
else:
    INK, MUTED, GRID, ACCENT, BAR, TRACK = "#182230", "#4A5668", "#E7ECF2", "#1553A3", "#246BCE", "#D9E5F8"
    WARN, WARN_FILL, STOP, STOP_FILL, GOOD, GOOD_FILL, PAPER = "#A64B0A", "#FEF0E1", "#4A5568", "#EAEEF3", "#146C43", "#DCFCE7", "#FFFFFF"

# The only own style: page width and the colour of the large date. Without it the page still works
st.html(f"""<style>
.stMainBlockContainer {{max-width: 1200px}}
.st-key-answer [data-testid="stMetricValue"] {{color: {ACCENT}}}
.st-key-no_answer [data-testid="stMetricValue"] {{color: {STOP}}}
</style>""")


# ---------------------------------------------------------------- the shop: examples and sliders
# The examples are buttons and not a choice that stays selected: a choice would have to be cleared when a slider moves, and a second quick
# movement would bring it back, with the old values (BUG_LOG B14). A click makes a new set of sliders that start with the example's values.
state = st.session_state
if "start" not in state:
    state.start, state.set_number = "Busy shop", 0


def load_example(name: str) -> None:
    state.start = name
    state.set_number += 1


def slider(place, key: str, label: str, low: float, high: float, step: float, form: str, **more) -> None:
    place.slider(label, low, high, start_value(key), step, form, key=f"{key} {state.set_number}", **more)


def start_value(key: str) -> float:
    value = EXAMPLES[state.start][key]
    if key == "share_large":
        return round(100 * value)  # the slider shows percent
    return int(value) if key in ("crew_size", "testbay_buffer", "machining_mtbf_h", "testbay_mtbf_h") else float(value)


shop = {key: state.get(f"{key} {state.set_number}", start_value(key)) for key in RANGES}
shop["share_large"] /= 100


# ---------------------------------------------------------------- the answer
@st.cache_data(max_entries=2000, show_spinner=False)
def from_service(shop: dict):
    return ask_service(shop, WAIT_S)  # an error is not kept, so the next visit asks again


curve_of = st.cache_data(demand_curve, max_entries=500, show_spinner=False)
improvements_of = st.cache_data(improvements, max_entries=2000, show_spinner=False)


def get_answer(shop: dict):
    if time.time() > state.get("ask_again", 0):
        try:
            answer, seconds = from_service(shop)
            return answer, f"Answered by the live service on AWS in {seconds:.1f}\u00a0s."
        except (OSError, ValueError):  # no answer in time, no connection, or an answer that cannot be read
            state.ask_again = time.time() + PAUSE_S
    return decide(shop), "The service on AWS is not awake yet, so this page calculated the date with the same model."


answer, source = get_answer(shop)
starting.empty()
load, limit = answer.estimated_load, answer.limit_per_day
BADGE = {"date": ("No warning", ":material/check_circle:", "blue"),
         "date_with_warning": ("Warning: almost full", ":material/warning:", "orange"),
         "no_date": ("No date", ":material/block:", "gray")}[answer.answer]


# ---------------------------------------------------------------- charts
def style(fig: go.Figure, height: int, **margin: int) -> go.Figure:
    fig.update_layout(height=height, margin={"l": 0, "r": 0, "t": 0, "b": 0} | margin, showlegend=False, barmode="overlay",
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", dragmode=False,
                      font={"family": "IBM Plex Sans, sans-serif", "size": 13, "color": MUTED},
                      hoverlabel={"bgcolor": PAPER, "font": {"color": INK}})
    fig.update_xaxes(showgrid=False, zeroline=False, fixedrange=True)
    fig.update_yaxes(showgrid=False, zeroline=False, fixedrange=True)
    return fig


def zone(fig: go.Figure, start: float, end: float, kind: str, **bar) -> None:
    """Hatched area for "warning" or "no date", so that both can be told apart without colour."""
    line, fill, shape = (WARN, WARN_FILL, "/") if kind == "warning" else (STOP, STOP_FILL, "x")
    pattern = {"shape": shape, "size": 7, "solidity": 0.12, "fgcolor": line, "bgcolor": fill}
    fig.add_bar(marker={"color": fill, "pattern": pattern, "line": {"width": 0}}, hoverinfo="skip", **bar | (
        {"x": [end - start], "base": [start], "y": [0], "orientation": "h"} if "width" in bar else
        {"x": [(start + end) / 2], "width": [end - start]}))


def load_chart() -> go.Figure:
    fig = go.Figure()
    warning, stop = 100 * WARNING_LOAD, 100 * MAX_LOAD
    fig.add_bar(x=[warning], y=[0], orientation="h", width=[1], marker={"color": TRACK, "line": {"width": 0}}, hoverinfo="skip")
    zone(fig, warning, stop, "warning", width=[1])
    zone(fig, stop, 100, "no date", width=[1])
    fig.add_shape(type="line", x0=stop, x1=stop, y0=-0.6, y1=0.6, line={"color": STOP, "width": 1.5, "dash": "dot"})
    fig.add_shape(type="line", x0=min(100 * load, 100), x1=min(100 * load, 100), y0=-0.7, y1=0.7, line={"color": ACCENT, "width": 5})
    for x, y, side, words, colour in [(warning - 1, 0.62, "right", "▲ warning above 90 %", WARN), (0, -1.5, "left", "0 %", MUTED),
                                      (50, -1.5, "center", "50 %", MUTED), (100.6, -1.5, "right", "⊘ no date above 95 %", STOP)]:
        fig.add_annotation(x=x, y=y, xanchor=side, yanchor="bottom", showarrow=False, text=words, font={"color": colour})
    fig.update_xaxes(range=[0, 100.6], visible=False)
    fig.update_yaxes(range=[-1.5, 1.6], visible=False)
    return style(fig, 92)


def demand_chart(curve: dict) -> go.Figure:
    low, high = RANGES["demand_per_day"]
    warning, no_date = curve["warning"], curve["no_date"]
    demand, days = curve["demand"], curve["days"]
    top = max([6.5, *(1.2 * d for d in days)])
    fig = go.Figure()
    if warning is not None:
        zone(fig, warning, no_date or high, "warning", y=[top])
        fig.add_vline(x=warning, line={"color": WARN, "width": 1.5, "dash": "dash"})
        fig.add_annotation(x=warning, y=1, yref="paper", yanchor="top", xanchor="right", showarrow=False, xshift=-4,
                           text="▲ warning", font={"color": WARN})
    if no_date is not None:
        zone(fig, no_date, high, "no date", y=[top])
        fig.add_vline(x=no_date, line={"color": STOP, "width": 1.5, "dash": "dot"})
        fig.add_annotation(x=high, y=1, yref="paper", yanchor="bottom", xanchor="right", showarrow=False, text="⊘ no date",
                           font={"color": STOP})
    hover = "%{x:.1f} orders a day: %{y:.1f} days<extra></extra>"
    parts = [(lambda d: warning is None or d <= warning, BAR, "solid"), (lambda d: warning is not None and d >= warning, WARN, "4px,3px")]
    for belongs, colour, dash in parts:
        points = [(d, v) for d, v in zip(demand, days) if belongs(d)]
        if points:
            fig.add_scatter(x=[d for d, _ in points], y=[v for _, v in points], mode="lines", hovertemplate=hover,
                            line={"color": colour, "width": 3, "dash": dash})
    if answer.p90_days:
        colour, symbol = (ACCENT, "circle") if answer.answer == "date" else (WARN, "triangle-up")
        fig.add_scatter(x=[shop["demand_per_day"]], y=[answer.p90_days], mode="markers", hovertemplate=hover,
                        marker={"color": colour, "symbol": symbol, "size": 14, "line": {"color": PAPER, "width": 2}})
        right = shop["demand_per_day"] < 2.6
        fig.add_annotation(x=shop["demand_per_day"], y=answer.p90_days, text=f"<b>Your shop: {answer.p90_days:.1f} days</b>", showarrow=False,
                           xanchor="left" if right else "right", yanchor="bottom", xshift=-4 if right else -10, yshift=16 if right else 10,
                           bgcolor=PAPER, font={"color": colour, "size": 14})
    else:
        fig.add_vline(x=shop["demand_per_day"], line={"color": ACCENT, "width": 3})
        right = shop["demand_per_day"] < 3.2  # low in the chart, where the curve never is
        fig.add_annotation(x=shop["demand_per_day"], y=0.1, yref="paper", text="<b>× Your shop: no date</b>", showarrow=False,
                           xanchor="left" if right else "right", xshift=8 if right else -8, bgcolor=PAPER, font={"color": INK, "size": 14})
    fig = style(fig, 345, t=24, b=46, l=38)
    fig.update_xaxes(range=[low, high], title={"text": "Orders per day", "standoff": 8, "font": {"size": 13}}, dtick=0.5, tick0=1.5, ticklabelstandoff=5)
    step = 2 if top < 13 else 5
    fig.update_yaxes(range=[0, top], showgrid=True, gridcolor=GRID, dtick=step, ticksuffix=" d", ticklabelstandoff=6)
    return fig


def improvement_chart(rows: list[dict]) -> go.Figure:
    """Bars for the date after each change. If the shop has no date today, bars for how full it would be."""
    has_date = answer.p90_days is not None
    today = answer.p90_days if has_date else 100 * load
    fig = go.Figure()
    for i, row in enumerate(rows):
        new = row["days"] if has_date else 100 * row["load"]
        y, saved = -i, today - new
        fig.add_bar(x=[min(new, today)], y=[y], orientation="h", width=0.24, marker={"color": BAR, "line": {"width": 0}}, hoverinfo="skip")
        if saved > 0:
            fig.add_bar(x=[saved], base=[new], y=[y], orientation="h", width=0.24, hoverinfo="skip",
                        marker={"color": GOOD_FILL, "line": {"width": 0}, "pattern": {"shape": "/", "size": 6, "solidity": 0.25, "fgcolor": GOOD, "bgcolor": GOOD_FILL}})
        fig.add_annotation(x=0, y=y + 0.17, xanchor="left", yanchor="bottom", showarrow=False, text=row["name"], font={"color": INK, "size": 14}, bgcolor=PAPER, borderpad=0)
        if has_date:
            change = 100 * (new / today - 1)
            note = "same" if abs(change) < 1 else f"{change:+.0f} %".replace("-", "−")
            text = f"<b>{new:.1f} days</b>  <span style='color:{GOOD if change <= -1 else MUTED}'>{note}</span>"
        else:
            text = f"<b>{new:.1f} % full</b>  " + (f"<span style='color:{GOOD}'>{row['days']:.1f} days</span>" if row["days"] else "no date")
        fig.add_annotation(x=1.02 * max(today, new), y=y, xanchor="left", yanchor="middle", showarrow=False, text=text, font={"color": INK, "size": 13})
    goal, words = (today, f"today: {today:.1f} days") if has_date else (100 * MAX_LOAD, "⊘ no date above 95 %")
    fig.add_shape(type="line", x0=goal, x1=goal, y0=0.55, y1=0.75 - len(rows), line={"color": MUTED, "width": 1.5, "dash": "dash"}, layer="below")
    fig.add_annotation(x=goal, y=0.58, xanchor="right" if has_date else "center", yanchor="bottom", showarrow=False, text=words)
    fig.update_xaxes(range=[0, (1.55 if has_date else 1.8) * today], visible=False)
    fig.update_yaxes(range=[0.7 - len(rows), 0.95], visible=False)
    return style(fig, 285)


# ---------------------------------------------------------------- the page
STATIC = {"displayModeBar": False, "staticPlot": True}
# Streamlit has a switch for light and dark, but hidden in the menu at the top right, and no command for it. This button operates the menu.
# It uses internal names of Streamlit 1.69 (the version is fixed in requirements.txt); if they are missing, the button does not appear.
THEME_BUTTON = st.components.v2.component(
    "theme_button",
    html="<button type='button' hidden></button>",
    css="""button {font: 500 0.9rem var(--st-font); color: var(--st-text-color); background: var(--st-background-color); cursor: pointer;
                   border: 1px solid var(--st-border-color); border-radius: var(--st-button-radius); padding: 0.45rem 0.8rem; white-space: nowrap}
           button:hover, button:focus-visible {border-color: var(--st-primary-color); color: var(--st-primary-color)}""",
    js="""export default function ({parentElement, data, setStateValue}) {
        const button = parentElement.querySelector("button")
        const menu = () => document.querySelector("[data-testid='stMainMenu'] button, button[data-testid='stMainMenu']")
        const isDark = () => {
            const [r, g, b] = getComputedStyle(document.querySelector(".stApp")).backgroundColor.match(/[0-9.]+/g).map(Number)
            return r + g + b < 384
        }
        // Reports every change of the look (this button, the menu or the computer), so that Python draws the charts again
        const check = () => {
            const dark = isDark()
            button.textContent = dark ? "☀ Light mode" : "☾ Dark mode"
            button.hidden = !menu()
            if (dark === data.dark) parentElement.reported = undefined
            else if (parentElement.reported !== dark) {
                parentElement.reported = dark
                setStateValue("dark", dark)
            }
        }
        button.onclick = () => {
            const name = isDark() ? "Light" : "Dark"
            let tries = 0
            menu().click()
            const wait = setInterval(() => {
                const item = document.querySelector(`[data-testid='stMainMenuItem-theme-${name}']`)
                if (item) item.click()
                if (item || ++tries > 40) clearInterval(wait)
                if (item) setTimeout(() => document.querySelector("[data-testid='stMainMenuPopover']") && menu().click(), 100)
            }, 25)
        }
        // Streamlit calls this function again after every change and does not stop the old timer: only one may run (BUG_LOG B15)
        clearInterval(parentElement.timer)
        parentElement.timer = setInterval(check, 300)
        check()
        return () => clearInterval(parentElement.timer)
    }""")

with st.container(horizontal=True, vertical_alignment="center"):
    st.title("Which delivery date can this factory promise?", anchor=False, width="stretch")
    THEME_BUTTON(data={"dark": DARK}, key="theme_button", width="content", height="content", on_dark_change=lambda: None)
st.caption("A machine-learning model that learned from 1,600 runs of a factory simulation. Choose an example or move a slider.")


def try_it() -> None:
    st.write("Start from an example")
    with st.container(horizontal=True, gap="small"):
        for name, example in EXAMPLES.items():
            st.button(name, key=name, type="primary" if shop == example else "secondary", on_click=load_example, args=[name])
    st.caption("A shop is a small factory that builds to order. Quiet, normal and busy: the same shop with 2, 3 and 4 orders a day. "
               "Too full: 3 orders a day, but only 3 fitters instead of 6.")

    left, right = st.columns(2)
    with left, st.container(key="answer" if answer.p90_days else "no_answer", height="stretch"):
        card = st.card("Promise the customer", border=True, elevated=True, height="stretch")
        with card:
            st.badge(BADGE[0], icon=BADGE[1], color=BADGE[2])
            if answer.p90_days is None:
                st.metric("Date", "No promise", label_visibility="collapsed")
                st.write(f"The shop {'gets more orders than it can ship' if load > 1 else 'is too close to its limit'}: it can ship about {limit:.1f} orders a day and receives {shop['demand_per_day']:.1f}." if load > MAX_LOAD
                         else "This shop is fuller than every shop the model has learned from. A date would be a guess.")
            else:
                st.metric("Date", f"{answer.p90_days:.1f} days", label_visibility="collapsed")
                st.write("9 out of 10 orders ship within this time." + (
                    " The shop is almost full: dates like this were often too early in the test." if answer.answer == "date_with_warning" else ""))
            st.caption(f"{shop['demand_per_day']:.1f} orders a day, {shop['crew_size']} fitters, {100 * shop['share_large']:.0f}\u00a0% large orders. {source}")
    with right, st.card(f"How full is the shop? {100 * load:.1f} %", border=True, elevated=True, height="stretch"):
        st.plotly_chart(load_chart(), config=STATIC, theme=None, key="load", alt=f"The shop is {100 * load:.1f} % full")
        st.caption(f"It can ship about {limit:.1f} orders a day and receives {shop['demand_per_day']:.1f}. Above 90 % the date comes with a warning, "
                   "above 95 % there is no date.")

    with st.container(border=True):
        for column, (key, label, low, high, step, form) in zip(st.columns(3, gap="medium"), [
                ("demand_per_day", "Orders per day", *RANGES["demand_per_day"], 0.1, "%.1f"),
                ("crew_size", "Fitters", 3, 8, 1, "%d"),
                ("share_large", "Large orders", 10, 50, 5, "%d %%")]):
            slider(column, key, label, low, high, step, form)
        with st.expander("Machines and test stand (6 more settings)"):
            for i, (key, label, low, high, step, form) in enumerate([
                    ("machining_mtbf_h", "Machines: hours between breakdowns", 50, 400, 10, "%d h"),
                    ("machining_mttr_h", "Machines: hours per repair", 2.0, 12.0, 0.5, "%.1f h"),
                    ("changeover_h", "Machines: hours per changeover", 0.5, 4.0, 0.5, "%.1f h"),
                    ("testbay_mtbf_h", "Test stand: hours between breakdowns", 60, 400, 10, "%d h"),
                    ("testbay_mttr_h", "Test stand: hours per repair", 2.0, 16.0, 0.5, "%.1f h"),
                    ("testbay_buffer", "Test stand: waiting places", 1, 6, 1, "%d")]):
                if i % 3 == 0:
                    row = st.columns(3, gap="medium")
                slider(row[i % 3], key, label, low, high, step, form,
                       help="The model has learned no effect of the waiting places." if key == "testbay_buffer" else None)

    left, right = st.columns(2)
    with left, st.card("What if more orders come?", caption="Date in days. The last orders cost the most time.", border=True, elevated=True, height="stretch"):
        curve = curve_of(shop | {"demand_per_day": 1.5})  # the curve is the same for every demand
        st.plotly_chart(demand_chart(curve), config={"displayModeBar": False}, theme=None, key="demand",
                        alt="Delivery date for every number of orders per day")
    rows = improvements_of(shop)
    today = f"today {answer.p90_days:.1f} days" if answer.p90_days else "today there is no date, so the bars show how full it would be"
    with right, st.card("What would make this shop faster?", caption=f"One change at a time; {today}.", border=True, elevated=True, height="stretch"):
        if rows:
            rows = sorted(rows, key=lambda r: r["days"] if answer.p90_days and r["days"] else r["load"])
            st.plotly_chart(improvement_chart(rows), config=STATIC, theme=None, key="improvements", alt="; ".join(
                f"{r['name']}: " + (f"{r['days']:.1f} days" if r["days"] else "no date") for r in rows))
        st.caption("The model is typically wrong by 6.5 %, and more in very busy shops. Small differences are a hint, not a decision.")


def how_it_works() -> None:
    st.subheader("The factory", anchor=False)
    st.write("A **job shop** is a factory that builds different products to order, not one product in large numbers. This one builds heavy equipment. Every order is **machined** on one of 2 machines, **assembled** in one of 4 bays, **tested** on the only "
             "test stand and shipped. The same team of fitters does assembly and test. Machines and the test stand break down, so orders wait "
             "at every step, and this waiting makes the delivery date hard to predict.")
    st.image(ROOT / "images" / ("job_shop_dark.png" if DARK else "job_shop.png"), width="stretch",
             alt="The simulated job shop: orders pass machining, assembly, test and shipping")
    st.caption("The blue words are the 9 settings that you can change in this app.")

    steps = st.columns(3)
    for column, title, words in zip(steps, ("1 · Simulate", "2 · Learn", "3 · Answer"), (
            "The factory exists only on the computer, as a **discrete-event simulation**: a model that jumps from event to event (an order arrives, "
            "a machine breaks down, a repair ends). 400 different shops were simulated 4 times each: 1,600 runs of 210 days.",
            "A **machine-learning model** learned from these runs which settings lead to which delivery date. It also gets formulas from "
            "queueing theory, which say how full each part of the shop is. Such a fast stand-in for a simulation is called a *surrogate*.",
            "The date is the **90th percentile of the lead time (p90)**: 9 out of 10 orders ship within it. The model answers in milliseconds "
            "and gives no date when the shop is too full.")):
        with column, st.card(title, border=True, elevated=True, height="stretch"):
            st.write(words)

    left, right = st.columns(2, gap="medium")
    with left:
        st.subheader("How good is it?", anchor=False)
        st.write("The model was tested once, on **73 shops it had never seen**.")
        st.markdown("- The date is typically wrong by **6.5 %**, about 5 hours on a date of 3 days. A perfect model would show 3.4 %, because of chance.\n"
                    "- **66 of 73** dates were within 10 % of the simulation.\n"
                    "- **89 %** of the orders shipped within the promised date. The goal was 90\u00a0%.")
    with right:
        st.subheader("What it cannot do", anchor=False)
        st.markdown("- **Very busy shops are the weak point:** there the error is about twice as large, and the dates are often too early.\n"
                    "- It knows only this kind of shop. It cannot say what a third machine would change.\n"
                    "- All data is synthetic, and it is not connected to a real factory.")

    st.subheader("The model in AnyLogic", anchor=False)
    st.image(ROOT / "images" / "anylogic_model.png", width="stretch", alt="The simulation model in the AnyLogic editor")
    st.caption("The simulation software behind it. The row in the middle is the way of an order, from its arrival (source) to its shipping (sink). "
               "At a \"seize\" block the order waits until a machine, a bay, a fitter or the test stand is free.")


page, explanation = st.tabs(["Try it", "How it works"])
with page:
    try_it()
with explanation:
    how_it_works()

st.divider()
st.caption("A portfolio project by Luigi Fumagalli. All data is synthetic.")
with st.container(horizontal=True, gap="small"):
    st.link_button("Code on GitHub", GITHUB, icon=":material/code:")
    st.link_button("API", API, icon=":material/api:")
    st.link_button("LinkedIn", LINKEDIN, icon=":material/person:")
