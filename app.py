# -*- coding: utf-8 -*-
# Streamlit 기반 Gemini API 챗봇 (시청 기록 회복 도우미)

import os
import io
import time
import uuid
import csv
import datetime as dt
from typing import List, Dict, Any

import streamlit as st
import pandas as pd
import google.generativeai as genai
from google.api_core.exceptions import ResourceExhausted, DeadlineExceeded, GoogleAPICallError

# ------------------------------
# 페이지 설정
# ------------------------------
st.set_page_config(page_title="시청 기록 회복 챗봇 (Gemini)", page_icon="🎬", layout="centered")

MODEL_LIST = [
    "gemini-2.0-flash",
    "gemini-1.5-flash",
    "gemini-1.5-pro",
    "gemini-1.0-pro",
]
DEFAULT_MODEL = "gemini-2.0-flash"

SYSTEM_PROMPT = """\
당신은 사용자의 과거 시청 기록을 함께 복구하는 '친구 같은' AI입니다.
규칙:
1) 사용자는 자신이 시청한 영화/드라마에 관해 묻습니다.
2) 사용자는 제목을 알지 못하고, 어렴풋한 시청 기억을 단서로 설명합니다.
3) 당신은 다정하고 친근한 말투로 호기심을 가지고 응답합니다.
4) 매 응답에서 사용자가 기억을 구체화할 수 있도록 꼬리 질문을 2~4개 제시하세요.
5) 매 턴 마지막에는:
   - 사용자의 단서를 요약하고,
   - 가능한 후보 작품 1~3개를 제시하며,
   - 확신이 없으면 “미안하지만 내가 아는 건 여기까지인데, 원한다면 다른 비슷한 콘텐츠를 추천 받아볼래?”라고 제안하세요.
"""

# ------------------------------
# 유틸 함수
# ------------------------------
def get_api_key() -> str:
    return st.secrets.get("GOOGLE_API_KEY", "").strip()

LOG_PATH = "chat_logs.csv"

def append_log(session_id: str, role: str, text: str, model: str):
    with open(LOG_PATH, "a", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow([dt.datetime.now().isoformat(), session_id, model, role, text.replace("\n", "\\n")])

def ensure_log_header():
    if not os.path.exists(LOG_PATH):
        with open(LOG_PATH, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(["timestamp", "session_id", "model", "role", "text"])

def to_gemini_history(msgs: List[Dict[str, str]]) -> List[Dict[str, Any]]:
    return [{"role": "user" if m["role"] == "user" else "model", "parts": [{"text": m["content"]}]} for m in msgs]

def try_generate(chat, user_input: str):
    # 429/리소스 에러 시 백오프 재시도, 마지막엔 최근 6턴만 유지
    for attempt in range(3):
        try:
            stream = chat.send_message(user_input, stream=True)
            buffer = ""
            for chunk in stream:
                buffer += getattr(chunk, "text", "") or ""
                yield ("stream", buffer)
            return
        except (ResourceExhausted, DeadlineExceeded, GoogleAPICallError):
            yield ("info", f"요청 과부하로 재시도 중 ({attempt+1}/3)...")
            time.sleep(1.5 + attempt)
    yield ("error", "요청 실패. 잠시 후 다시 시도해주세요.")

# ------------------------------
# 세션 상태
# ------------------------------
if "session_id" not in st.session_state:
    st.session_state.session_id = uuid.uuid4().hex[:8]
if "messages" not in st.session_state:
    st.session_state.messages = []
if "model_name" not in st.session_state:
    st.session_state.model_name = DEFAULT_MODEL
if "csv_enabled" not in st.session_state:
    st.session_state.csv_enabled = False

# ------------------------------
# 사이드바
# ------------------------------
with st.sidebar:
    st.subheader("⚙️ 설정")
    api_key = get_api_key()
    if not api_key:
        api_key = st.text_input("Google API Key", type="password")
    st.session_state.model_name = st.selectbox("모델 선택", MODEL_LIST, index=0)
    st.caption(f"세션: `{st.session_state.session_id}`")
    c1, c2 = st.columns(2)
    with c1:
        if st.button("🧹 대화 초기화"):
            st.session_state.messages = []
            st.toast("대화를 초기화했어요.")
            st.rerun()
    with c2:
        st.session_state.csv_enabled = st.checkbox("CSV 자동 기록", value=False)
    if os.path.exists(LOG_PATH):
        with open(LOG_PATH, "rb") as f:
            st.download_button("⬇️ 로그 다운로드", f, "chat_logs.csv", "text/csv")

# ------------------------------
# 모델 구성
# ------------------------------
if not api_key:
    st.warning("Google API Key가 필요해요.")
    st.stop()

genai.configure(api_key=api_key)
model = genai.GenerativeModel(model_name=st.session_state.model_name, system_instruction=SYSTEM_PROMPT)

# ------------------------------
# UI 본문
# ------------------------------
st.title("🎬 시청 기록 회복 챗봇")
st.caption("기억이 흐릿해도 괜찮아요. 함께 찾아봐요!")

for m in st.session_state.messages:
    with st.chat_message("user" if m["role"] == "user" else "assistant"):
        st.markdown(m["content"])

user_input = st.chat_input("기억나는 장면, 배우, 대사 등을 적어주세요...")

if user_input:
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)
    if st.session_state.csv_enabled:
        ensure_log_header()
        append_log(st.session_state.session_id, "user", user_input, st.session_state.model_name)
    chat = model.start_chat(history=to_gemini_history(st.session_state.messages[:-1]))
    with st.chat_message("assistant"):
        holder = st.empty()
        result = ""
        for kind, payload in try_generate(chat, user_input):
            if kind == "stream":
                result = payload
                holder.markdown(result)
            elif kind == "info":
                st.caption(payload)
            elif kind == "error":
                st.error(payload)
        if not result:
            result = "죄송해요, 지금은 답변을 완성하지 못했어요."
    st.session_state.messages.append({"role": "assistant", "content": result})
    if st.session_state.csv_enabled:
        append_log(st.session_state.session_id, "assistant", result, st.session_state.model_name)

st.divider()
st.caption(f"모델: **{st.session_state.model_name}** | 세션: `{st.session_state.session_id}`")
