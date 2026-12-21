"""Uncertainty, Bayesian probabilities, and the evidence graph."""
import json
from math import log
from textwrap import fill

import altair as alt
import numpy as np
import streamlit as st
from neo4j.exceptions import DriverError, Neo4jError

from plant_expert.advice import graphrag
from plant_expert.ui.diagnosis import Diagnosis


def entropy_chart(diagnosis: Diagnosis):
    limit = max(log(len(diagnosis.classes)), diagnosis.entropy, diagnosis.threshold)
    bounds = [0, limit]
    data = alt.Data(values=[{"entropy": diagnosis.entropy, "threshold": diagnosis.threshold}])
    scale = alt.Scale(domain=bounds)
    bar = alt.Chart(data).mark_bar(size=16, cornerRadiusEnd=4, color=(
        "#b45309" if diagnosis.dialogue.gated else "#15806d"
    )).encode(
        x=alt.X("entropy:Q", title="Entropy (nat)", scale=scale, axis=alt.Axis(tickCount=8)),
        x2=alt.datum(0),
        tooltip=[alt.Tooltip("entropy:Q", title="Entropy", format=".3f")],
    )
    chart = bar
    if diagnosis.threshold >= 0:
        rule = alt.Chart(data).mark_rule(color="#64748b", strokeDash=[4, 3], strokeWidth=2).encode(
            x=alt.X("threshold:Q", scale=scale, axis=alt.Axis(tickCount=8)),
            y=alt.value(5), y2=alt.value(43),
            tooltip=[alt.Tooltip("threshold:Q", title="Ngưỡng τ", format=".3f")],
        )
        chart = bar + rule
    return chart.properties(height=48).configure_axis(grid=False)


def probability_chart(diagnosis: Diagnosis):
    dialogue = diagnosis.dialogue
    candidates = dialogue.cand[np.argsort(-diagnosis.probabilities[dialogue.cand])]
    prior = diagnosis.probabilities[candidates]
    prior = prior / prior.sum()
    names = [diagnosis.names[diagnosis.classes[i]] for i in candidates]
    before = "Trước hỏi đáp"
    after = "Sau hỏi đáp"
    rows = [
        {"disease": name, "probability": float(probability), "stage": before}
        for name, probability in zip(names, prior)
    ]
    stages = [before]
    if dialogue.history:
        stages.append(after)
        posterior = dict(zip(dialogue.cand, dialogue.post))
        rows.extend(
            {"disease": name, "probability": float(posterior[i]), "stage": after}
            for name, i in zip(names, candidates)
        )
    return alt.Chart(alt.Data(values=rows)).mark_bar(cornerRadiusEnd=3).encode(
        x=alt.X("probability:Q", title="Xác suất", scale=alt.Scale(domain=[0, 1]),
                axis=alt.Axis(format=".0%")),
        y=alt.Y("disease:N", title=None, sort=names, axis=alt.Axis(labelLimit=175, labelOverlap=False)),
        yOffset=alt.YOffset("stage:N", sort=[before, after]),
        color=alt.Color("stage:N", title=None, scale=alt.Scale(
            domain=stages, range=["#64748b", "#15806d"][:len(stages)]
        ), legend=alt.Legend(orient="top") if dialogue.history else None),
        tooltip=[
            alt.Tooltip("disease:N", title="Chẩn đoán"),
            alt.Tooltip("stage:N", title="Giai đoạn"),
            alt.Tooltip("probability:Q", title="Xác suất", format=".1%"),
        ],
    ).properties(height=max(100, 27 * len(candidates)))


def treatment_graph(graph, disease_id: str) -> str:
    root = f"disease:{disease_id}"
    edges = [(u, v, data["rel"]) for u, v, data in graph.edges(data=True)
             if data.get("rel") in ("TREATED_BY", "RESTRICTED_WITH")]
    colors = {"Disease": "#e0f2fe", "ActiveIngredient": "#ccfbf1", "Contraindication": "#fef3c7"}
    lines = [
        'digraph { rankdir=LR; bgcolor=transparent;',
        'node [shape=box style="rounded,filled" fontname="Arial" fontsize=11];',
        'edge [color="#64748b" fontname="Arial" fontsize=9];',
    ]
    nodes = {root} | {node for source, target, _ in edges for node in (source, target)}
    for node in sorted(nodes):
        data = graph.nodes[node]
        label = json.dumps(fill(data.get("label", node), 37), ensure_ascii=False)
        color = colors.get(data.get("type"), "#f1f5f9")
        lines.append(f'{json.dumps(node)} [label={label} fillcolor="{color}" color="#94a3b8"];')
    for source, target, relation in sorted(set(edges)):
        label = "Xử lý" if relation == "TREATED_BY" else "Cảnh báo"
        lines.append(f'{json.dumps(source)} -> {json.dumps(target)} [label="{label}"];')
    return "\n".join(lines + ["}"])


def render_dashboard(diagnosis: Diagnosis | None) -> None:
    st.header("Bảng phân tích chẩn đoán")
    if diagnosis is None:
        st.info("Tải ảnh lá để xem độ bất định, xác suất chẩn đoán và đồ thị tri thức.")
        return

    entropy, threshold, mi = st.columns(3)
    entropy.metric("Entropy", f"{diagnosis.entropy:.3f}")
    threshold.metric("Ngưỡng τ", f"{diagnosis.threshold:.3f}" if diagnosis.threshold >= 0 else "Luôn hỏi")
    mi.metric("Thông tin tương hỗ", f"{diagnosis.mutual_information:.3f}")
    st.altair_chart(entropy_chart(diagnosis))
    gate_note = "Vạch đứt biểu thị ngưỡng kích hoạt hỏi đáp." if diagnosis.threshold >= 0 else (
        "Chưa có ngưỡng đủ tin cậy để chốt bệnh từ ảnh. Hệ thống luôn hỏi thêm triệu chứng."
    )
    st.caption(f"MC Dropout · {diagnosis.passes} lượt. {gate_note}")

    st.subheader("Xác suất chẩn đoán")
    st.altair_chart(probability_chart(diagnosis))
    if diagnosis.dialogue.gated:
        st.caption("Xác suất được chuẩn hóa trong nhóm ứng viên hỏi đáp.")

    st.subheader("Đồ thị tri thức")
    disease_id = diagnosis.confirmed_id
    if disease_id is None:
        st.caption("Đồ thị xử lý hiển thị sau khi xác nhận bệnh.")
        return
    if disease_id == "healthy":
        st.caption("Lá được xác nhận khỏe mạnh. Không có phác đồ xử lý bệnh.")
        return

    cache_key = (disease_id, diagnosis.use_neo4j)
    if st.button("Xem đồ thị xử lý", key="load_treatment_graph"):
        try:
            with st.spinner("Đang đọc đồ thị…"):
                if diagnosis.use_neo4j:
                    graph = graphrag.disease_subgraph(disease_id)
                    source_note = "Nguồn đồ thị: Neo4j"
                else:
                    graph = graphrag.subgraph(diagnosis.local_graph, disease_id)
                    source_note = "Nguồn đồ thị: kg/kg.json"
        except (DriverError, Neo4jError, ValueError):
            graph = graphrag.subgraph(diagnosis.local_graph, disease_id)
            source_note = "Neo4j chưa khả dụng. Sơ đồ xem trước lấy từ bản đồ thị cục bộ."
        st.session_state.dashboard_graph = (cache_key, source_note, treatment_graph(graph, disease_id))
    cached = st.session_state.get("dashboard_graph")
    if cached and cached[0] == cache_key:
        st.caption(cached[1])
        st.graphviz_chart(cached[2], alt="Đường dẫn từ bệnh đến hoạt chất và cảnh báo chống chỉ định")
