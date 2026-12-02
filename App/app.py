"""CO3101 B1 local Streamlit demo."""

from hashlib import sha256
from pathlib import Path
from statistics import mean
import sys

import altair as alt
import pandas as pd
import pymupdf as fitz
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(APP_DIR.parent))

from App.results import DATASETS, METHODS, labeled_questions, load_runs, merge_run, sample_runs
from src.extraction.image_extractor import render_slide_page
from src.retrieval import build_pdf_index

COLORS = ["#116B60", "#345C89", "#A76039"]
NDCG, RECALL, CORRECT = "nDCG@5", "Recall@5", "Số câu đúng top 5"
BENCHMARK, LIVE = "Kết quả thực nghiệm", "Truy hồi trên PDF"
PDF_ERRORS = (ValueError, RuntimeError, fitz.FileDataError)


def benchmark_summary(runs, question_count):
    records = []
    for method in METHODS:
        if method in runs:
            score = runs[method].summary
            records.append({
                "Phương pháp": method,
                NDCG: score.ndcg,
                RECALL: score.recall,
                CORRECT: score.correct,
            })
    scores = pd.DataFrame(records)
    if scores[[NDCG, RECALL, CORRECT]].isna().all().all():
        st.caption("Tệp hiện có dữ liệu từng câu. Tải thêm JSON hoặc CSV tổng hợp để xem bảng chỉ số.")
        return

    table, chart = st.columns([1.12, 1], gap="medium")
    with table:
        st.markdown("#### Bảng so sánh")
        display = scores.copy()
        display[CORRECT] = ["—" if pd.isna(count) else f"{int(count)}/{question_count}" for count in scores[CORRECT]]
        st.dataframe(
            display,
            hide_index=True,
            column_config={
                NDCG: st.column_config.NumberColumn(format="%.4f"),
                RECALL: st.column_config.NumberColumn(format="%.4f"),
            },
        )
        st.caption("nDCG@5 đo thứ hạng của trang đúng. Recall@5 đo tỷ lệ trang đúng có mặt trong top 5.")
    with chart:
        metrics = [metric for metric in (NDCG, RECALL, CORRECT) if scores[metric].notna().any()]
        metric = st.segmented_control("Chỉ số biểu đồ", metrics, default=metrics[0], key="chart_metric")
        if metric:
            maximum = question_count if metric == CORRECT else 1
            axis = alt.X(f"{metric}:Q", title=None, axis=alt.Axis(tickCount=5), scale=alt.Scale(domain=[0, maximum]))
            plot = (
                alt.Chart(scores.dropna(subset=[metric]))
                .mark_bar(cornerRadiusEnd=4, size=16)
                .encode(
                    x=axis,
                    y=alt.Y("Phương pháp:N", sort=list(METHODS), title=None, axis=alt.Axis(labelLimit=150)),
                    color=alt.Color("Phương pháp:N", legend=None, scale=alt.Scale(domain=list(METHODS), range=COLORS)),
                    tooltip=["Phương pháp", alt.Tooltip(f"{metric}:Q", format=".0f" if metric == CORRECT else ".4f")],
                )
                .properties(height=106)
            )
            st.altair_chart(plot, width="stretch", alt=f"Biểu đồ so sánh {metric} theo phương pháp")


def benchmark_preview(dataset, candidate_ids, pdf, image_files):
    if not pdf and not image_files:
        return
    images = {Path(upload.name).stem.casefold(): upload for upload in image_files}
    page_numbers = {}
    if dataset.key == "W5" and pdf:
        page_numbers = {page_id: number for number in range(1, dataset.pages + 1) if (page_id := f"FSKN_09_p{number:03d}") in candidate_ids}
    choices = [page for page in candidate_ids if page.casefold() in images or page in page_numbers]
    if not choices:
        st.caption("Hãy tải ảnh có tên trùng mã trang. PDF xem trước theo số trang được hỗ trợ cho FSKN 09.")
        return
    page = st.selectbox("Trang xem trước", choices, key="benchmark_preview")
    try:
        if page.casefold() in images:
            st.image(images[page.casefold()].getvalue(), caption=page, width="stretch")
        else:
            st.image(render_slide_page(pdf.getvalue(), page_numbers[page]), caption=page, width="stretch")
    except (OSError, *PDF_ERRORS):
        st.error("Không mở được ảnh hoặc trang PDF này. Hãy kiểm tra tệp xem trước.")


def benchmark_details(dataset, runs, pdf, images):
    questions = sorted({qid for run in runs.values() for qid in run.queries})
    using_example = not questions and dataset.key == "W5"
    if using_example:
        runs = sample_runs(dataset)
        questions = ["Q010"]
    st.markdown("### Tra cứu theo câu hỏi")
    if not questions:
        st.caption("Tải JSON chi tiết để xem câu hỏi, trang đúng và top 5.")
        return
    if using_example:
        st.caption("Ví dụ Q010 từ notebook W6. Tải JSON chi tiết để tra cứu thêm.")
    selected = st.selectbox("Mã câu hỏi", questions, key=f"question_{dataset.key}")
    rows = {method: runs[method].queries[selected] for method in METHODS if method in runs and selected in runs[method].queries}
    query = next((row.query for row in rows.values() if row.query), "")
    gold = next((row.relevant_pages for row in rows.values() if row.relevant_pages), ())
    if len({row.query for row in rows.values() if row.query}) > 1 or len({frozenset(row.relevant_pages) for row in rows.values() if row.relevant_pages}) > 1:
        st.warning("Nội dung câu hỏi hoặc nhãn trang khác nhau giữa các tệp. Kiểm tra dữ liệu trước khi so sánh.")
    with st.container(key="question_panel"):
        st.text(query or "Tệp chưa cung cấp nội dung câu hỏi.")
        st.text(f"Trang đúng  ·  {', '.join(gold)}" if gold else "Tệp chưa cung cấp nhãn trang đúng.")
    candidates = dict.fromkeys(gold)
    for column, (method, row) in zip(st.columns(len(rows)), rows.items()):
        with column:
            st.markdown(f"#### {method}")
            relevant = row.relevant_pages or gold
            right_ranks = [str(rank) for rank, page in enumerate(row.top5, 1) if page in relevant]
            status = f"Trang đúng ở hạng {', '.join(right_ranks)}" if right_ranks else "Không có trang đúng trong top 5"
            st.caption(status if relevant else "Chưa có nhãn trang đúng")
            candidates.update(dict.fromkeys(row.top5))
            if row.top5:
                ranking = pd.DataFrame({"Hạng": range(1, len(row.top5) + 1), "Mã trang": row.top5})
                highlighted = ranking.style.map(
                    lambda page: "background-color: #C9EFDF; color: #114237; font-weight: bold" if page in relevant else "",
                    subset=["Mã trang"],
                )
                st.dataframe(highlighted, hide_index=True, row_height=30)
            else:
                st.caption("Tệp chưa có danh sách trang truy hồi.")
    if dataset.key == "W5" and selected == "Q010" and all(
        method in rows and rows[method].top5[:1] == (page_id,)
        for method, page_id in zip(METHODS, ("FSKN_09_p007", "FSKN_09_p007", "FSKN_09_p017"))
    ) and "FSKN_09_p007" not in rows[METHODS[2]].top5:
        st.caption("Trang 7 nêu phương pháp kiểm tra trong phòng thí nghiệm. Trang 17 nói về virus và thiếu thông tin trả lời câu hỏi.")
    benchmark_preview(dataset, candidates, pdf, images)


def benchmark():
    key = st.segmented_control("Bộ dữ liệu", list(DATASETS), default="W5", key="dataset", selection_mode="single") or "W5"
    dataset = DATASETS[key]
    st.subheader(f"{key}  ·  {dataset.name}")
    st.caption(f"{dataset.questions} câu hỏi  ·  {dataset.pages} trang ứng viên")
    with st.expander("Tải kết quả và ảnh slide"):
        uploads = st.file_uploader(
            f"JSON kết quả hoặc CSV tổng hợp {key}", type=["json", "csv"],
            accept_multiple_files=True, key=f"results_{key}",
        )
        pdf = st.file_uploader("PDF FSKN 09 để xem trước", type="pdf", key="preview_pdf") if key == "W5" else None
        images = st.file_uploader(
            "Ảnh trang đặt tên theo mã trang", type=["png", "jpg", "jpeg", "webp"],
            accept_multiple_files=True, key=f"preview_images_{key}",
        )

    runs = {}
    for upload in uploads:
        try:
            staged = dict(runs)
            for run in load_runs(upload.name, upload.getvalue(), dataset):
                staged[run.method] = merge_run(staged.get(run.method), run)
            runs = staged
        except (ValueError, TypeError, OverflowError) as exc:
            st.error(f"{upload.name} · {exc}")
    if runs:
        st.caption("Nguồn số liệu  ·  Tệp tải lên")
    else:
        runs = sample_runs(dataset)
        st.caption("Nguồn số liệu  ·  Bảng mẫu đã xác nhận")
    benchmark_summary(runs, dataset.questions)
    if key == "W4":
        st.caption("Tập vidore/docvqa_test_subsampled, split test. Kết quả chấm bằng mã đánh giá của nhóm.")
    st.divider()
    benchmark_details(dataset, runs, pdf, images)


def live_evaluation(index):
    with st.expander("Đánh giá bằng CSV có nhãn"):
        labels = st.file_uploader("CSV câu hỏi và trang đúng", type="csv", key="live_labels")
        if not labels:
            st.caption("Dùng cột question_vi và pdf_page. Có thể thêm question_id. Trang đầu PDF là trang 1.")
            st.session_state.pop("evaluation", None)
            return
        label_key = sha256(labels.getvalue()).hexdigest()
        saved = st.session_state.get("evaluation")
        if saved and saved[0] != label_key:
            st.session_state.pop("evaluation", None)
        if st.button("Chạy đánh giá", key="evaluate_live"):
            try:
                questions = labeled_questions(labels.getvalue(), len(index.page_ids))
                results = [index.evaluate(*question) for question in questions]
                st.session_state.evaluation = (label_key, results)
            except ValueError as exc:
                st.error(str(exc))
        if "evaluation" in st.session_state:
            results = st.session_state.evaluation[1]
            left, middle, right = st.columns(3)
            left.metric(NDCG, f"{mean(row.ndcg_at_5 for row in results):.4f}")
            middle.metric(RECALL, f"{mean(row.recall_at_5 for row in results):.4f}")
            right.metric("Số câu đã chấm", len(results))


def live():
    st.subheader("Tìm trang trong PDF của bạn")
    setup, search = st.columns([.76, 1.24], gap="large")
    with setup:
        st.markdown("#### Tài liệu")
        upload = st.file_uploader("Tệp PDF", type="pdf", key="live_pdf")
        languages = {"vie": "Tiếng Việt (vie)", "eng": "Tiếng Anh (eng)"}
        language = st.selectbox("Ngôn ngữ OCR", list(languages), format_func=languages.get, key="language")
        pdf = upload.getvalue() if upload else None
        identity = (sha256(pdf).hexdigest(), upload.name, language) if pdf is not None else None
        if st.session_state.get("index_input") != identity:
            for name in ("index", "retrieval_result", "evaluation"):
                st.session_state.pop(name, None)
            st.session_state.index_input = identity
        if st.button("Tạo chỉ mục", type="primary", disabled=upload is None, key="index_pdf"):
            progress = st.progress(0.0, text="Đang chuẩn bị OCR…")

            def update(done, total):
                progress.progress(done / total, text=f"Đã đọc {done}/{total} trang")

            try:
                st.session_state.index = build_pdf_index(pdf, language, progress=update)
                progress.empty()
            except PDF_ERRORS as exc:
                progress.empty()
                st.error(f"Không tạo được chỉ mục. {exc}")
        index = st.session_state.get("index")
        if index is not None:
            st.success(f"Chỉ mục sẵn sàng · {len(index.page_ids)} trang")
            if index.empty_pages:
                st.caption(f"OCR không nhận được chữ trên {index.empty_pages} trang.")

    with search:
        st.markdown("#### Câu hỏi")
        with st.form("search_pdf"):
            query = st.text_input("Nhập câu hỏi", placeholder="Ví dụ · Phương pháp kiểm tra được trình bày ở đâu?")
            submitted = st.form_submit_button("Truy hồi", disabled=index is None, type="primary")
        if index is None:
            st.caption("Tải PDF và tạo chỉ mục để bắt đầu.")
        elif submitted:
            try:
                st.session_state.retrieval_result = (query.strip(), index.search(query))
            except ValueError as exc:
                st.session_state.pop("retrieval_result", None)
                st.error(str(exc))

        result = st.session_state.get("retrieval_result")
        if result:
            searched_query, hits = result
            st.caption(f"Kết quả cho câu hỏi · {searched_query}")
            st.dataframe(
                pd.DataFrame({
                    "Hạng": range(1, len(hits) + 1),
                    "Trang PDF": [hit.page_number for hit in hits],
                    "Điểm BM25": [hit.score for hit in hits],
                }),
                hide_index=True,
                column_config={"Điểm BM25": st.column_config.NumberColumn(format="%.4f")},
            )
            if all(hit.score == 0 for hit in hits):
                st.info("Các trang có cùng điểm 0. Hãy thử từ khóa khác hoặc kiểm tra ngôn ngữ OCR.")
            page = st.selectbox("Trang xem trước", [hit.page_number for hit in hits], key="live_preview")
            try:
                st.image(render_slide_page(pdf, page), caption=f"Trang {page} · {upload.name}", width="stretch")
            except PDF_ERRORS:
                st.error("Không mở được ảnh xem trước của trang này.")
    if index is not None:
        live_evaluation(index)


def main():
    st.set_page_config(page_title="Hỏi đáp trên slide · CO3101", layout="wide")
    st.html(APP_DIR / "style.css")
    st.html(
        '<header class="slide-masthead"><p class="course">CO3101 · NHÓM 03</p>'
        '<h1>Hỏi đáp trên slide</h1><p>Truy hồi đúng trang chứa thông tin trả lời.</p></header>'
    )
    stats, pdf = st.tabs([BENCHMARK, LIVE])
    with stats:
        benchmark()
    with pdf:
        live()


if __name__ == "__main__":
    main()
