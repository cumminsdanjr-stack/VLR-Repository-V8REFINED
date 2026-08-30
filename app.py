import base64
import io
import json
import uuid
import zipfile
from copy import deepcopy
from pathlib import Path

import pandas as pd
import pymupdf
import streamlit as st
import streamlit.components.v1 as components

st.set_page_config(page_title="VLR CPDF Protoype", page_icon="⚖️", layout="wide")
editor_component = components.declare_component(
    "law_review_pdf_editor",
    path=str(Path(__file__).parent / "pdf_editor_component"),
)
source_sort_component = components.declare_component(
    "law_review_source_sort",
    path=str(Path(__file__).parent / "source_sort_component"),
)


def init_state():
    defaults = {
        "sources": [],
        "selected": None,
        "project": "Untitled Article",
        "history": [],
        "future": [],
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def checkpoint():
    st.session_state.history.append(deepcopy(st.session_state.sources))
    st.session_state.history = st.session_state.history[-30:]
    st.session_state.future = []


def undo():
    if st.session_state.history:
        st.session_state.future.append(deepcopy(st.session_state.sources))
        st.session_state.sources = st.session_state.history.pop()
        repair_selection()


def redo():
    if st.session_state.future:
        st.session_state.history.append(deepcopy(st.session_state.sources))
        st.session_state.sources = st.session_state.future.pop()
        repair_selection()


def repair_selection():
    ids = [item["id"] for item in st.session_state.sources]
    if st.session_state.selected not in ids:
        st.session_state.selected = ids[0] if ids else None


def source_id():
    return "SRC-" + uuid.uuid4().hex[:8].upper()


def group_id():
    return "FNG-" + uuid.uuid4().hex[:8].upper()


def selected_source():
    return next(
        item for item in st.session_state.sources
        if item["id"] == st.session_state.selected
    )


def group_order():
    order = []
    for item in st.session_state.sources:
        if item["group_id"] not in order:
            order.append(item["group_id"])
    return order


def renumbered_rows():
    groups = group_order()
    group_numbers = {group: index + 1 for index, group in enumerate(groups)}
    counts = {}
    for item in st.session_state.sources:
        counts[item["group_id"]] = counts.get(item["group_id"], 0) + 1

    seen = {}
    rows = []
    for position, item in enumerate(st.session_state.sources, 1):
        group = item["group_id"]
        number = group_numbers[group]
        seen[group] = seen.get(group, 0) + 1
        label = str(number) if counts[group] == 1 else f"{number}.{seen[group]}"
        rows.append((item, label, position, number))
    return rows


def label_map():
    return {item["id"]: label for item, label, _, _ in renumbered_rows()}


def reorder_groups_from_component(value):
    """Apply drag-and-drop group/source order returned by the browser component."""
    if not value or not value.get("groups"):
        return False
    current_ids = [item["id"] for item in st.session_state.sources]
    returned_ids = [source["id"] for group in value["groups"] for source in group["sources"]]
    if sorted(current_ids) != sorted(returned_ids):
        return False
    by_id = {item["id"]: item for item in st.session_state.sources}
    old_groups = {item["id"]: item["group_id"] for item in st.session_state.sources}
    new_sources = []
    for group in value["groups"]:
        gid = group["group_id"]
        for source in group["sources"]:
            item = by_id[source["id"]]
            item["group_id"] = gid
            new_sources.append(item)
    changed = [item["id"] for item in new_sources] != current_ids or any(
        old_groups[source["id"]] != group["group_id"]
        for group in value["groups"] for source in group["sources"]
    )
    if changed:
        checkpoint()
        st.session_state.sources = new_sources
    if value.get("selected") in by_id:
        st.session_state.selected = value["selected"]
    return changed


def move_selected_group_to_number(item, requested_number):
    groups = group_order()
    current_group = item["group_id"]
    requested_index = max(0, min(len(groups) - 1, int(requested_number) - 1))
    old_index = groups.index(current_group)
    if requested_index == old_index:
        return
    checkpoint()
    groups.pop(old_index)
    groups.insert(requested_index, current_group)
    rank = {group: index for index, group in enumerate(groups)}
    st.session_state.sources.sort(key=lambda source: rank[source["group_id"]])


def component_groups():
    current_labels = label_map()
    return [{
        "group_id": group,
        "sources": [{
            "id": item["id"],
            "title": item["title"],
            "label": current_labels[item["id"]],
        } for item in st.session_state.sources if item["group_id"] == group],
    } for group in group_order()]


def page_png(pdf_bytes, page_number):
    with pymupdf.open(stream=pdf_bytes, filetype="pdf") as document:
        page = document[page_number]
        pixmap = page.get_pixmap(matrix=pymupdf.Matrix(1.5, 1.5), alpha=False)
        return pixmap.tobytes("png"), page.rect.width, page.rect.height


def normalize_annotations(raw, image_width=None, image_height=None):
    """Validate normalized annotation coordinates returned by the editor."""
    output = []
    for obj in (raw or {}).get("objects", []):
        x = float(obj.get("x", 0))
        y = float(obj.get("y", 0))
        width = float(obj.get("w", 0))
        height = float(obj.get("h", 0))
        output.append({
            "kind": obj.get("kind", "box"),
            "x": max(0, min(1, x)),
            "y": max(0, min(1, y)),
            "w": max(0.002, min(1 - max(0, min(1, x)), width)),
            "h": max(0.002, min(1 - max(0, min(1, y)), height)),
            "text": obj.get("text", ""),
        })
    return output


def make_source(pdf_bytes, filename, title=None, assigned_group=None):
    with pymupdf.open(stream=pdf_bytes, filetype="pdf") as document:
        pages = len(document)
    return {
        "id": source_id(),
        "group_id": assigned_group or group_id(),
        "filename": filename,
        "title": title or filename.rsplit(".", 1)[0],
        "pdf": pdf_bytes,
        "pages": pages,
        "annotations": {},
    }


def insert_sources(files, mode, anchor_id=None):
    if not files:
        return

    checkpoint()
    if not st.session_state.sources:
        insert_at = 0
        target_group = group_id()
    else:
        anchor_index = next(
            (index for index, item in enumerate(st.session_state.sources)
             if item["id"] == anchor_id),
            len(st.session_state.sources) - 1,
        )
        anchor = st.session_state.sources[anchor_index]
        if mode == "same_group_after":
            target_group = anchor["group_id"]
            insert_at = anchor_index + 1
        elif mode == "new_group_before":
            target_group = group_id()
            first = next(
                index for index, item in enumerate(st.session_state.sources)
                if item["group_id"] == anchor["group_id"]
            )
            insert_at = first
        else:
            target_group = group_id()
            last = max(
                index for index, item in enumerate(st.session_state.sources)
                if item["group_id"] == anchor["group_id"]
            )
            insert_at = last + 1

    additions = []
    for upload in files:
        try:
            additions.append(make_source(
                upload.getvalue(), upload.name,
                assigned_group=target_group,
            ))
        except Exception as exc:
            st.error(f"Could not open {upload.name}: {exc}")

    st.session_state.sources[insert_at:insert_at] = additions
    if additions:
        st.session_state.selected = additions[0]["id"]


def move_group(group, delta):
    groups = group_order()
    old_index = groups.index(group)
    new_index = max(0, min(len(groups) - 1, old_index + delta))
    if old_index == new_index:
        return
    checkpoint()
    groups.pop(old_index)
    groups.insert(new_index, group)
    rank = {value: index for index, value in enumerate(groups)}
    st.session_state.sources.sort(key=lambda item: rank[item["group_id"]])


def move_source_inside_group(item_id, delta):
    index = next(i for i, item in enumerate(st.session_state.sources) if item["id"] == item_id)
    group = st.session_state.sources[index]["group_id"]
    group_indexes = [i for i, item in enumerate(st.session_state.sources) if item["group_id"] == group]
    position = group_indexes.index(index)
    new_position = max(0, min(len(group_indexes) - 1, position + delta))
    if position == new_position:
        return
    checkpoint()
    other_index = group_indexes[new_position]
    st.session_state.sources[index], st.session_state.sources[other_index] = (
        st.session_state.sources[other_index], st.session_state.sources[index]
    )


def import_prior_consolidated(pdf_upload, manifest_upload):
    if not pdf_upload or not manifest_upload:
        raise ValueError("Select both a consolidated PDF and its manifest.json file.")

    manifest = json.loads(manifest_upload.getvalue().decode("utf-8"))
    entries = manifest.get("sources")
    if not isinstance(entries, list) or not entries:
        raise ValueError("The manifest does not contain a non-empty sources list.")

    consolidated = pymupdf.open(stream=pdf_upload.getvalue(), filetype="pdf")
    rebuilt = []
    label_to_group = {}
    try:
        for entry in entries:
            start = int(entry["start_page"]) - 1
            end = int(entry["end_page"]) - 1
            if start < 0 or end < start or end >= len(consolidated):
                raise ValueError(
                    f"Invalid page range {start + 1}-{end + 1} in the manifest."
                )

            split_document = pymupdf.open()
            split_document.insert_pdf(consolidated, from_page=start, to_page=end)
            pdf_bytes = split_document.tobytes(garbage=4, deflate=True)
            split_document.close()

            old_label = str(entry.get("label") or entry.get("display_label") or "")
            base_label = old_label.split(".")[0] or str(len(label_to_group) + 1)
            assigned_group = label_to_group.setdefault(base_label, group_id())
            item = make_source(
                pdf_bytes,
                entry.get("filename") or entry.get("original_filename") or f"source_{start + 1}_{end + 1}.pdf",
                entry.get("title"),
                assigned_group,
            )
            item["id"] = entry.get("source_id") or item["id"]
            rebuilt.append(item)
    finally:
        consolidated.close()

    checkpoint()
    st.session_state.sources = rebuilt
    st.session_state.selected = rebuilt[0]["id"]
    st.session_state.project = manifest.get("project", st.session_state.project)


def remove_pages_from_source(item, pages_to_remove):
    """Remove selected 1-based pages and remap saved annotations."""
    remove_indexes = sorted({int(page) - 1 for page in pages_to_remove})
    if not remove_indexes:
        raise ValueError("Select at least one page to remove.")
    if len(remove_indexes) >= item["pages"]:
        raise ValueError("A source PDF must retain at least one page.")
    if remove_indexes[0] < 0 or remove_indexes[-1] >= item["pages"]:
        raise ValueError("One or more selected pages are outside the PDF page range.")

    document = pymupdf.open(stream=item["pdf"], filetype="pdf")
    try:
        # Delete from the end so earlier page indexes remain valid.
        for page_index in reversed(remove_indexes):
            document.delete_page(page_index)
        revised_pdf = document.tobytes(garbage=4, deflate=True)
    finally:
        document.close()

    removed = set(remove_indexes)
    revised_annotations = {}
    for old_page_text, annotations in item["annotations"].items():
        old_page = int(old_page_text)
        if old_page in removed:
            continue
        shift = sum(1 for deleted_page in remove_indexes if deleted_page < old_page)
        revised_annotations[str(old_page - shift)] = annotations

    checkpoint()
    item["pdf"] = revised_pdf
    item["pages"] -= len(remove_indexes)
    item["annotations"] = revised_annotations

    # Clear stale exports because the project changed.
    st.session_state.pop("bundle", None)
    st.session_state.pop("consolidated", None)


def annotate_source(item, label):
    document = pymupdf.open(stream=item["pdf"], filetype="pdf")
    for page_number, annotations in item["annotations"].items():
        if int(page_number) >= len(document):
            continue
        page = document[int(page_number)]
        for obj in annotations:
            rect = pymupdf.Rect(
                obj["x"] * page.rect.width,
                obj["y"] * page.rect.height,
                (obj["x"] + obj["w"]) * page.rect.width,
                (obj["y"] + obj["h"]) * page.rect.height,
            )
            if obj["kind"] == "box":
                annotation = page.add_rect_annot(rect)
                annotation.set_colors(stroke=(1, 0, 0))
                annotation.set_border(width=2)
                annotation.update()
            elif obj["kind"] == "highlight":
                annotation = page.add_rect_annot(rect)
                annotation.set_colors(stroke=(0.88, 0.69, 0), fill=(1, 0.92, 0))
                annotation.set_border(width=0.5)
                annotation.update(opacity=0.35)
            else:
                annotation = page.add_freetext_annot(
                    rect,
                    obj.get("text") or "Note",
                    fontsize=9,
                    text_color=(0.55, 0.12, 0.25),
                    fill_color=(1, 0.96, 0.97),
                )
                annotation.set_border(width=1)
                annotation.update(opacity=0.95)

    first_page = document[0]
    label_rect = pymupdf.Rect(
        first_page.rect.width - 145, 15,
        first_page.rect.width - 15, 62,
    )
    label_annotation = first_page.add_freetext_annot(
        label_rect,
        f"FN {label}\n{item['id']}",
        fontsize=9,
        text_color=(0.05, 0.12, 0.35),
        fill_color=(1, 1, 1),
        align=pymupdf.TEXT_ALIGN_CENTER,
    )
    label_annotation.set_border(width=1)
    label_annotation.update()
    output = document.tobytes(garbage=4, deflate=True)
    document.close()
    return output


def build_exports(progress_callback=None):
    """Build source PDFs, consolidated PDF, and ZIP while reporting progress."""
    rows_to_process = renumbered_rows()
    total_sources = len(rows_to_process)
    total_steps = max(1, total_sources * 2 + 4)
    completed_steps = 0

    def report(message):
        nonlocal completed_steps
        completed_steps += 1
        if progress_callback:
            progress_callback(
                min(completed_steps / total_steps, 1.0),
                message,
            )

    merged = pymupdf.open()
    rows = []
    separate_files = []
    current_page = 1

    if progress_callback:
        progress_callback(0.01, "Preparing export...")

    for source_index, (item, label, _, footnote_number) in enumerate(
        rows_to_process, 1
    ):
        report(
            f"Annotating source {source_index} of {total_sources}: "
            f"FN {label} - {item['title']}"
        )
        pdf_bytes = annotate_source(item, label)
        separate_files.append((
            f"FN_{label.replace('.', '_')}_{item['id']}.pdf",
            pdf_bytes,
        ))

        report(
            f"Adding source {source_index} of {total_sources} to the "
            "consolidated PDF..."
        )
        part = pymupdf.open(stream=pdf_bytes, filetype="pdf")
        start_page = current_page
        part.bake(annots=True, widgets=False)
        merged.insert_pdf(part)
        current_page += len(part)
        part.close()
        rows.append({
            "source_id": item["id"],
            "group_id": item["group_id"],
            "label": label,
            "footnote": footnote_number,
            "title": item["title"],
            "filename": item["filename"],
            "start_page": start_page,
            "end_page": current_page - 1,
            "annotations": sum(
                len(values) for values in item["annotations"].values()
            ),
        })

    report("Finalizing the consolidated PDF...")
    consolidated = merged.tobytes(garbage=4, deflate=True)
    merged.close()

    report("Creating the project manifest...")
    manifest = {
        "manifest_version": 2,
        "project": st.session_state.project,
        "sources": rows,
    }

    report("Compressing files into the project ZIP...")
    bundle = io.BytesIO()
    with zipfile.ZipFile(bundle, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("consolidated.pdf", consolidated)
        archive.writestr("manifest.json", json.dumps(manifest, indent=2))
        archive.writestr(
            "manifest.csv",
            pd.DataFrame(rows).to_csv(index=False),
        )
        for filename, pdf_bytes in separate_files:
            archive.writestr("sources/" + filename, pdf_bytes)

    report("Export complete. Downloads are ready.")
    return bundle.getvalue(), consolidated


init_state()

st.markdown(
    """
    <style>
    .stApp { background:#f4f7fa; }
    h1 { color:#17365d; font-weight:800; }
    h2, h3 { color:#6f1d38; }
    [data-testid="stSidebar"] { background:#eaf0f6; border-right:1px solid #c9d5e1; }
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3 { color:#17365d; }
    [data-testid="stExpander"] { background:#fff; border:1px solid #d3dde7; border-radius:8px; }
    [data-testid="stDataFrame"] { border:1px solid #d3dde7; border-radius:8px; overflow:hidden; }
    div.green-insert-marker + div[data-testid="stButton"] button {
        background:#198754 !important; color:#fff !important;
        border-color:#146c43 !important; font-weight:700 !important;
    }
    button[kind="primary"] { background:#17365d !important; border-color:#17365d !important; }
    [data-testid="stDownloadButton"] button { background:#6f1d38; color:#fff; border-color:#5a172e; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("⚖️ VLR CPDF Protoype")
st.caption(
    "Prototype v3: insert sources anywhere, restore prior exports from a manifest, "
    "and renumber all later footnotes automatically."
)

with st.sidebar:
    st.session_state.project = st.text_input("Article name", st.session_state.project)
    undo_col, redo_col = st.columns(2)
    undo_col.button("Undo", on_click=undo, disabled=not st.session_state.history)
    redo_col.button("Redo", on_click=redo, disabled=not st.session_state.future)

    st.subheader("Add documents")
    uploads = st.file_uploader(
        "Choose source PDFs",
        type="pdf",
        accept_multiple_files=True,
        key="new_source_uploads",
    )
    if st.session_state.sources:
        anchor_options = {
            f"{label} - {item['title']} [{item['id']}]": item["id"]
            for item, label, _, _ in renumbered_rows()
        }
        default_anchor = next(
            (i for i, source_id_value in enumerate(anchor_options.values())
             if source_id_value == st.session_state.selected),
            0,
        )
        anchor_label = st.selectbox(
            "Insert relative to",
            list(anchor_options),
            index=default_anchor,
            help="Choose any source directly. You do not need to move the new PDF upward afterward.",
        )
        anchor_id = anchor_options[anchor_label]
    else:
        anchor_id = None
        st.caption("The first upload will become Footnote 1.")

    placement_options = {
        "As a new footnote before that source": "new_group_before",
        "As a new footnote after that source": "new_group_after",
        "In the same footnote after that source": "same_group_after",
    }
    placement_label = st.selectbox("Placement", list(placement_options))
    st.markdown('<div class="green-insert-marker"></div>', unsafe_allow_html=True)
    if st.button(
        "Insert selected PDFs",
        use_container_width=True,
        disabled=not uploads,
        key="insert_selected_pdfs",
    ):
        insert_sources(uploads, placement_options[placement_label], anchor_id)
        st.rerun()

    with st.expander("Restore a prior consolidated PDF"):
        st.caption("Use the consolidated.pdf and manifest.json from a prior project ZIP.")
        prior_pdf = st.file_uploader("Prior consolidated PDF", type="pdf", key="prior_pdf")
        prior_manifest = st.file_uploader("Prior manifest.json", type="json", key="prior_manifest")
        if st.button("Separate and restore sources", use_container_width=True):
            try:
                import_prior_consolidated(prior_pdf, prior_manifest)
                st.success("The consolidated PDF was separated into its sources.")
                st.rerun()
            except Exception as exc:
                st.error(str(exc))

    if st.session_state.sources:
        st.subheader("Drag source order")
        sort_value = source_sort_component(
            groups=component_groups(),
            selected=st.session_state.selected,
            key="source_sorter",
            default={"groups": component_groups(), "selected": st.session_state.selected},
            height=min(180 + 62 * len(st.session_state.sources), 1200),
        )
        if sort_value and sort_value.get("selected") != st.session_state.selected:
            st.session_state.selected = sort_value.get("selected")
            st.rerun()
        if st.button("Apply drag-and-drop order", use_container_width=True):
            if reorder_groups_from_component(sort_value):
                st.success("Order updated. Footnotes were renumbered automatically.")
            st.rerun()

if not st.session_state.sources:
    st.info(
        "Upload source PDFs in the sidebar, choose their placement, and click "
        "Insert selected PDFs. You can also restore a prior export using its "
        "consolidated PDF and manifest.json."
    )
    st.stop()

repair_selection()
item = selected_source()
current_labels = label_map()
left, right = st.columns([0.27, 0.73])

with left:
    st.subheader("Selected source")
    title = st.text_input("Title", item["title"])
    st.code(item["id"])
    st.write(f"Current label: **FN {current_labels[item['id']]}**")
    requested_footnote = st.number_input(
        "Move this footnote to number",
        min_value=1,
        max_value=len(group_order()),
        value=group_order().index(item["group_id"]) + 1,
        step=1,
        help="This moves the entire footnote group and automatically renumbers all footnotes below it.",
    )
    if st.button("Apply footnote number", use_container_width=True):
        move_selected_group_to_number(item, requested_footnote)
        st.rerun()
    st.write(f"Pages: **{item['pages']}**")

    with st.expander("Remove pages from this source"):
        st.caption(
            "Select one or more pages to delete from this source. The original "
            "uploaded file is not changed, but the project copy and future exports are."
        )
        removable_pages = list(range(1, item["pages"] + 1))
        pages_to_remove = st.multiselect(
            "Pages to remove",
            removable_pages,
            key=f"remove_pages_{item['id']}",
            placeholder="Choose page numbers",
        )
        remaining_pages = item["pages"] - len(pages_to_remove)
        if pages_to_remove:
            st.info(
                f"This will remove {len(pages_to_remove)} page(s) and leave "
                f"{remaining_pages} page(s)."
            )
        if st.button(
            "Remove selected pages",
            key=f"remove_pages_button_{item['id']}",
            type="primary",
            use_container_width=True,
            disabled=not pages_to_remove or remaining_pages < 1,
        ):
            try:
                remove_pages_from_source(item, pages_to_remove)
                st.success("Selected pages were removed from the source.")
                st.rerun()
            except Exception as exc:
                st.error(str(exc))

    if st.button("Save title", use_container_width=True):
        checkpoint()
        item["title"] = title
        st.rerun()
    if st.button("Duplicate after this source", use_container_width=True):
        checkpoint()
        duplicate = deepcopy(item)
        duplicate["id"] = source_id()
        duplicate["title"] += " (copy)"
        index = st.session_state.sources.index(item)
        st.session_state.sources.insert(index + 1, duplicate)
        st.session_state.selected = duplicate["id"]
        st.rerun()
    if st.button("Remove selected source", use_container_width=True):
        checkpoint()
        st.session_state.sources.remove(item)
        repair_selection()
        st.rerun()

with right:
    st.subheader("PDF editor")
    page_number = st.number_input(
        "Page", 1, item["pages"], 1,
        key="page_" + item["id"],
    ) - 1
    note_text = st.text_input(
        "Text for the next text box",
        placeholder="Quotation is 37 words.",
    )
    png, pdf_width, pdf_height = page_png(item["pdf"], page_number)
    image_url = "data:image/png;base64," + base64.b64encode(png).decode()
    image_width, image_height = pdf_width * 1.5, pdf_height * 1.5
    saved = item["annotations"].get(str(page_number), [])
    # The editor component accepts and returns normalized 0-to-1 coordinates.
    # This keeps annotations stable across reruns, zoom levels, and page sizes.
    initial = deepcopy(saved)
    returned = editor_component(
        image_data_url=image_url,
        annotations=initial,
        note_text=note_text,
        key=f"editor_{item['id']}_{page_number}",
        default={"objects": initial},
        height=min(int(image_height) + 85, 1400),
    )
    st.caption(f"Currently saved on this page: {len(saved)} annotation(s).")
    if st.button("Save this page's annotations", type="primary"):
        checkpoint()
        item["annotations"][str(page_number)] = normalize_annotations(returned)
        st.success(
            f"Saved {len(item['annotations'][str(page_number)])} annotation(s)."
        )
        st.rerun()

st.divider()
st.subheader("Current consolidated order")
st.dataframe(
    [{
        "Order": position,
        "Label": label,
        "Source ID": source["id"],
        "Title": source["title"],
        "Pages": source["pages"],
    } for source, label, position, _ in renumbered_rows()],
    hide_index=True,
    use_container_width=True,
)

if st.button("Build project ZIP and consolidated PDF", type="primary"):
    progress_bar = st.progress(0, text="Starting export...")
    with st.status(
        "Building the consolidated PDF and project ZIP...",
        expanded=True,
    ) as export_status:
        try:
            def update_export_progress(fraction, message):
                progress_bar.progress(
                    max(0, min(100, int(fraction * 100))),
                    text=message,
                )
                export_status.write(message)

            st.session_state.bundle, st.session_state.consolidated = (
                build_exports(update_export_progress)
            )
            progress_bar.progress(100, text="Export complete.")
            export_status.update(
                label="Export complete. Your downloads are ready.",
                state="complete",
                expanded=False,
            )
            st.success("The consolidated PDF and project ZIP were built successfully.")
        except Exception as exc:
            export_status.update(
                label="The export could not be completed.",
                state="error",
                expanded=True,
            )
            st.exception(exc)

if "bundle" in st.session_state:
    download_zip, download_pdf = st.columns(2)
    download_zip.download_button(
        "Download project ZIP",
        st.session_state.bundle,
        "law_review_project.zip",
        "application/zip",
        use_container_width=True,
    )
    download_pdf.download_button(
        "Download consolidated PDF",
        st.session_state.consolidated,
        "consolidated.pdf",
        "application/pdf",
        use_container_width=True,
    )

st.warning(
    "Prototype only: session state is temporary. A prior consolidated PDF can be "
    "separated reliably only when its matching manifest.json is available. "
    "Use non-sensitive test PDFs and download the project ZIP before leaving."
)
