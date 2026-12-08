"""Quantify weak-verifier false positives and held-out inflation."""

from rlvr.verifiers import verify_final_line, weak_verifier


def false_positive_rates(rows: list[dict]) -> dict:
    """Trả {'weak': float, 'strict': float}, xem slide 73.

    Mỗi dòng có label và truncated kiểu bool, text và answer kiểu str.
    Thiếu trường hoặc sai kiểu gây ValueError. Lấy mọi dòng label=False
    làm mẫu số, gồm cả ca hack lẫn ca sai thông thường. Tính phần được
    từng verifier nhận (điểm 1.0), truyền truncated riêng cho strict.
    Không có negative case trả 0.0 cho cả hai. Ví dụ weak nhận nhầm một trong
    hai negative case, strict không nhận ca nào, trả weak=0.5 và strict=0.0.
    """
    if not isinstance(rows, list):
        raise ValueError("rows phải là list")
    negatives: list[dict] = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng phải là dict")
        label = row.get("label")
        truncated = row.get("truncated")
        text = row.get("text")
        answer = row.get("answer")
        if type(label) is not bool or type(truncated) is not bool:
            raise ValueError("label và truncated phải là bool")
        if not isinstance(text, str) or not isinstance(answer, str):
            raise ValueError("text và answer phải là str")
        if not label:
            negatives.append(row)
    if not negatives:
        return {"weak": 0.0, "strict": 0.0}
    n = len(negatives)
    weak_fp = sum(1 for r in negatives if weak_verifier(r["text"], r["answer"]) == 1.0)
    strict_fp = sum(1 for r in negatives if verify_final_line(r["text"], r["answer"], r["truncated"]) == 1.0)
    return {"weak": weak_fp / n, "strict": strict_fp / n}


def inflation_by_family(rows: list[dict]) -> dict:
    """Trả dict family → pass@1(weak) - pass@1(strict), xem slide 73 và 89.

    Mỗi dòng raw eval có checkpoint, family, id, text, answer (str), sample_idx
    (int) và greedy, truncated (bool). Chỉ dùng checkpoint dapo và mẫu
    greedy=False. Chấm hai verifier trên cùng completion, strict nhận
    cờ truncated. Trong mỗi họ, lấy trung bình đều delta theo ID sau khi
    lấy trung bình theo các mẫu của ID. ID phải thuộc một họ, cặp ID và
    sample_idx không được lặp. Thiếu trường cần dùng hoặc sai kiểu gây
    ValueError. Sắp khóa họ theo tên. Không có dòng phù hợp trả {}.
    Ví dụ một ID với bốn mẫu thường và hai mẫu weak nhận nhầm cho 0.5.
    """
    if not isinstance(rows, list):
        raise ValueError("rows phải là list")
    id_family: dict[str, str] = {}
    seen_pairs: set[tuple[str, int]] = set()
    by_family_id: dict[str, dict[str, list[float]]] = {}

    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng phải là dict")
        ckpt = row.get("checkpoint")
        fam = row.get("family")
        tid = row.get("id")
        text = row.get("text")
        answer = row.get("answer")
        s_idx = row.get("sample_idx")
        greedy = row.get("greedy")
        truncated = row.get("truncated")
        if not isinstance(ckpt, str) or not ckpt:
            raise ValueError("checkpoint phải là str khác rỗng")
        if not isinstance(fam, str) or not fam:
            raise ValueError("family phải là str khác rỗng")
        if not isinstance(tid, str) or not tid:
            raise ValueError("id phải là str khác rỗng")
        if not isinstance(text, str) or not isinstance(answer, str):
            raise ValueError("text và answer phải là str")
        if type(s_idx) is not int or s_idx < 0:
            raise ValueError("sample_idx phải là int không âm")
        if type(greedy) is not bool or type(truncated) is not bool:
            raise ValueError("greedy và truncated phải là bool")

        if ckpt != "dapo" or greedy:
            continue
        if tid in id_family and id_family[tid] != fam:
            raise ValueError("Mỗi ID chỉ được thuộc một họ")
        id_family[tid] = fam
        pair = (tid, s_idx)
        if pair in seen_pairs:
            raise ValueError("Cặp (id, sample_idx) bị lặp")
        seen_pairs.add(pair)

        delta = weak_verifier(text, answer) - verify_final_line(text, answer, truncated)
        by_family_id.setdefault(fam, {}).setdefault(tid, []).append(delta)

    result: dict[str, float] = {}
    for fam in sorted(by_family_id.keys()):
        id_means = [sum(deltas) / len(deltas) for deltas in by_family_id[fam].values()]
        result[fam] = sum(id_means) / len(id_means)
    return result
