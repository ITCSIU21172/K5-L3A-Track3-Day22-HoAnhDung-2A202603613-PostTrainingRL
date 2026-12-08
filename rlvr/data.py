"""Split tasks and calibrate offline group sampling."""

import json
import math

from rlvr.prompting import prompt_hash

_SPLIT_PRIORITY = {"heldout": 0, "dev": 1, "train_pool": 2}
_VALID_SPLITS = frozenset(_SPLIT_PRIORITY)


def _tokenize_expr(expr: str) -> list[tuple[str, str]]:
    tokens: list[tuple[str, str]] = []
    i = 0
    n = len(expr)
    while i < n:
        ch = expr[i]
        if ch.isspace():
            i += 1
        elif ch in "()+*":
            tokens.append((ch, ch))
            i += 1
        elif ch == "-":
            # Unary minus only when immediately before ASCII digits in factor position.
            prev_is_operand = bool(tokens) and tokens[-1][0] in ("INT", ")")
            if not prev_is_operand and i + 1 < n and "0" <= expr[i + 1] <= "9":
                j = i + 1
                while j < n and "0" <= expr[j] <= "9":
                    j += 1
                tokens.append(("INT", expr[i:j]))
                i = j
            else:
                tokens.append(("-", "-"))
                i += 1
        elif "0" <= ch <= "9":
            j = i
            while j < n and "0" <= expr[j] <= "9":
                j += 1
            tokens.append(("INT", expr[i:j]))
            i = j
        else:
            raise ValueError(f"Ký tự không hợp lệ trong biểu thức: {ch!r}")
    return tokens


def expr_fingerprint(expr: str) -> str:
    """Trả biểu thức chuẩn hóa dưới dạng chuỗi, xem slide 88.

    Nhận chuỗi gồm literal số nguyên thập phân ASCII, dấu âm liền trước
    literal, phép nhị phân +, - và *, ngoặc tròn và khoảng trắng. Áp thứ tự
    ưu tiên thông thường, kết hợp trái (left-associative). Chuẩn hóa literal qua giá trị nguyên.
    Bao mỗi nút nhị phân bằng ngoặc, bỏ khoảng trắng, sắp từ điển hai chuỗi
    con đã chuẩn hóa với + và *, giữ thứ tự với -. Giữ nguyên cấu trúc cây
    và không rút gọn giá trị. Chuỗi sai cú pháp hoặc toán tử ngoài miền
    gây ValueError, đối số không phải str gây TypeError.
    Ví dụ 3*(4+7) và (7+4)*3 đều cho ((4+7)*3).
    """
    if not isinstance(expr, str):
        raise TypeError("expr phải là str")
    tokens = _tokenize_expr(expr)
    if not tokens:
        raise ValueError("Biểu thức rỗng")
    pos = 0

    def parse_expr():
        node = parse_term()
        while pos < len(tokens) and tokens[pos][0] in ("+", "-"):
            op = tokens[pos][0]
            _advance()
            right = parse_term()
            node = (op, node, right)
        return node

    def parse_term():
        node = parse_factor()
        while pos < len(tokens) and tokens[pos][0] == "*":
            _advance()
            right = parse_factor()
            node = ("*", node, right)
        return node

    def parse_factor():
        if pos >= len(tokens):
            raise ValueError("Thiếu toán hạng")
        kind, val = tokens[pos]
        if kind == "INT":
            _advance()
            return ("INT", int(val))
        if kind == "(":
            _advance()
            node = parse_expr()
            if pos >= len(tokens) or tokens[pos][0] != ")":
                raise ValueError("Thiếu dấu đóng ngoặc")
            _advance()
            return node
        raise ValueError(f"Token không hợp lệ: {val!r}")

    def _advance():
        nonlocal pos
        pos += 1

    def canonical(node) -> str:
        if node[0] == "INT":
            return str(node[1])
        op, left, right = node
        l_str = canonical(left)
        r_str = canonical(right)
        if op in ("+", "*") and r_str < l_str:
            l_str, r_str = r_str, l_str
        return f"({l_str}{op}{r_str})"

    tree = parse_expr()
    if pos != len(tokens):
        raise ValueError("Dư token ở cuối biểu thức")
    return canonical(tree)


def build_splits(rows: list[dict], heldout_families: tuple[str, ...]) -> dict[str, list[dict]]:
    """Chia bài theo họ và loại trùng, xem slide 88 và 95.

    Mỗi dict có id và family là str khác rỗng, expr là chuỗi biểu thức,
    prompt là danh sách message và split thuộc train_pool, dev, heldout.
    Trả ba khóa theo thứ tự train_pool, dev, heldout, kể cả split rỗng.
    Họ trong heldout_families luôn vào heldout. Họ khác phải có split
    train_pool hoặc dev. Dữ liệu sai cấu trúc hoặc split sai gây ValueError.
    Duyệt theo id tăng dần. Nếu trùng id, prompt SHA-256 hoặc fingerprint
    với bài đã giữ ở bất kỳ split nào, bỏ bài sau. Với cùng id, ưu tiên
    heldout rồi dev rồi train_pool, sau đó sắp tăng theo JSON chuẩn của cả
    dòng (ensure_ascii=False, sort_keys=True). Bài trả về giữ nguyên các
    trường, gồm cả trường split đầu vào. Không sửa rows.
    Ví dụ hai dòng train có expr 3*4 và 4*3, id a1 và a2, giữ a1.
    """
    if not isinstance(rows, list):
        raise ValueError("rows phải là list")
    heldout_set = set(heldout_families)
    prepared = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng phải là dict")
        task_id = row.get("id")
        family = row.get("family")
        expr = row.get("expr")
        prompt = row.get("prompt")
        split = row.get("split")
        if not isinstance(task_id, str) or not task_id:
            raise ValueError("id phải là str khác rỗng")
        if not isinstance(family, str) or not family:
            raise ValueError("family phải là str khác rỗng")
        if not isinstance(expr, str):
            raise ValueError("expr phải là str")
        if not isinstance(prompt, list) or not all(isinstance(m, dict) for m in prompt):
            raise ValueError("prompt phải là danh sách message dict")
        if split not in _VALID_SPLITS:
            raise ValueError(f"split không hợp lệ: {split!r}")
        target_split = "heldout" if family in heldout_set else split
        if family not in heldout_set and target_split not in ("train_pool", "dev"):
            raise ValueError(f"Họ không thuộc heldout phải có split train_pool hoặc dev: {family}")
        fp = expr_fingerprint(expr)
        p_hash = prompt_hash(prompt)
        canon = json.dumps(row, ensure_ascii=False, sort_keys=True)
        prepared.append(((task_id, _SPLIT_PRIORITY[target_split], canon), row, target_split, p_hash, fp))

    prepared.sort(key=lambda item: item[0])
    splits: dict[str, list[dict]] = {"train_pool": [], "dev": [], "heldout": []}
    seen_ids: set[str] = set()
    seen_prompts: set[str] = set()
    seen_fps: set[str] = set()
    for _, row, target_split, p_hash, fp in prepared:
        task_id = row["id"]
        if task_id in seen_ids or p_hash in seen_prompts or fp in seen_fps:
            continue
        seen_ids.add(task_id)
        seen_prompts.add(p_hash)
        seen_fps.add(fp)
        splits[target_split].append(row)
    return splits


def zero_std_prob(p: float, G: int) -> float:
    """Trả xác suất cả nhóm là zero-std (mọi completion cùng reward), xem slide 57 và 62.

    p là số hữu hạn trong [0, 1], G là int ít nhất 1. Từ chối bool hoặc
    dữ liệu ngoài miền bằng ValueError. Giả định G lượt Bernoulli độc lập
    có cùng p. Trả float là xác suất toàn đúng cộng xác suất toàn sai.
    p bằng 0 hoặc 1, hoặc G bằng 1, cho 1.0. Với p=0.5 và G=8, trả 0.0078125.
    """
    if isinstance(p, bool) or not isinstance(p, (int, float)) or not math.isfinite(p) or not (0.0 <= p <= 1.0):
        raise ValueError("p phải là số hữu hạn trong [0, 1]")
    if isinstance(G, bool) or not isinstance(G, int) or G < 1:
        raise ValueError("G phải là int >= 1")
    return float(p ** G + (1.0 - p) ** G)


def _validate_passrates(passrates: list[dict]) -> list[dict]:
    if not isinstance(passrates, list):
        raise ValueError("passrates phải là list")
    seen_ids: set[str] = set()
    for row in passrates:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng passrate phải là dict")
        task_id = row.get("id")
        family = row.get("family")
        c = row.get("c")
        if not isinstance(task_id, str) or not task_id or task_id in seen_ids:
            raise ValueError("id phải là str khác rỗng và duy nhất")
        if not isinstance(family, str) or not family:
            raise ValueError("family phải là str khác rỗng")
        if type(c) is not int or not (0 <= c <= 8):
            raise ValueError("c phải là int từ 0 đến 8")
        if "n" in row and (type(row["n"]) is not int or row["n"] != 8):
            raise ValueError("n nếu có phải bằng 8")
        seen_ids.add(task_id)
    return passrates


def select_training_ids(passrates: list[dict], n: int = 240, lo: int = 1, hi: int = 7,
                        per_family: bool = True) -> list[str]:
    """Chọn danh sách ID train DAPO, xem slide 62 và 95.

    Mỗi dòng có id duy nhất và family khác rỗng (str), c là int từ 0
    đến 8; trường "n" của dòng, nếu có, phải bằng 8. Tham số n (số ID cần
    lấy) là int không âm,
    lo và hi là int thỏa 0 ≤ lo ≤ hi ≤ 8, per_family là bool. Giá trị
    bool không hợp lệ ở các trường số nguyên. Dữ liệu sai, ID trùng hoặc
    số dòng đủ điều kiện nhỏ hơn n gây ValueError. n=0 trả danh sách rỗng.
    Giữ lo ≤ c ≤ hi, xếp tăng theo (abs(c-4), id). Nếu per_family=True,
    duyệt luân phiên (round-robin) các họ theo tên tăng dần, lấy một ID đứng đầu mỗi họ
    trong mỗi vòng, bỏ qua họ đã hết. Giữ thứ tự lấy trong kết quả.
    Ví dụ họ a có a1 c=5 và a2 c=4, họ b có b1 c=1 và b2 c=4.
    Với n=4 và cân bằng theo họ, trả [a2, b2, a1, b1].
    """
    if type(n) is not int or n < 0:
        raise ValueError("n phải là int không âm")
    if type(lo) is not int or type(hi) is not int or not (0 <= lo <= hi <= 8):
        raise ValueError("lo và hi phải là int thỏa 0 <= lo <= hi <= 8")
    if type(per_family) is not bool:
        raise ValueError("per_family phải là bool")
    _validate_passrates(passrates)
    if n == 0:
        return []
    eligible = sorted(
        (row for row in passrates if lo <= row["c"] <= hi),
        key=lambda row: (abs(row["c"] - 4), row["id"]),
    )
    if len(eligible) < n:
        raise ValueError("Không đủ dòng đạt điều kiện")
    if not per_family:
        return [row["id"] for row in eligible[:n]]
    by_family: dict[str, list[str]] = {}
    for row in eligible:
        by_family.setdefault(row["family"], []).append(row["id"])
    families = sorted(by_family)
    indices = {fam: 0 for fam in families}
    selected: list[str] = []
    while len(selected) < n:
        for fam in families:
            idx = indices[fam]
            bucket = by_family[fam]
            if idx < len(bucket):
                selected.append(bucket[idx])
                indices[fam] = idx + 1
                if len(selected) == n:
                    break
    return selected


def predict_zero_std(passrates: list[dict], ids: list[str], G: int = 8) -> float:
    """Trả trung bình dự đoán zero-std theo ID, xem slide 57.

    Dùng id, family, c và n tùy chọn như select_training_ids, G như
    zero_std_prob. Chuyển c thành p=c/8 và gán cùng trọng số cho mỗi ID
    được yêu cầu. ID thiếu, ID lặp trong bất kỳ đầu vào nào hoặc dữ liệu
    ngoài miền gây ValueError. Danh sách ID rỗng trả 0.0.
    Ví dụ một ID có c=4 với G=8 cho 0.0078125.
    """
    if type(G) is not int or G < 1:
        raise ValueError("G phải là int >= 1")
    _validate_passrates(passrates)
    if not isinstance(ids, list):
        raise ValueError("ids phải là list")
    by_id = {row["id"]: row["c"] for row in passrates}
    seen: set[str] = set()
    for tid in ids:
        if not isinstance(tid, str) or tid in seen or tid not in by_id:
            raise ValueError(f"ID thiếu hoặc lặp: {tid!r}")
        seen.add(tid)
    if not ids:
        return 0.0
    return sum(zero_std_prob(by_id[tid] / 8.0, G) for tid in ids) / len(ids)
