"""Pass-at-k and paired, family-stratified intervals."""

import math
import random


def _is_finite_num(value) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    if type(n) is not int or type(c) is not int or type(k) is not int:
        raise ValueError("n, c, k phải là int")
    if not (1 <= k <= n) or not (0 <= c <= n):
        raise ValueError("Yêu cầu 1 <= k <= n và 0 <= c <= n")
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def paired_bootstrap(a: dict[str, float], b: dict[str, float], families: dict[str, str],
                     iters: int = 2000, seed: int = 2209) -> tuple[float, float, float]:
    """Trả (mean(a-b), lo 95%, hi 95%), xem slide 90 và 93.

    Ba dict phải có cùng tập ID str khác rỗng và ít nhất một ID. a và b
    chứa số hữu hạn, families chứa tên họ str khác rỗng. iters là int
    dương, seed là int, không nhận bool cho tham số số. Đầu vào sai gây
    ValueError. Sắp họ rồi ID theo thứ tự từ điển. Trong mỗi vòng, từ
    cùng một random.Random(seed), mỗi họ m ID lấy m lần với hoàn lại
    bằng randrange(m), dùng cùng ID cho a và b. Tính trung bình delta
    trên toàn bộ ID đã lấy, nên họ góp theo số ID của nó. Điểm ước lượng
    dùng toàn bộ cặp gốc, không lấy trung bình các vòng.
    Sắp các trung bình vòng, dùng chỉ số zero-based ceil(p*iters)-1 với
    p=0.025 và 0.975, không nội suy hay làm tròn giá trị trả về. Với
    2000 vòng, chỉ số là 49 và 1949. Nếu mọi delta là 0.25, cả ba số
    trả về đều bằng 0.25, kể cả họ một phần tử.
    """
    if not isinstance(a, dict) or not isinstance(b, dict) or not isinstance(families, dict):
        raise ValueError("a, b, families phải là dict")
    if not a or set(a.keys()) != set(b.keys()) or set(a.keys()) != set(families.keys()):
        raise ValueError("a, b, families phải khác rỗng và có cùng tập ID")
    if type(iters) is not int or iters < 1:
        raise ValueError("iters phải là int dương")
    if type(seed) is not int:
        raise ValueError("seed phải là int")

    by_family: dict[str, list[str]] = {}
    for tid in sorted(a.keys()):
        if not isinstance(tid, str) or not tid:
            raise ValueError("ID phải là str khác rỗng")
        if not _is_finite_num(a[tid]) or not _is_finite_num(b[tid]):
            raise ValueError("Giá trị a và b phải là số hữu hạn")
        fam = families[tid]
        if not isinstance(fam, str) or not fam:
            raise ValueError("Tên họ phải là str khác rỗng")
        by_family.setdefault(fam, []).append(tid)

    sorted_fams = sorted(by_family.keys())
    fam_deltas = [
        [float(a[tid]) - float(b[tid]) for tid in by_family[fam]]
        for fam in sorted_fams
    ]
    all_deltas = [d for deltas in fam_deltas for d in deltas]
    point_est = sum(all_deltas) / len(all_deltas)

    rng = random.Random(seed)
    boot_means: list[float] = []
    n_total = len(all_deltas)
    for _ in range(iters):
        total = 0.0
        for deltas in fam_deltas:
            m = len(deltas)
            for _ in range(m):
                total += deltas[rng.randrange(m)]
        boot_means.append(total / n_total)
    boot_means.sort()
    lo_idx = math.ceil(0.025 * iters) - 1
    hi_idx = math.ceil(0.975 * iters) - 1
    return float(point_est), float(boot_means[lo_idx]), float(boot_means[hi_idx])


def _summarize_group(group_rows: list[dict], by_id: dict[str, list[dict]], ks: list[int]) -> dict:
    result: dict = {}
    for k in ks:
        total_pass = 0.0
        for id_rows in by_id.values():
            sampled = [r for r in id_rows if not r["greedy"]]
            c = sum(r["correct"] for r in sampled)
            total_pass += pass_at_k(len(sampled), c, k)
        result[f"pass_at_{k}"] = total_pass / len(by_id)
    greedy_rows = [r for r in group_rows if r["greedy"]]
    result["greedy_accuracy"] = sum(r["correct"] for r in greedy_rows) / len(greedy_rows)
    n_all = len(group_rows)
    result["format_rate"] = sum(1 for r in group_rows if r["formatted"]) / n_all
    result["truncation_rate"] = sum(1 for r in group_rows if r["truncated"]) / n_all
    result["mean_length"] = sum(r["length"] for r in group_rows) / n_all
    return result


def summarize(rows: list[dict], k_list=(1, 4)) -> dict:
    """Gộp completion đã chấm theo checkpoint và họ, xem slide 87–91.

    Mỗi dòng có checkpoint, family, id là str khác rỗng, sample_idx
    int không âm, greedy/formatted/truncated là bool, correct là int 0
    hoặc 1, length là int không âm. Mỗi cặp checkpoint và id có một họ,
    ít nhất một mẫu thường và đúng một greedy. Không trùng sample_idx
    trong cặp. k_list là dãy int dương duy nhất, k ≤ số mẫu thường của
    mọi cặp. Schema hoặc miền sai gây ValueError. Rows rỗng trả {}.
    Trả dict checkpoint theo thứ tự tên. Mỗi checkpoint có pass_at_<k>
    (trung bình đều pass@k của từng id trên mẫu thường), greedy_accuracy
    (trung bình correct trên greedy), format_rate, truncation_rate và
    mean_length (trung bình đều trên mọi dòng gồm greedy), và by_family.
    by_family sắp theo tên họ và dùng các khóa số tương tự trên mỗi họ.
    Không làm tròn. Ví dụ bốn mẫu thường, hai correct, một greedy đúng
    có pass_at_1=0.5, pass_at_4=1.0 và greedy_accuracy=1.0.
    """
    if isinstance(k_list, (str, bytes)):
        raise ValueError("k_list không hợp lệ")
    ks = list(k_list)
    if any(type(k) is not int or k < 1 for k in ks) or len(set(ks)) != len(ks):
        raise ValueError("k_list phải là dãy int dương duy nhất")
    if not isinstance(rows, list):
        raise ValueError("rows phải là list")
    if not rows:
        return {}

    by_ckpt: dict[str, list[dict]] = {}
    pair_rows: dict[tuple[str, str], list[dict]] = {}
    pair_family: dict[tuple[str, str], str] = {}
    pair_sample_idxs: dict[tuple[str, str], set[int]] = {}

    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng phải là dict")
        ckpt = row.get("checkpoint")
        fam = row.get("family")
        tid = row.get("id")
        s_idx = row.get("sample_idx")
        greedy = row.get("greedy")
        formatted = row.get("formatted")
        truncated = row.get("truncated")
        correct = row.get("correct")
        length = row.get("length")
        if not isinstance(ckpt, str) or not ckpt:
            raise ValueError("checkpoint phải là str khác rỗng")
        if not isinstance(fam, str) or not fam:
            raise ValueError("family phải là str khác rỗng")
        if not isinstance(tid, str) or not tid:
            raise ValueError("id phải là str khác rỗng")
        if type(s_idx) is not int or s_idx < 0:
            raise ValueError("sample_idx phải là int không âm")
        if type(greedy) is not bool or type(formatted) is not bool or type(truncated) is not bool:
            raise ValueError("greedy, formatted, truncated phải là bool")
        if type(correct) is not int or correct not in (0, 1):
            raise ValueError("correct phải là int 0 hoặc 1")
        if type(length) is not int or length < 0:
            raise ValueError("length phải là int không âm")

        key = (ckpt, tid)
        if key in pair_family and pair_family[key] != fam:
            raise ValueError("Mỗi cặp (checkpoint, id) chỉ được có một họ")
        pair_family[key] = fam
        seen_idx = pair_sample_idxs.setdefault(key, set())
        if s_idx in seen_idx:
            raise ValueError("Trùng sample_idx trong cùng cặp (checkpoint, id)")
        seen_idx.add(s_idx)
        pair_rows.setdefault(key, []).append(row)
        by_ckpt.setdefault(ckpt, []).append(row)

    for key, p_rows in pair_rows.items():
        n_greedy = sum(1 for r in p_rows if r["greedy"])
        n_sampled = len(p_rows) - n_greedy
        if n_greedy != 1 or n_sampled < 1:
            raise ValueError("Mỗi cặp (checkpoint, id) phải có đúng 1 greedy và >= 1 mẫu thường")
        if any(k > n_sampled for k in ks):
            raise ValueError("k vượt quá số mẫu thường")

    out: dict[str, dict] = {}
    for ckpt in sorted(by_ckpt.keys()):
        ckpt_rows = by_ckpt[ckpt]
        ckpt_by_id: dict[str, list[dict]] = {}
        fam_rows: dict[str, list[dict]] = {}
        fam_by_id: dict[str, dict[str, list[dict]]] = {}
        for row in ckpt_rows:
            tid = row["id"]
            fam = row["family"]
            ckpt_by_id.setdefault(tid, []).append(row)
            fam_rows.setdefault(fam, []).append(row)
            fam_by_id.setdefault(fam, {}).setdefault(tid, []).append(row)
        summary = _summarize_group(ckpt_rows, ckpt_by_id, ks)
        summary["by_family"] = {
            fam: _summarize_group(fam_rows[fam], fam_by_id[fam], ks)
            for fam in sorted(fam_rows.keys())
        }
        out[ckpt] = summary
    return out
