from smi.labels import LABELS, TARGET_LABELS

LABEL_INDEX = {label: i for i, label in enumerate(LABELS)}


def check_inputs(records: dict[str, dict], gold: dict[str, str], labels: tuple[str, ...] = LABELS) -> None:
    """
    raises ValueError if predictions and gold do not cover the same seg_ids ,
    or if a predicted or gold label is not in labels (it would silently drop out of every class)
    the message gives the number of missing / extra seg_ids and up to 5 examples of each
    labels : the label set (default : the 7 LABELS ; AMI_DA_LABELS for task D1)
    """
    missing = set(gold) - set(records)
    extra = set(records) - set(gold)
    if missing or extra:
        raise ValueError(
            "predictions and gold do not have the same seg_ids: "
            f"{len(missing)} missing from predictions {sorted(missing)[:5]}, "
            f"{len(extra)} not in gold {sorted(extra)[:5]}"
        )
    unknown = ({record["label"] for record in records.values()} | set(gold.values())) - set(labels)
    if unknown:
        raise ValueError(f"labels not in {labels}: {sorted(unknown, key=repr)}")


def prf_from_sets(pred_ids: set[str], gold_ids: set[str]) -> dict:
    """
    P / R / F1 / support for one class.
    pred_ids : ids the model labelled with this class
    gold_ids : ids whose gold label is this class

    returns {"p": float, "r": float, "f1": float, "support": int}
    """
    correct = len(pred_ids & gold_ids)  # predicted as this class and gold is this class
    p = correct / len(pred_ids) if pred_ids else 0.0
    r = correct / len(gold_ids) if gold_ids else 0.0
    f1 = 2 * p * r / (p + r) if p + r > 0 else 0.0
    return {"p": p, "r": r, "f1": f1, "support": len(gold_ids)}


def per_class_metrics(records: dict[str, dict], gold: dict[str, str], labels: tuple[str, ...] = LABELS) -> dict[str, dict]:
    """
    P / R / F1 / support for every class of labels (default : the 7 LABELS).
    records : output of load_predictions, seg_id -> {"label": ..., "scores": ...}
    gold    : seg_id -> gold label

    must raise ValueError if set(records) != set(gold) , or on a label not in labels (check_inputs)
    one pass over each dict builds the two id sets of every class , then prf_from_sets per class

    returns {label: {"p", "r", "f1", "support"}} with keys in labels order
    """
    check_inputs(records, gold, labels)

    pred_ids: dict[str, set[str]] = {label: set() for label in labels}
    gold_ids: dict[str, set[str]] = {label: set() for label in labels}
    for seg_id, record in records.items():
        pred_ids[record["label"]].add(seg_id)
    for seg_id, label in gold.items():
        gold_ids[label].add(seg_id)
    return {label: prf_from_sets(pred_ids[label], gold_ids[label]) for label in labels}


def macro_f1_over(class_metrics: dict[str, dict], labels: tuple[str, ...]) -> float:
    """mean F1 over labels ; raises KeyError if a class is missing.
    macro_f1_over(m, TARGET_LABELS) == macro_f1_6(m) and macro_f1_over(m, LABELS) == macro_f1_7(m) , bit for bit"""
    return sum(class_metrics[label]["f1"] for label in labels) / len(labels)


def macro_f1_6(class_metrics: dict[str, dict]) -> float:
    """mean F1 over the 6 target classes ; raises KeyError if a class is missing"""
    return sum(class_metrics[label]["f1"] for label in TARGET_LABELS) / len(TARGET_LABELS)


def macro_f1_7(class_metrics: dict[str, dict]) -> float:
    """mean F1 over all 7 classes ; raises KeyError if a class is missing"""
    return sum(class_metrics[label]["f1"] for label in LABELS) / len(LABELS)


def confusion_matrix(records: dict[str, dict], gold: dict[str, str], labels: tuple[str, ...] = LABELS) -> list[list[int]]:
    """
    NxN raw counts (N = len(labels) , 7 by default). rows = gold label , columns = predicted label ,
    both in labels order.
    counts[i][j] = number of segments with gold labels[i] predicted as labels[j]
    must raise ValueError if set(records) != set(gold) , or on a label not in labels (check_inputs)
    """
    check_inputs(records, gold, labels)

    index = {label: i for i, label in enumerate(labels)}
    counts: list[list[int]] = [[0] * len(labels) for _ in labels]
    for seg_id, gold_label in gold.items():
        counts[index[gold_label]][index[records[seg_id]["label"]]] += 1
    return counts


def row_normalised(counts: list[list[int]]) -> list[list[float]]:
    """
    each row divided by its sum , so the diagonal is the recall of that class.
    a row with no gold segments (sum 0) stays all 0.0
    """
    normalised: list[list[float]] = []
    for row in counts:
        row_sum = sum(row)
        if row_sum == 0:
            normalised.append([0.0] * len(row))
        else:
            normalised.append([value / row_sum for value in row])
    return normalised
