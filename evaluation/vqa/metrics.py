"""Binary VQA metrics used by the paper evaluation."""


def normalize_yesno(text):
    text = text.strip().lower().translate(str.maketrans('', '', '.,:;'))
    if text.startswith('yes'):
        return 'yes'
    if text.startswith('no'):
        return 'no'
    if 'yes' in text[:30]:
        return 'yes'
    if 'no' in text[:30]:
        return 'no'
    return 'unknown'


def compute_yesno_metrics(golds, preds):
    if len(golds) != len(preds) or not golds:
        raise ValueError('Expected one prediction per annotated example.')
    tp = sum(g == 'yes' and p == 'yes' for g, p in zip(golds, preds))
    tn = sum(g == 'no' and p == 'no' for g, p in zip(golds, preds))
    fp = sum(g == 'no' and p == 'yes' for g, p in zip(golds, preds))
    pos = golds.count('yes')
    neg = golds.count('no')
    return dict(
        accuracy=(tp + tn) / len(golds),
        recall_yes=tp / max(pos, 1),
        recall_no=tn / max(neg, 1),
        f1_yes=2 * tp / max(pos + tp + fp, 1),
        pos_total=pos,
        neg_total=neg,
        unknown=sum(p == 'unknown' for p in preds),
    )
